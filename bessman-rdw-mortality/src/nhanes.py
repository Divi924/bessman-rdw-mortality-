# -----------------------------------------------------------------------------
# Definitions: NHANES 2005-2018 replication (unweighted Cox models, splines, PAF, PH check)
# Source: notebooks/Final_run_with_all_corrections.ipynb (NHANES standalone cell)
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# NHANES EXTERNAL REPLICATION - STANDALONE (no Symile-MIMIC files needed)
# Upload nhanes_anaemia_cohort.csv, then run this one cell.
# Outputs: results/nhanes/ (Tables 23-24c, Fig 17) and nhanes_replication.zip
# REVISION (Oct 2026): sparse binary covariates merged/dropped once on the full cohort
# (Table 23_0); PAF is now standardised (g-computation) for deaths by 5 and 10 years
# (Table 23c); proportional-hazards test added (Table 23e).
# =============================================================================
# (install via requirements.txt) !pip install -q scikit-survival statsmodels

import os, zipfile, glob, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import concordance_index_censored
from statsmodels.duration.hazard_regression import PHReg
from IPython.display import display, Image

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
OUTDIR = "results"
os.makedirs(OUTDIR, exist_ok=True)

MCV_ORDER = ["Microcytic", "Normocytic", "Macrocytic"]
PATTERN_ORDER = ["Isolated anaemia", "Bicytopenia", "Pancytopenia"]
RDW_CUT = 14.5
BESSMAN_ORDER = [f"{m}-{h}" for m in MCV_ORDER for h in ("homogeneous", "heterogeneous")]
BESSMAN_REF = "Normocytic-homogeneous"
KNOT_PCT = [5, 35, 65, 95]
CLASSIC = (80.0, 100.0, RDW_CUT)


FIG_DPI = 600                              # raster resolution (journals: 300-600)
FIG_FORMATS = ["png", "tiff", "pdf", "svg"]  # pdf/svg are vector (infinitely sharp)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
    "axes.linewidth": 0.8, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # editable text in Illustrator/Inkscape
    "svg.fonttype": "none",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})


def save_fig(fig, outdir, name):
    """Save one figure as 600-dpi PNG/TIFF and vector PDF/SVG in outdir/figures_<fmt>/."""
    for fmt in FIG_FORMATS:
        d = os.path.join(outdir, f"figures_{fmt}")
        os.makedirs(d, exist_ok=True)
        kw = {"dpi": FIG_DPI} if fmt in ("png", "tiff") else {}
        if fmt == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(os.path.join(d, f"{name}.{fmt}"), facecolor="white", **kw)
    # 300-dpi preview in outdir (used for inline display)
    fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=300, facecolor="white")
    plt.close(fig)


def fmt_ratio(est, lo, hi, p):
    return f"{est:.2f} ({lo:.2f}-{hi:.2f})", ("<0.001" if p < 0.001 else f"{p:.3f}")


def rcs_basis(x, knots):
    """Harrell's restricted cubic spline basis (linear term + k-2 nonlinear terms)."""
    x = np.asarray(x, float)
    t = np.asarray(knots, float)
    k = len(t)
    pos3 = lambda u: np.clip(u, 0, None) ** 3
    cols = [x]
    norm = (t[-1] - t[0]) ** 2
    for j in range(k - 2):
        cols.append((pos3(x - t[j])
                     - pos3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                     + pos3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])) / norm)
    return np.column_stack(cols)


class FastCox:
    def __init__(self, time, event, X):
        o = np.argsort(-np.asarray(time, float), kind="mergesort")
        self.order = o
        t = np.asarray(time, float)[o]
        self.e = np.asarray(event).astype(bool)[o]
        self.X = np.asarray(X, float)[o]
        neg = -t
        self.last = np.searchsorted(neg, neg, side="right") - 1   # end of tie block

    def _stats(self, beta, need_hess=True):
        lp = self.X @ beta
        c = lp.max()
        w = np.exp(lp - c)
        S0 = np.cumsum(w)[self.last][self.e]
        S1 = np.cumsum(w[:, None] * self.X, axis=0)[self.last][self.e]
        ll = (lp[self.e] - c - np.log(S0)).sum()
        m = S1 / S0[:, None]
        grad = (self.X[self.e] - m).sum(0)
        if not need_hess:
            return ll, grad, None
        # sum_e S2_e / S0_e = X' diag(w_i * c_i) X, with c_i = sum of 1/S0_e over events
        # whose risk set contains i (i <= last_e in descending-time order)
        a = np.zeros(len(w))
        np.add.at(a, self.last[self.e], 1.0 / S0)
        c_i = np.cumsum(a[::-1])[::-1]
        H = -((self.X * (w * c_i)[:, None]).T @ self.X - m.T @ m)
        return ll, grad, H

    def fit(self, max_iter=40, tol=1e-8):
        beta = np.zeros(self.X.shape[1])
        ll, g, H = self._stats(beta)
        for _ in range(max_iter):
            step = np.linalg.solve(H - 1e-9 * np.eye(len(beta)), -g)
            s = 1.0
            while True:
                nb = beta + s * step
                nll, ng, nH = self._stats(nb)
                if nll >= ll - 1e-10 or s < 1e-4:
                    break
                s /= 2
            conv = abs(nll - ll) < tol
            beta, ll, g, H = nb, nll, ng, nH
            if conv:
                break
        self.beta, self.llf = beta, ll
        return self

    def loglike(self, beta):
        return self._stats(np.asarray(beta, float), need_hess=False)[0]


def harrell_c(time, event, risk):
    return concordance_index_censored(np.asarray(event).astype(bool),
                                      np.asarray(time, float), np.asarray(risk, float))[0]


def _surface_cols(mcv, rdw, mk, rk, interaction=True):
    Bm, Br = rcs_basis(mcv, mk), rcs_basis(rdw, rk)
    cols = [Bm, Br]
    names = [f"MCV_s{i}" for i in range(Bm.shape[1])] + [f"RDW_s{j}" for j in range(Br.shape[1])]
    if interaction:
        cols.append(np.column_stack([Bm[:, i] * Br[:, j]
                                     for i in range(Bm.shape[1]) for j in range(Br.shape[1])]))
        names += [f"MCVxRDW_{i}{j}" for i in range(Bm.shape[1]) for j in range(Br.shape[1])]
    return np.column_stack(cols), names


def _bessman_dummies(d, lo=80.0, hi=100.0, rc=RDW_CUT, prefix=""):
    """6-cell Bessman-type grouping for any set of cut-offs (ref = normocytic-homogeneous)."""
    band = np.where(d.MCV < lo, "Microcytic", np.where(d.MCV > hi, "Macrocytic", "Normocytic"))
    het = np.where(d.RDW > rc, "heterogeneous", "homogeneous")
    cell = pd.Series(band, index=d.index) + "-" + het
    return pd.DataFrame({prefix + b: (cell == b).astype(float)
                         for b in BESSMAN_ORDER if b != BESSMAN_REF}, index=d.index)


def _cut_X(d, cov, lo, hi, rc):
    return np.column_stack([_bessman_dummies(d, lo, hi, rc).values, cov])


NH_PATH = "nhanes_anaemia_cohort.csv"
NH_OUT = os.path.join(OUTDIR, "nhanes")
os.makedirs(NH_OUT, exist_ok=True)
NH_ADJ = ["age10", "Hemoglobin", "log_Creatinine", "log_Bilirubin", "Albumin"]


def load_nhanes(path=NH_PATH):
    d = pd.read_csv(path)
    d = d[d.MCV.notna() & d.RDW.notna() & d.PERMTH_EXM.notna()].reset_index(drop=True)
    d["bessman"] = pd.Categorical(d.bessman, BESSMAN_ORDER)
    d["MCV_class"] = pd.Categorical(d.MCV_class, MCV_ORDER)
    n_lin = 1 + d.low_plt + d.low_wbc
    d["pattern"] = pd.Categorical(n_lin.map({1: PATTERN_ORDER[0], 2: PATTERN_ORDER[1],
                                             3: PATTERN_ORDER[2]}), PATTERN_ORDER)
    # outcomes: months from examination; +0.5 month so deaths in month 0 keep a positive time
    d["time_all"] = d.PERMTH_EXM + 0.5
    d["event_all"] = (d.MORTSTAT == 1).astype(int)
    d["time_5y"] = np.minimum(d.time_all, 60.0)
    d["event_5y"] = ((d.MORTSTAT == 1) & (d.PERMTH_EXM < 60)).astype(int)
    return d


# --- REVISION: sparse binary covariates -------------------------------------------
# In a community sample, pancytopenia and some lab missing-indicators contain very few
# deaths. A binary covariate with (almost) no deaths in one level has no finite MLE
# (monotone likelihood): its coefficient drifts towards -inf and different fitting
# routines stop at different points. That is what made the weighted-Cox self-check fail
# (max |beta difference| 7.8, SE ratio NaN). Rules, decided ONCE on the full cohort and
# then applied unchanged to every model, bootstrap replicate and CV fold:
#   * pancytopenia is merged with bicytopenia ("Multilineage cytopenia") if it holds
#     fewer than NH_MIN_EVENTS deaths for either outcome;
#   * a lab missing-indicator is dropped if either level (missing / observed) holds fewer
#     than NH_MIN_EVENTS deaths for either outcome (the median-imputed value is kept).
#   * lab missing-indicators that flag (almost) the same people - creatinine, bilirubin and
#     albumin come from one biochemistry panel - are collapsed into ONE indicator
#     ("Biochemistry_missing" = any of them missing) when their overlap (Jaccard index) is
#     >= NH_MISS_OVERLAP. Near-identical indicators are not exact duplicates, so they were not
#     de-duplicated, and the model could not separate them: their coefficients diverged in
#     opposite directions (-18, -20, +39 in the first rerun) and broke the self-check.
NH_MIN_EVENTS = 10
NH_MISS_OVERLAP = 0.8
NH_COV_RULES = None


def _nh_lab_frame(d):
    tmp = d.copy()
    tmp["log_Creatinine"] = np.log(tmp.Creatinine.clip(lower=0.1))
    tmp["log_Bilirubin"] = np.log(tmp.Bilirubin.clip(lower=0.1))
    return tmp


def nh_set_covariate_rules(d, min_events=NH_MIN_EVENTS):
    """Decide (once, on the full cohort) which sparse binary covariates to merge or drop."""
    global NH_COV_RULES
    evs = [e for _, e in OUTCOMES.values()]
    min_ev = lambda m: min(int(d[e][m].sum()) for e in evs)
    tmp = _nh_lab_frame(d)
    rows = []
    pan = (d.pattern == "Pancytopenia").values
    merge = min_ev(pan) < min_events
    rows.append(["Pancytopenia", int(pan.sum()), min_ev(pan),
                 "merged with bicytopenia" if merge else "kept"])
    # near-identical missing-indicators -> one combined indicator
    masks = {c: tmp[c].isna().values for c in NH_ADJ if tmp[c].isna().any()}
    jac = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
    collapse = sorted({c for a in masks for c in masks
                       if a != c and jac(masks[a], masks[c]) >= NH_MISS_OVERLAP} |
                      {a for a in masks for c in masks
                       if a != c and jac(masks[a], masks[c]) >= NH_MISS_OVERLAP})
    drop = []
    if collapse:
        anym = np.any([masks[c] for c in collapse], axis=0)
        few = min(min_ev(anym), min_ev(~anym))
        if few < min_events:                       # the combined indicator must not be sparse either
            drop.append("Biochemistry_missing")
        rows.append(["Biochemistry_missing (any of " + ", ".join(collapse) + ")", int(anym.sum()), few,
                     "combined indicator dropped (too few deaths)" if few < min_events
                     else f"replaces {len(collapse)} near-identical indicators"])
    for c, miss in masks.items():
        if c in collapse:
            rows.append([f"{c}_missing", int(miss.sum()), min(min_ev(miss), min_ev(~miss)),
                         "collapsed into Biochemistry_missing"])
            continue
        sparse = min(min_ev(miss), min_ev(~miss)) < min_events
        if sparse:
            drop.append(f"{c}_missing")
        rows.append([f"{c}_missing", int(miss.sum()), min(min_ev(miss), min_ev(~miss)),
                     "indicator dropped" if sparse else "kept"])
    NH_COV_RULES = {"merge_pancytopenia": merge, "drop": drop, "collapse": collapse}
    return pd.DataFrame(rows, columns=["Covariate", "n flagged", "Fewest deaths in a level (either outcome)",
                                       "Action"])


def nh_covariates(d):
    rules = NH_COV_RULES if NH_COV_RULES is not None else {"merge_pancytopenia": False, "drop": [], "collapse": []}
    collapse = rules.get("collapse", [])
    X = pd.DataFrame(index=d.index)
    if rules["merge_pancytopenia"]:
        X["Multilineage cytopenia"] = d.pattern.isin(["Bicytopenia", "Pancytopenia"]).astype(float)
    else:
        X["Bicytopenia"] = (d.pattern == "Bicytopenia").astype(float)
        X["Pancytopenia"] = (d.pattern == "Pancytopenia").astype(float)
    tmp = _nh_lab_frame(d)
    if collapse and "Biochemistry_missing" not in rules["drop"]:
        X["Biochemistry_missing"] = tmp[collapse].isna().any(axis=1).astype(float)
    for c in NH_ADJ:
        if c not in collapse and f"{c}_missing" not in rules["drop"]:
            X[f"{c}_missing"] = tmp[c].isna().astype(float)
        X[c] = tmp[c].fillna(tmp[c].median())
    X["Female"] = d.female.astype(float)
    X = X.loc[:, X.std() > 0]
    # creatinine / bilirubin / albumin are missing in almost the same people -> their
    # missing indicators can be identical (singular model); keep one copy of each column
    return X.loc[:, ~X.T.duplicated()]


OUTCOMES = {"All-cause death, full follow-up": ("time_all", "event_all"),
            "Death within 5 years": ("time_5y", "event_5y")}


def _cox(d, X, t, e):
    return PHReg(d[t].values, np.asarray(X, float), status=d[e].values, ties="efron").fit()


def nh_baseline(d):
    """Cohort description by Bessman group, unweighted n and survey-weighted %."""
    w = d.wt_pooled
    rows = []
    for g in BESSMAN_ORDER:
        m = d.bessman == g
        rows.append([g, int(m.sum()), f"{100 * w[m].sum() / w.sum():.1f}",
                     f"{d.age[m].median():.0f}", f"{100 * d.female[m].mean():.0f}",
                     f"{d.Hemoglobin[m].median():.1f}", int(d.event_all[m].sum()),
                     f"{100 * d.event_all[m].mean():.1f}", int(d.event_5y[m].sum()),
                     f"{100 * d.event_5y[m].mean():.1f}"])
    return pd.DataFrame(rows, columns=["Bessman group", "n", "Weighted % (US anaemic adults)",
                                       "Median age", "Female %", "Median Hb",
                                       "Deaths (all)", "% died (all)", "Deaths (5 y)", "% died (5 y)"])


def nh_bessman_hr(d):
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    E = pd.DataFrame({b: (d.bessman == b).astype(float) for b in groups}, index=d.index)
    rows = []
    for oname, (t, e) in OUTCOMES.items():
        for label, X in [("Unadjusted", E), ("Adjusted", pd.concat([E, nh_covariates(d)], axis=1))]:
            f = _cox(d, X, t, e)
            hr, ci = np.exp(f.params), np.exp(f.conf_int())
            for g in groups:
                i = list(X.columns).index(g)
                s, p = fmt_ratio(hr[i], ci[i, 0], ci[i, 1], f.pvalues[i])
                rows.append([oname, label, g, int((d.bessman == g).sum()),
                             int(d[e][d.bessman == g].sum()), s, p])
    return pd.DataFrame(rows, columns=["Outcome", "Model", f"Group (ref: {BESSMAN_REF})", "n",
                                       "Deaths", "HR (95% CI)", "p"])


def nh_surface_models(d):
    """Same nested comparisons as Table 17b, refitted in NHANES."""
    mk, rk = np.percentile(d.MCV, KNOT_PCT), np.percentile(d.RDW, KNOT_PCT)
    cov = nh_covariates(d).reset_index(drop=True)
    d = d.reset_index(drop=True)
    S_add, n_add = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, interaction=False)
    S_int, n_int = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, interaction=True)
    B = _bessman_dummies(d)
    B = B.loc[:, B.std() > 0]
    MB = pd.DataFrame({"Microcytic": (d.MCV < 80).astype(float),
                       "Macrocytic": (d.MCV > 100).astype(float),
                       "RDW_high": (d.RDW > RDW_CUT).astype(float)})
    lin = pd.DataFrame({"MCV": d.MCV, "RDW": d.RDW})
    SA = pd.DataFrame(S_add, columns=n_add)
    specs = {
        "M0 Covariates only": cov,
        "M1 MCV class + RDW>14.5 (additive)": pd.concat([MB, cov], axis=1),
        "M2 Bessman 6 groups": pd.concat([B, cov], axis=1),
        "M3 Linear MCV + RDW": pd.concat([lin, cov], axis=1),
        "M4 Spline MCV + spline RDW (additive)": pd.concat([SA, cov], axis=1),
        "M5 MCV x RDW tensor surface": pd.concat([pd.DataFrame(S_int, columns=n_int), cov], axis=1),
        "M6 Bessman 6 groups + additive splines": pd.concat([B, SA, cov], axis=1),
        "M7 Spline MCV only": pd.concat([SA.iloc[:, :3], cov], axis=1),
        "M8 Spline RDW only": pd.concat([SA.iloc[:, 3:], cov], axis=1),
    }
    pairs = [("M0", "M4", "MCV and RDW jointly (any association)"),
             ("M8", "M4", "MCV added to RDW"),
             ("M7", "M4", "RDW added to MCV"),
             ("M4", "M5", "MCV x RDW interaction (non-additivity)"),
             ("M1", "M2", "Bessman cell interaction (class x RDW)"),
             ("M2", "M6", "Information lost by Bessman categorisation"),
             ("M3", "M4", "Non-linearity of MCV and RDW")]
    rows, tests = [], []
    for oname, (t, e) in OUTCOMES.items():
        fits = {}
        for name, X in specs.items():
            f = _cox(d, X, t, e)
            fits[name.split()[0]] = (f.llf, X.shape[1])
            rows.append([oname, name, X.shape[1], f.llf, -2 * f.llf + 2 * X.shape[1]])
        for a, b, q in pairs:
            chi = 2 * (fits[b][0] - fits[a][0])
            dfree = fits[b][1] - fits[a][1]
            tests.append([oname, q, f"{b} vs {a}", chi, dfree, stats.chi2.sf(chi, dfree)])
    models = pd.DataFrame(rows, columns=["Outcome", "Model", "n_params", "logLik", "AIC"])
    models["dAIC_vs_M2_Bessman"] = models.AIC - models.groupby("Outcome").AIC.transform(
        lambda s: s[models.loc[s.index, "Model"] == "M2 Bessman 6 groups"].iloc[0])
    return models, pd.DataFrame(tests, columns=["Outcome", "Question", "Comparison", "LR_chi2",
                                                "df", "p"])


def nh_cv(d, n_folds=5, n_rep=5):
    """Repeated 5-fold CV: continuous MCV/RDW vs classic Bessman, judged on held-out folds."""
    d = d.reset_index(drop=True)
    cov = nh_covariates(d).values
    out = []
    for oname, (t, e) in OUTCOMES.items():
        res = {k: {"ll": [], "c": []} for k in
               ["Covariates only", "Bessman (classic cuts)", "Additive splines MCV + RDW",
                "Spline RDW only", "Spline MCV only"]}
        for rep in range(n_rep):
            folds = StratifiedKFold(n_folds, shuffle=True, random_state=SEED + rep).split(d, d[e])
            for tr, te in folds:
                dtr, dte = d.iloc[tr], d.iloc[te]
                mk, rk = np.percentile(dtr.MCV, KNOT_PCT), np.percentile(dtr.RDW, KNOT_PCT)
                Str = _surface_cols(dtr.MCV.values, dtr.RDW.values, mk, rk, False)[0]
                Ste = _surface_cols(dte.MCV.values, dte.RDW.values, mk, rk, False)[0]
                designs = {
                    "Covariates only": (cov[tr], cov[te]),
                    "Bessman (classic cuts)": (_cut_X(dtr, cov[tr], *CLASSIC), _cut_X(dte, cov[te], *CLASSIC)),
                    "Additive splines MCV + RDW": (np.column_stack([Str, cov[tr]]), np.column_stack([Ste, cov[te]])),
                    "Spline RDW only": (np.column_stack([Str[:, 3:], cov[tr]]), np.column_stack([Ste[:, 3:], cov[te]])),
                    "Spline MCV only": (np.column_stack([Str[:, :3], cov[tr]]), np.column_stack([Ste[:, :3], cov[te]])),
                }
                for nm, (Xtr, Xte) in designs.items():
                    keep = Xtr.std(0) > 0
                    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
                    fc = FastCox(dtr[t].values, dtr[e].values, Xtr).fit()
                    res[nm]["ll"].append(FastCox(dte[t].values, dte[e].values, Xte).loglike(fc.beta))
                    res[nm]["c"].append(harrell_c(dte[t], dte[e], Xte @ fc.beta))
        ref = np.sum(res["Bessman (classic cuts)"]["ll"]) / n_rep
        for nm, r in res.items():
            ll = np.sum(r["ll"]) / n_rep
            out.append([oname, nm, ll, 2 * (ll - ref), np.mean(r["c"]), np.std(r["c"])])
    return pd.DataFrame(out, columns=["Outcome", "Model", "Test partial logLik (per repeat)",
                                      "Test deviance gain vs classic Bessman (+ = better)",
                                      "Test C-index (mean)", "C SD"])


def nh_spline_plot(d, outdir):
    """Adjusted HR (all-cause death) for MCV and RDW in NHANES, mutually adjusted."""
    t, e = OUTCOMES["All-cause death, full follow-up"]
    mk, rk = np.percentile(d.MCV, KNOT_PCT), np.percentile(d.RDW, KNOT_PCT)
    S, _ = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, False)
    X = np.column_stack([S, nh_covariates(d).values])
    f = _cox(d, X, t, e)
    beta, V = np.asarray(f.params)[:6], np.asarray(f.cov_params())[:6, :6]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (var, sl, kn, ref, cuts) in zip(axes, [("MCV", slice(0, 3), mk, 90.0, (80, 100)),
                                                    ("RDW", slice(3, 6), rk, 13.5, (RDW_CUT,))]):
        x = d[var].values
        grid = np.linspace(*np.percentile(x, [1, 99]), 200)
        D = rcs_basis(grid, kn) - rcs_basis([ref], kn)
        b, Vb = beta[sl], V[sl, sl]
        lp = D @ b
        se = np.sqrt(np.einsum("ij,jk,ik->i", D, Vb, D))
        ax.fill_between(grid, np.exp(lp - 1.96 * se), np.exp(lp + 1.96 * se), color="#577590", alpha=.2, lw=0)
        ax.plot(grid, np.exp(lp), color="#577590")
        ax.axhline(1, color="k", lw=.7)
        for c in cuts:
            ax.axvline(c, color="grey", ls="--", lw=.8)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 0.75, 1, 1.5, 2, 3, 4]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"{var} ({'fL' if var == 'MCV' else '%'})")
        ax.set_ylabel(f"Adjusted HR (ref {ref:g})")
        ax.grid(alpha=.3)
    fig.suptitle("NHANES 2005-2018 anaemic adults: all-cause mortality, MCV and RDW mutually adjusted",
                 fontsize=10)
    fig.tight_layout()
    save_fig(fig, outdir, "fig17_nhanes_splines")


# --- REVISION: standardised (g-computation) attributable fraction --------------------
# The previous PAF plugged the adjusted HR into Miettinen's formula,
# PAF_g = (share of deaths in g) x (HR - 1) / HR. That formula needs a risk ratio; an HR
# (or OR) only approximates it when the outcome is rare, and over 70 months of follow-up
# in older anaemic adults it is not. The PAF is now model-based standardisation:
#   risk_i(h)   = 1 - exp(-H0(h) exp(lp_i))      (Breslow baseline, fitted Cox model)
#   PAF_g(h)    = sum_i [risk_i(h) - risk_i(h | g set to reference)] / sum_i risk_i(h)
# i.e. the share of deaths by horizon h that would not occur if group g carried the
# reference-group hazard, everything else unchanged. Optional survey weights w_i.
PAF_HORIZONS = {"5-year": 60.0, "10-year": 120.0}      # months from examination


def breslow_H0(time, event, lp, horizon, w=None):
    """(Weighted) Breslow baseline cumulative hazard at `horizon`."""
    time = np.asarray(time, float)
    ev = np.asarray(event).astype(bool)
    lp = np.asarray(lp, float)
    w = np.ones(len(time)) if w is None else np.asarray(w, float)
    c = lp.max()
    o = np.argsort(-time, kind="mergesort")                 # descending time
    ts = time[o]
    S0 = np.cumsum((w * np.exp(lp - c))[o])
    last = np.searchsorted(-ts, -ts, side="right") - 1      # end of tie block = full risk set
    k = ev[o] & (ts <= horizon)
    return float((w[o][k] / S0[last][k]).sum() * np.exp(-c))


def std_paf_cox(time, event, X, beta, sets, horizon, w=None):
    """Standardised PAF for each entry of `sets` ({label: [columns set to 0]}).
    Returns {label: (PAF, excess deaths by horizon, weighted if w is given)}."""
    X = pd.DataFrame(X).reset_index(drop=True)
    beta = np.asarray(beta, float)
    w = np.ones(len(X)) if w is None else np.asarray(w, float)
    lp = X.values @ beta
    H0 = breslow_H0(time, event, lp, horizon, w)
    risk = 1 - np.exp(-H0 * np.exp(lp))
    tot = (w * risk).sum()
    out = {}
    for lab, cols in sets.items():
        Xc = X.copy()
        Xc[[c for c in cols if c in Xc]] = 0.0
        rc = 1 - np.exp(-H0 * np.exp(Xc.values @ beta))
        exc = (w * (risk - rc)).sum()
        out[lab] = (exc / tot, exc)
    return out


def nh_paf(d, n_boot=200):
    """Standardised PAF of all-cause deaths by 5 and 10 years per Bessman group
    (adjusted Cox model, full follow-up), nonparametric bootstrap CI."""
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    t, e = OUTCOMES["All-cause death, full follow-up"]
    sets = {g: [g] for g in groups}
    sets["All non-reference groups"] = groups

    def once(dd):
        dd = dd.reset_index(drop=True)
        E = pd.DataFrame({b: (dd.bessman == b).astype(float) for b in groups})
        X = pd.concat([E, nh_covariates(dd).reset_index(drop=True)], axis=1)
        X = X.loc[:, X.std() > 0]
        f = _cox(dd, X, t, e)
        return {h: std_paf_cox(dd[t].values, dd[e].values, X, f.params, sets, hz)
                for h, hz in PAF_HORIZONS.items()}

    est = once(d)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(n_boot):
        try:
            bs.append(once(d.iloc[rng.integers(0, len(d), len(d))]))
        except Exception:
            pass
    rows = []
    for g in sets:
        r = [g]
        for h in PAF_HORIZONS:
            arr = np.array([b[h][g][0] for b in bs if g in b[h]])
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            r += [f"{100 * est[h][g][0]:.1f} ({100 * lo:.1f} to {100 * hi:.1f})", round(est[h][g][1])]
        rows.append(r)
    print(f"NHANES PAF bootstrap: {len(bs)}/{n_boot} replicates succeeded")
    cols = ["Group"]
    for h in PAF_HORIZONS:
        cols += [f"Standardised PAF, deaths by {h}, % (95% CI)", f"Excess deaths by {h} (sample)"]
    return pd.DataFrame(rows, columns=cols)


# --- REVISION: proportional-hazards check (as in the development cohort) ----------
def grambsch_therneau(fit, names, time, event):
    """Grambsch-Therneau test of proportional hazards (as in R survival::cox.zph,
    transform="km"): scaled Schoenfeld residuals regressed on 1 - KM(t).
    Returns per-variable rho / chi2 (1 df) / p, plus a GLOBAL test (p df)."""
    from sksurv.nonparametric import kaplan_meier_estimator
    time = np.asarray(time, float)
    ev = np.asarray(event).astype(bool)
    r = np.asarray(fit.schoenfeld_residuals)[ev]
    V = np.asarray(fit.cov_params())
    tk, sk = kaplan_meier_estimator(ev, time)
    idx = np.searchsorted(tk, time[ev], side="left") - 1      # KM just before t
    g = 1 - np.where(idx >= 0, sk[np.clip(idx, 0, None)], 1.0)
    gc = g - g.mean()
    dd, ss = ev.sum(), (gc ** 2).sum()
    U = gc @ r
    VU = V @ U
    scaled = dd * r @ V + np.asarray(fit.params)                # scaled Schoenfeld residuals
    rows = []
    for j, v in enumerate(names):
        chi = dd * VU[j] ** 2 / (V[j, j] * ss)
        rows.append([v, stats.pearsonr(gc, scaled[:, j])[0], chi, stats.chi2.sf(chi, 1)])
    chi_g = dd * U @ V @ U / ss
    rows.append(["GLOBAL", np.nan, chi_g, stats.chi2.sf(chi_g, len(names))])
    return pd.DataFrame(rows, columns=["Variable", "rho_scaled_resid_vs_KM_time", "chi2", "p"])


def nh_ph_check(d):
    """PH test for the adjusted Bessman Cox model, both outcomes. A small p for a Bessman
    term means its HR changes over follow-up; the 5-year outcome is then the safer summary."""
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    d = d.reset_index(drop=True)
    E = pd.DataFrame({b: (d.bessman == b).astype(float) for b in groups})
    X = pd.concat([E, nh_covariates(d).reset_index(drop=True)], axis=1)
    X = X.loc[:, X.std() > 0]
    out = []
    for oname, (t, e) in OUTCOMES.items():
        f = _cox(d, X, t, e)
        r = grambsch_therneau(f, list(X.columns), d[t].values, d[e].values)
        r.insert(0, "Outcome", oname)
        out.append(r)
    return pd.concat(out, ignore_index=True)
