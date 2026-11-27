# -----------------------------------------------------------------------------
# Definitions: MCV x RDW surface, thresholds, standardised PAF, anaemia coding, marrow screen
# Source: notebooks/Final_run_with_all_corrections.ipynb (cell N1)
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# CELL N1: NEW ANALYSES - DEFINITIONS
#   Aim 1  MCV x RDW risk surface and data-driven thresholds ("RDW, not MCV")
#   Aim 1b Normocytic-heterogeneous anaemia: attributable burden and cause coding
#   Aim 2  Red-cell morphology as a screen for a marrow-failure-like phenotype
# Run after the comorbidity cell. Needs: df, cm_flags, cm_key, DIAG_PATH, OUTDIR and the
# helpers covariate_block, rcs_basis, fit_both, fmt_ratio, save_fig, make_lr_tuned,
# oof_predict, boot_delta_auc (all defined in the main cell).
# =============================================================================
from sklearn.metrics import roc_curve
from statsmodels.stats.proportion import proportion_confint

MH = "Macrocytic-heterogeneous"
NH = "Normocytic-heterogeneous"
SURF_REF = (90.0, 13.5)            # reference point (MCV fL, RDW %) where HR = OR = 1
KNOT_PCT = [5, 35, 65, 95]         # 4 knots -> 3 basis columns per variable (as in Fig 7)
MIN_LOCAL_N = 10                   # surface is masked where < 10 patients lie within
LOCAL_WIN = (2.0, 0.5)             #   +/- 2 fL MCV and +/- 0.5 % RDW of a grid point
# Cut-point search grids (classic Bessman values 80 / 100 fL and 14.5 % are on the grid)
GRID_LO = np.arange(74, 89, 1.0)
GRID_HI = np.arange(94, 107, 1.0)
GRID_RDW = np.arange(13.0, 17.01, 0.25)
MIN_GROUP = 50                     # every MCV band and RDW band must hold >= 50 patients
CLASSIC = (80.0, 100.0, RDW_CUT)


# -----------------------------------------------------------------------------
# Fast Cox (Breslow ties) - used ONLY inside the cut-point search, cross-validation
# and bootstrap, where thousands of fits are needed. All reported HRs/CIs still come
# from statsmodels PHReg (Efron ties) via fit_both / _fit_surface.
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# Aim 1a: risk surface
# -----------------------------------------------------------------------------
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


def _fit_model(d, X, outcome):
    """Returns (log-likelihood, number of parameters, params, cov) for the exposure block."""
    if outcome == "cox":
        f = PHReg(d.time_1y.values, X.values, status=d.event_1y.values, ties="efron").fit()
        return f.llf, X.shape[1], np.asarray(f.params), np.asarray(f.cov_params())
    f = sm.Logit(d.death_inhosp.values, sm.add_constant(X.values)).fit(disp=0, maxiter=200)
    return f.llf, X.shape[1] + 1, np.asarray(f.params)[1:], np.asarray(f.cov_params())[1:, 1:]


def surface_data(df):
    d = df[df.MCV.notna() & df.RDW.notna()].copy()
    mk = np.percentile(d.MCV, KNOT_PCT)
    rk = np.percentile(d.RDW, KNOT_PCT)
    return d, mk, rk


def surface_models(df):
    """Nested model comparison: does a continuous MCV x RDW surface carry prognostic
    information that the Bessman 6-cell grid throws away?"""
    d, mk, rk = surface_data(df)
    cov = covariate_block(d).reset_index(drop=True)
    d = d.reset_index(drop=True)
    S_add, n_add = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, interaction=False)
    S_int, n_int = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, interaction=True)
    B = _bessman_dummies(d)
    MB = pd.DataFrame({"Microcytic": (d.MCV < 80).astype(float),
                       "Macrocytic": (d.MCV > 100).astype(float),
                       "RDW_high": (d.RDW > RDW_CUT).astype(float)})
    lin = pd.DataFrame({"MCV": d.MCV, "RDW": d.RDW})
    specs = {
        "M0 Covariates only": cov,
        "M1 MCV class + RDW>14.5 (additive)": pd.concat([MB, cov], axis=1),
        "M2 Bessman 6 groups": pd.concat([B, cov], axis=1),
        "M3 Linear MCV + RDW": pd.concat([lin, cov], axis=1),
        "M4 Spline MCV + spline RDW (additive)": pd.concat([pd.DataFrame(S_add, columns=n_add), cov], axis=1),
        "M5 MCV x RDW tensor surface": pd.concat([pd.DataFrame(S_int, columns=n_int), cov], axis=1),
        "M6 Bessman 6 groups + additive splines": pd.concat([B, pd.DataFrame(S_add, columns=n_add), cov], axis=1),
        "M7 Spline MCV only": pd.concat([pd.DataFrame(S_add[:, :3], columns=n_add[:3]), cov], axis=1),
        "M8 Spline RDW only": pd.concat([pd.DataFrame(S_add[:, 3:], columns=n_add[3:]), cov], axis=1),
    }
    fits = {}
    rows = []
    for outcome, lab in [("cox", "1-year mortality (Cox)"), ("logit", "In-hospital mortality (logistic)")]:
        for name, X in specs.items():
            ll, k, _, _ = _fit_model(d, X, outcome)
            fits[(outcome, name)] = (ll, k)
            rows.append([lab, name, k, ll, -2 * ll + 2 * k])
    models = pd.DataFrame(rows, columns=["Outcome", "Model", "n_params", "logLik", "AIC"])
    models["dAIC_vs_M2_Bessman"] = models.AIC - models.groupby("Outcome").AIC.transform(
        lambda s: s[models.loc[s.index, "Model"] == "M2 Bessman 6 groups"].iloc[0])

    tests = []
    pairs = [("M0 Covariates only", "M4 Spline MCV + spline RDW (additive)", "MCV and RDW jointly (any association)"),
             ("M8 Spline RDW only", "M4 Spline MCV + spline RDW (additive)", "MCV added to RDW"),
             ("M7 Spline MCV only", "M4 Spline MCV + spline RDW (additive)", "RDW added to MCV"),
             ("M4 Spline MCV + spline RDW (additive)", "M5 MCV x RDW tensor surface", "MCV x RDW interaction (non-additivity)"),
             ("M1 MCV class + RDW>14.5 (additive)", "M2 Bessman 6 groups", "Bessman cell interaction (class x RDW)"),
             ("M2 Bessman 6 groups", "M6 Bessman 6 groups + additive splines", "Information lost by Bessman categorisation"),
             ("M3 Linear MCV + RDW", "M4 Spline MCV + spline RDW (additive)", "Non-linearity of MCV and RDW")]
    for outcome, lab in [("cox", "1-year mortality (Cox)"), ("logit", "In-hospital mortality (logistic)")]:
        for a, b, q in pairs:
            (la, ka), (lb, kb) = fits[(outcome, a)], fits[(outcome, b)]
            chi = 2 * (lb - la)
            tests.append([lab, q, f"{b.split()[0]} vs {a.split()[0]}", chi, kb - ka,
                          stats.chi2.sf(chi, kb - ka)])
    tests = pd.DataFrame(tests, columns=["Outcome", "Question", "Comparison", "LR_chi2", "df", "p"])
    return models, tests


def surface_plot(df, outdir, n_grid=120):
    """Adjusted HR (1-year) and OR (in-hospital) over the MCV x RDW plane, relative to
    MCV 90 fL / RDW 13.5 %, masked where data are sparse, Bessman cut-offs overlaid."""
    d, mk, rk = surface_data(df)
    cov = covariate_block(d)
    S, names = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, interaction=True)
    k = S.shape[1]
    X = pd.concat([pd.DataFrame(S, columns=names, index=d.index), cov], axis=1)
    gm = np.linspace(*np.percentile(d.MCV, [1, 99]), n_grid)
    gr = np.linspace(*np.percentile(d.RDW, [1, 99]), n_grid)
    MM, RR = np.meshgrid(gm, gr)
    G, _ = _surface_cols(MM.ravel(), RR.ravel(), mk, rk, interaction=True)
    R0, _ = _surface_cols(np.array([SURF_REF[0]]), np.array([SURF_REF[1]]), mk, rk, interaction=True)
    D = G - R0
    # local density mask
    mv, rv = d.MCV.values, d.RDW.values
    cnt = np.array([((np.abs(mv - a) <= LOCAL_WIN[0]) & (np.abs(rv - b) <= LOCAL_WIN[1])).sum()
                    for a, b in zip(MM.ravel(), RR.ravel())]).reshape(MM.shape)
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
    for ax, (outcome, lab) in zip(axes, [("cox", "Adjusted HR, 1-year mortality"),
                                         ("logit", "Adjusted OR, in-hospital mortality")]):
        _, _, beta, V = _fit_model(d, X, outcome)
        b, Vb = beta[:k], V[:k, :k]
        lp = (D @ b).reshape(MM.shape)
        se = np.sqrt(np.einsum("ij,jk,ik->i", D, Vb, D)).reshape(MM.shape)
        sig = (np.abs(lp) / np.maximum(se, 1e-12)) > 1.96
        Z = np.where(cnt >= MIN_LOCAL_N, lp / np.log(2), np.nan)   # log2 scale
        lim = np.nanpercentile(np.abs(Z), 98)
        im = ax.pcolormesh(MM, RR, Z, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
        # hatch-free significance outline: contour where |z| = 1.96
        ax.contour(MM, RR, np.where(cnt >= MIN_LOCAL_N, sig.astype(float), np.nan),
                   levels=[0.5], colors="k", linewidths=0.6, linestyles=":")
        cs = ax.contour(MM, RR, np.exp(lp) * np.where(cnt >= MIN_LOCAL_N, 1, np.nan),
                        levels=[1.25, 1.5, 2, 3], colors="k", linewidths=0.8)
        ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=7)
        for x in (80, 100):
            ax.axvline(x, color="grey", ls="--", lw=1)
        ax.axhline(RDW_CUT, color="grey", ls="--", lw=1)
        ax.plot(*SURF_REF, marker="+", color="k", ms=9)
        ax.set_xlabel("MCV (fL)")
        ax.set_ylabel("RDW-CV (%)")
        ax.set_title(lab)
        ticks = np.array([0.5, 0.75, 1, 1.5, 2, 3, 4])
        ticks = ticks[np.abs(np.log2(ticks)) <= lim]
        cb = fig.colorbar(im, ax=ax, ticks=np.log2(ticks))
        cb.ax.set_yticklabels([f"{t:g}" for t in ticks])
        cb.set_label("HR" if outcome == "cox" else "OR")
        out[outcome] = (lp, se)
    fig.suptitle("Mortality risk across the MCV x RDW plane (tensor-product spline, adjusted; "
                 "ref + = MCV 90 fL, RDW 13.5%)\nDashed grey = Bessman cut-offs; dotted black = "
                 "boundary of 95% significance; white = sparse data", fontsize=9)
    save_fig(fig, outdir, "fig12_mcv_rdw_risk_surface")
    # Iso-risk table along RDW at fixed MCV values (for the text)
    rows = []
    fitted = {o: _fit_model(d, X, o)[2:] for o in ["cox", "logit"]}
    for m in [75, 85, 90, 95, 100, 105, 110]:
        for r in [13.0, 14.0, 14.5, 15.0, 16.0, 18.0, 20.0]:
            Dg = (_surface_cols(np.array([m]), np.array([r]), mk, rk)[0] - R0).ravel()
            row = [m, r, int(((np.abs(mv - m) <= LOCAL_WIN[0]) & (np.abs(rv - r) <= LOCAL_WIN[1])).sum())]
            for outcome in ["cox", "logit"]:
                beta, V = fitted[outcome]
                b, Vb = beta[:k], V[:k, :k]
                l, s = float(Dg @ b), float(np.sqrt(Dg @ Vb @ Dg))
                row.append(f"{np.exp(l):.2f} ({np.exp(l - 1.96 * s):.2f}-{np.exp(l + 1.96 * s):.2f})")
            rows.append(row)
    grid = pd.DataFrame(rows, columns=["MCV", "RDW", "local n", "HR 1-year (95% CI)",
                                       "OR in-hospital (95% CI)"])
    return grid


# -----------------------------------------------------------------------------
# Aim 1b: data-driven thresholds, validated out-of-sample
# -----------------------------------------------------------------------------
def _cut_X(d, cov, lo, hi, rc):
    return np.column_stack([_bessman_dummies(d, lo, hi, rc).values, cov])


def _valid(d, lo, hi, rc):
    n_lo, n_hi = (d.MCV < lo).sum(), (d.MCV > hi).sum()
    n_r = (d.RDW > rc).sum()
    return min(n_lo, n_hi, len(d) - n_lo - n_hi) >= MIN_GROUP and min(n_r, len(d) - n_r) >= MIN_GROUP


def _ll_cut(d, cov, lo, hi, rc):
    X = _cut_X(d, cov, lo, hi, rc)
    X = X[:, X.std(0) > 0]
    return FastCox(d.time_1y.values, d.event_1y.values, X).fit().llf


def search_cuts(d, cov, start=CLASSIC, max_rounds=4, profile=False):
    """Coordinate ascent on the Cox partial likelihood (1-year mortality) over
    (MCV low, MCV high) jointly, then RDW, repeated until stable."""
    lo, hi, rc = start
    for _ in range(max_rounds):
        prev = (lo, hi, rc)
        best = -np.inf
        for a in GRID_LO:
            for b in GRID_HI:
                if _valid(d, a, b, rc):
                    ll = _ll_cut(d, cov, a, b, rc)
                    if ll > best:
                        best, lo, hi = ll, a, b
        best = -np.inf
        for r in GRID_RDW:
            if _valid(d, lo, hi, r):
                ll = _ll_cut(d, cov, lo, hi, r)
                if ll > best:
                    best, rc = ll, r
        if (lo, hi, rc) == prev:
            break
    if not profile:
        return lo, hi, rc
    prof = {"MCV lower cut": [(a, _ll_cut(d, cov, a, hi, rc)) for a in GRID_LO if _valid(d, a, hi, rc)],
            "MCV upper cut": [(b, _ll_cut(d, cov, lo, b, rc)) for b in GRID_HI if _valid(d, lo, b, rc)],
            "RDW cut": [(r, _ll_cut(d, cov, lo, hi, r)) for r in GRID_RDW if _valid(d, lo, hi, r)]}
    return (lo, hi, rc), prof


def threshold_analysis(df, outdir, n_boot=100, n_folds=5):
    """(i) optimal cuts on all data + likelihood profiles, (ii) bootstrap stability,
    (iii) 5-fold CV: cuts chosen in the training folds only, judged on the held-out fold
    against the classic Bessman cuts and the continuous surface."""
    d, mk, rk = surface_data(df)
    cov = covariate_block(d).values
    d = d.reset_index(drop=True)
    best, prof = search_cuts(d, cov, profile=True)

    # --- profile figure
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    classic = dict(zip(["MCV lower cut", "MCV upper cut", "RDW cut"], CLASSIC))
    for ax, (name, pts) in zip(axes, prof.items()):
        x, ll = np.array(pts).T
        ax.plot(x, 2 * (ll.max() - ll), color="#e76f51", marker="o", ms=3)
        ax.axvline(classic[name], color="grey", ls="--", lw=1, label="classic")
        ax.axvline(x[np.argmax(ll)], color="k", lw=1, label="optimum")
        ax.set_xlabel(name.replace("cut", "cut-off") + (" (fL)" if "MCV" in name else " (%)"))
        ax.set_ylabel("Deviance above optimum")
        ax.grid(alpha=.3)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Profile partial likelihood for each threshold (adjusted Cox, 1-year mortality; "
                 "other two thresholds held at their optimum)", fontsize=9)
    save_fig(fig, outdir, "fig13_threshold_profiles")

    # --- bootstrap stability of the selected cuts
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(d), len(d))
        db = d.iloc[i].reset_index(drop=True)
        boots.append(search_cuts(db, cov[i], start=best, max_rounds=2))
    boots = np.array(boots)
    rows = []
    for j, name in enumerate(["MCV lower cut (fL)", "MCV upper cut (fL)", "RDW cut (%)"]):
        lo_ci, hi_ci = np.percentile(boots[:, j], [2.5, 97.5])
        rows.append([name, CLASSIC[j], best[j], f"{lo_ci:g}-{hi_ci:g}",
                     f"{100 * np.mean(np.isclose(boots[:, j], CLASSIC[j])):.0f}",
                     "yes" if lo_ci <= CLASSIC[j] <= hi_ci else "no"])
    cuts = pd.DataFrame(rows, columns=["Threshold", "Classic", "Data-driven (all data)",
                                       f"Bootstrap 95% interval (B={n_boot})",
                                       "% bootstraps selecting classic", "Classic inside interval"])

    # --- cross-validated comparison
    folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=SEED).split(d, d.event_1y))
    res = {k: {"ll": [], "ev": [], "c": [], "auc": [], "logloss": []} for k in
           ["Covariates only", "Bessman (classic cuts)", "Bessman-type (data-driven cuts)",
            "Additive splines MCV + RDW", "Tensor surface MCV x RDW", "Spline RDW only"]}
    fold_cuts = []
    for tr, te in folds:
        dtr, dte = d.iloc[tr], d.iloc[te]
        ctr, cte = cov[tr], cov[te]
        cut = search_cuts(dtr.reset_index(drop=True), ctr, max_rounds=3)
        fold_cuts.append(cut)
        mk_, rk_ = np.percentile(dtr.MCV, KNOT_PCT), np.percentile(dtr.RDW, KNOT_PCT)
        designs = {
            "Covariates only": (ctr, cte),
            "Bessman (classic cuts)": (_cut_X(dtr, ctr, *CLASSIC), _cut_X(dte, cte, *CLASSIC)),
            "Bessman-type (data-driven cuts)": (_cut_X(dtr, ctr, *cut), _cut_X(dte, cte, *cut)),
        }
        for nm, inter in [("Additive splines MCV + RDW", False), ("Tensor surface MCV x RDW", True)]:
            Str = _surface_cols(dtr.MCV.values, dtr.RDW.values, mk_, rk_, inter)[0]
            Ste = _surface_cols(dte.MCV.values, dte.RDW.values, mk_, rk_, inter)[0]
            designs[nm] = (np.column_stack([Str, ctr]), np.column_stack([Ste, cte]))
        Rtr, Rte = rcs_basis(dtr.RDW.values, rk_), rcs_basis(dte.RDW.values, rk_)
        designs["Spline RDW only"] = (np.column_stack([Rtr, ctr]), np.column_stack([Rte, cte]))
        for nm, (Xtr, Xte) in designs.items():
            keep = Xtr.std(0) > 0
            Xtr, Xte = Xtr[:, keep], Xte[:, keep]
            fc = FastCox(dtr.time_1y.values, dtr.event_1y.values, Xtr).fit()
            res[nm]["ll"].append(FastCox(dte.time_1y.values, dte.event_1y.values, Xte).loglike(fc.beta))
            res[nm]["ev"].append(dte.event_1y.sum())
            res[nm]["c"].append(harrell_c(dte.time_1y, dte.event_1y, Xte @ fc.beta))
            lg = LogisticRegression(C=1e6, max_iter=5000)
            sc = StandardScaler().fit(Xtr)
            lg.fit(sc.transform(Xtr), dtr.death_inhosp)
            p = lg.predict_proba(sc.transform(Xte))[:, 1]
            res[nm]["auc"].append(roc_auc_score(dte.death_inhosp, p))
            res[nm]["logloss"].append(-np.mean(dte.death_inhosp * np.log(p) +
                                               (1 - dte.death_inhosp) * np.log(1 - p)))
    ref = np.sum(res["Bessman (classic cuts)"]["ll"])
    rows = []
    for nm, r in res.items():
        rows.append([nm, np.sum(r["ll"]), 2 * (np.sum(r["ll"]) - ref), np.mean(r["c"]), np.std(r["c"]),
                     np.mean(r["auc"]), np.std(r["auc"]), np.mean(r["logloss"])])
    cv = pd.DataFrame(rows, columns=["Model", "Test partial logLik (sum of folds)",
                                     "Test deviance gain vs classic Bessman (+ = better)",
                                     "Test C-index 1-year", "C SD", "Test AUROC in-hospital",
                                     "AUROC SD", "Test log-loss in-hospital"])
    fold_cuts = pd.DataFrame(fold_cuts, columns=["MCV lower", "MCV upper", "RDW"])
    fold_cuts.index = [f"Fold {i + 1}" for i in range(n_folds)]
    return cuts, cv, fold_cuts, pd.DataFrame(boots, columns=["MCV lower", "MCV upper", "RDW"])


# -----------------------------------------------------------------------------
# Aim 1c: Normocytic-heterogeneous - attributable burden and cause coding
# -----------------------------------------------------------------------------
# --- REVISION: standardised (g-computation) attributable fraction --------------------
# Previously: Miettinen's formula PAF_g = (share of deaths in g) x (R - 1) / R with the
# adjusted HR (1-year) or OR (in-hospital) plugged in for the risk ratio R. With 10-20%
# mortality an OR/HR overstates the risk ratio, so that PAF was inflated. Now:
#   logistic: PAF_g = sum_i [p_i - p_i(g -> reference)] / sum_i p_i
#   Cox:      same with 1-year risk 1 - exp(-H0(365) exp(lp_i)) (Breslow baseline)
# "g -> reference" = that group's dummy set to 0, all other covariates unchanged.
from scipy.special import expit as _expit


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
    """Standardised PAF for each entry of `sets` ({label: [columns set to 0]}) from a Cox
    model. Returns {label: (PAF, excess deaths by horizon)}."""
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


def std_paf_logit(X, params, sets, w=None):
    """Standardised PAF from a fitted logistic model. X must contain the columns of
    `params` (including 'const'). Returns {label: (PAF, excess deaths)}."""
    X = pd.DataFrame(X).reset_index(drop=True)
    b = pd.Series(params)
    Xm = X[b.index]
    w = np.ones(len(X)) if w is None else np.asarray(w, float)
    p = _expit(Xm.values @ b.values)
    tot = (w * p).sum()
    out = {}
    for lab, cols in sets.items():
        Xc = Xm.copy()
        Xc[[c for c in cols if c in Xc]] = 0.0
        exc = (w * (p - _expit(Xc.values @ b.values))).sum()
        out[lab] = (exc / tot, exc)
    return out


def _paf_once(d, X, groups):
    """Per group: (adjusted HR 1-year, PAF 1-year, adjusted OR in-hospital, PAF in-hospital,
    excess 1-year deaths, excess in-hospital deaths); standardised PAFs. Key 'ALL' = all
    non-reference groups set to the reference together."""
    d = d.reset_index(drop=True)
    X = X.reset_index(drop=True)
    f = PHReg(d.time_1y.values, X.values, status=d.event_1y.values, ties="efron").fit()
    Xc = sm.add_constant(X, has_constant="add")
    lg = sm.Logit(d.death_inhosp.values, Xc).fit(disp=0, maxiter=200)
    sets = {g: [g] for g in groups if g in X.columns}
    sets["ALL"] = [g for g in groups if g in X.columns]
    pc = std_paf_cox(d.time_1y.values, d.event_1y.values, X, f.params, sets, 365.0)
    pl = std_paf_logit(Xc, lg.params, sets)
    out = {}
    for g in sets:
        hr = np.exp(f.params[list(X.columns).index(g)]) if g != "ALL" else np.nan
        orr = np.exp(lg.params[g]) if g != "ALL" else np.nan
        out[g] = (hr, pc[g][0], orr, pl[g][0], pc[g][1], pl[g][1])
    return out


def attributable_burden(df, outdir, n_boot=200):
    """Standardised (g-computation) population attributable fraction for each Bessman group,
    1-year (Cox) and in-hospital (logistic), adjusted for covariate_block; bootstrap
    percentile CIs. Answers: which group carries the most excess deaths at the population level?"""
    d = df[df.bessman.notna()].reset_index(drop=True)
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]

    def design(dd):
        E = pd.DataFrame({b: (dd.bessman == b).astype(float) for b in groups}, index=dd.index)
        X = pd.concat([E, covariate_block(dd)], axis=1)
        return X.loc[:, X.std() > 0]

    est = _paf_once(d, design(d), groups)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(n_boot):
        db = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
        try:
            bs.append(_paf_once(db, design(db), groups))
        except Exception:
            continue
    print(f"PAF bootstrap: {len(bs)}/{n_boot} replicates succeeded")

    def ci(g, k):
        arr = np.array([b[g][k] for b in bs if g in b])
        return np.nanpercentile(arr, [2.5, 97.5])

    rows = []
    for g in groups + ["ALL"]:
        if g not in est:
            continue
        lo1, hi1 = ci(g, 1)
        loi, hii = ci(g, 3)
        if g == "ALL":
            lab, n_txt, dth, hr = "All non-reference groups", f"{int((d.bessman != BESSMAN_REF).sum())}", "", ""
        else:
            n = int((d.bessman == g).sum())
            lab, n_txt = g, f"{n} ({100 * n / len(d):.1f})"
            dth = (f"{int(d.event_1y[d.bessman == g].sum())} "
                   f"({100 * d.event_1y[d.bessman == g].sum() / d.event_1y.sum():.1f})")
            hr = f"{est[g][0]:.2f}"
        rows.append([lab, n_txt, dth, hr,
                     f"{100 * est[g][1]:.1f} ({100 * lo1:.1f} to {100 * hi1:.1f})", round(est[g][4]),
                     f"{100 * est[g][3]:.1f} ({100 * loi:.1f} to {100 * hii:.1f})", round(est[g][5])])
    tab = pd.DataFrame(rows, columns=["Group (ref: Normocytic-homogeneous)", "n (% cohort)",
                                      "1-year deaths (% of all)", "Adjusted HR",
                                      "Standardised PAF 1-year, % (95% CI)", "Excess 1-year deaths",
                                      "Standardised PAF in-hospital, % (95% CI)", "Excess in-hospital deaths"])

    # figure: share of cohort vs share of attributable deaths
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(groups))
    paf = np.array([est[g][1] for g in groups]) * 100
    arr = np.array([[b[g][1] for g in groups] for b in bs]) * 100
    err = np.vstack([paf - np.percentile(arr, 2.5, 0), np.percentile(arr, 97.5, 0) - paf])
    cols = [COLORS[g.split("-")[0]] for g in groups]
    ax.barh(y, paf, xerr=err, color=cols, alpha=.85, capsize=3)
    ax.axvline(0, color="k", lw=.7)
    ax.set_yticks(y, [f"{g}\n({100 * (d.bessman == g).mean():.0f}% of cohort)" for g in groups],
                  fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Standardised population attributable fraction of 1-year deaths (%)")
    ax.set_title("Excess 1-year mortality by Bessman group (adjusted, vs normocytic-homogeneous)")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    save_fig(fig, outdir, "fig14_attributable_fraction")
    return tab


# ICD tiers for how the anaemia itself was coded at discharge (index admission)
ANAEMIA_CODE_TIERS = [
    ("Specific cause coded",
     {10: r"D5[0-9]|D6[01]|D46|D6481", 9: r"28[0-4]|2387[2-5]|2853"}),
    ("Blood loss / chronic disease / CKD / neoplastic",
     {10: r"D62|D63", 9: r"2851|2852"}),
    ("Unspecified anaemia only", {10: r"D64", 9: r"2858|2859"}),
]


def _read_dx(df, key, diag_path):
    ids = set(df[key].dropna().astype("int64"))
    parts = []
    for ch in pd.read_csv(diag_path, usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
                          dtype={"icd_code": str}, chunksize=1_000_000):
        parts.append(ch[ch[key].isin(ids)])
    dx = pd.concat(parts, ignore_index=True)
    dx["icd_code"] = dx.icd_code.str.strip().str.upper()
    return dx


def _flag(dx, key, pat):
    m = np.zeros(len(dx), bool)
    for ver, rx in pat.items():
        m |= (dx.icd_version == ver).values & dx.icd_code.str.match(f"(?:{rx})", na=False).values
    return set(dx.loc[m, key])


def anaemia_coding(df, key, diag_path, workup_path=None):
    """How was the anaemia recorded at discharge, by Bessman group? Hierarchical tiers:
    specific cause > blood loss / chronic disease > unspecified only > no anaemia code.
    Optionally merges a work-up table (see SQL below) to show how often haematinics
    were measured during the admission."""
    dx = _read_dx(df, key, diag_path)
    d = df[df.bessman.notna()].copy()
    tier = pd.Series("No anaemia code", index=d.index, dtype=object)
    done = pd.Series(False, index=d.index)
    for name, pat in ANAEMIA_CODE_TIERS:
        hit = d[key].isin(_flag(dx, key, pat))
        tier[hit & ~done] = name
        done |= hit
    d["anaemia_coding"] = tier
    order = [t[0] for t in ANAEMIA_CODE_TIERS] + ["No anaemia code"]
    ct = pd.crosstab(d.bessman, d.anaemia_coding).reindex(index=BESSMAN_ORDER, columns=order, fill_value=0)
    pct = (100 * ct.div(ct.sum(1), axis=0)).round(1)
    tab = ct.astype(str) + " (" + pct.astype(str) + ")"
    tab["N"] = ct.sum(1)
    p = stats.chi2_contingency(ct.values)[1]
    # NH vs NHom: unspecified-or-none
    un = d.anaemia_coding.isin(["Unspecified anaemia only", "No anaemia code"])
    t2 = [[(un & (d.bessman == NH)).sum(), (~un & (d.bessman == NH)).sum()],
          [(un & (d.bessman == BESSMAN_REF)).sum(), (~un & (d.bessman == BESSMAN_REF)).sum()]]
    orr, pf = stats.fisher_exact(t2)
    tests = pd.DataFrame([["Coding tier x Bessman group", "Chi-square", np.nan, p],
                          [f"Unspecified/no code: {NH} vs {BESSMAN_REF}", "Fisher OR", orr, pf]],
                         columns=["Comparison", "Test", "Statistic", "p"])
    work = None
    if workup_path and os.path.exists(workup_path):
        w = pd.read_csv(workup_path)
        tests_cols = [c for c in w.columns if c != "hadm_id"]
        dw = d.merge(w, on="hadm_id", how="left")
        dw[tests_cols] = dw[tests_cols].fillna(0).astype(int)
        dw["any_haematinic"] = dw[tests_cols].max(1)
        work = dw.groupby("bessman", observed=False)[tests_cols + ["any_haematinic"]].mean().mul(100).round(1)
        work = work.reindex(BESSMAN_ORDER)
    return tab, tests, work, d[[key, "anaemia_coding"]]


# Optional - run in your MIMIC-IV PostgreSQL, export as anaemia_workup.csv, upload it.
# One row per index admission; 1 = test measured at least once during that admission.
WORKUP_SQL = """
SELECT le.hadm_id,
  MAX(CASE WHEN di.label ILIKE '%ferritin%'                    THEN 1 ELSE 0 END) AS ferritin,
  MAX(CASE WHEN di.label ILIKE ANY (ARRAY['iron','%transferrin%','%iron binding%'])
                                                               THEN 1 ELSE 0 END) AS iron_studies,
  MAX(CASE WHEN di.label ILIKE '%vitamin b12%'                 THEN 1 ELSE 0 END) AS b12,
  MAX(CASE WHEN di.label ILIKE '%folate%'                      THEN 1 ELSE 0 END) AS folate,
  MAX(CASE WHEN di.label ILIKE '%reticulocyte%'                THEN 1 ELSE 0 END) AS reticulocytes,
  MAX(CASE WHEN di.label ILIKE ANY (ARRAY['%haptoglobin%','%ld(ldh)%','%lactate dehydrogenase%'])
                                                               THEN 1 ELSE 0 END) AS haemolysis_screen
FROM mimiciv_hosp.labevents le
JOIN mimiciv_hosp.d_labitems di ON di.itemid = le.itemid
JOIN cohort_hadm c ON c.hadm_id = le.hadm_id   -- table of your 5,924 index hadm_ids
GROUP BY le.hadm_id;
"""


# -----------------------------------------------------------------------------
# Aim 2: red-cell morphology as a screen for a marrow-failure-like phenotype
# -----------------------------------------------------------------------------
MARROW_ICD = ["mds", "haem_malignancy", "aplastic_anaemia", "other_marrow_failure"]
CHEMO_DRUG = {10: r"D61810|D61811|D6481|T451X5|T42[0-7]X5|Z5111|Z5112",
              9: r"28411|28412|2853|E9331|E936|V5811|V5812"}


def _wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = proportion_confint(k, n, method="wilson")
    return k / n, lo, hi


def _lr_ci(sens, spec, n1, n0, tp, tn, positive=True):
    """Likelihood ratio with log-method 95% CI (Simel 1991)."""
    fn, fp = n1 - tp, n0 - tn
    if positive:
        if fp == 0 or tp == 0:
            return np.nan, np.nan, np.nan
        lr = sens / (1 - spec)
        se = np.sqrt(1 / tp - 1 / n1 + 1 / fp - 1 / n0)
    else:
        if tn == 0 or fn == 0:
            return np.nan, np.nan, np.nan
        lr = (1 - sens) / spec
        se = np.sqrt(1 / fn - 1 / n1 + 1 / tn - 1 / n0)
    return lr, lr * np.exp(-1.96 * se), lr * np.exp(1.96 * se)


def diag_metrics(test, ref):
    test, ref = np.asarray(test).astype(bool), np.asarray(ref).astype(bool)
    tp, fp = int((test & ref).sum()), int((test & ~ref).sum())
    fn, tn = int((~test & ref).sum()), int((~test & ~ref).sum())
    n1, n0 = tp + fn, tn + fp
    se, sel, seh = _wilson(tp, n1)
    sp, spl, sph = _wilson(tn, n0)
    pv, pvl, pvh = _wilson(tp, tp + fp)
    nv, nvl, nvh = _wilson(tn, tn + fn)
    lp_, lpl, lph = _lr_ci(se, sp, n1, n0, tp, tn, True)
    ln_, lnl, lnh = _lr_ci(se, sp, n1, n0, tp, tn, False)
    f = lambda a, b, c, s=100: "" if np.isnan(a) else f"{s * a:.1f} ({s * b:.1f}-{s * c:.1f})"
    g = lambda a, b, c: "" if np.isnan(a) else f"{a:.2f} ({b:.2f}-{c:.2f})"
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Prevalence %": round(100 * n1 / (n1 + n0), 1),
            "Sensitivity % (95% CI)": f(se, sel, seh), "Specificity % (95% CI)": f(sp, spl, sph),
            "PPV % (95% CI)": f(pv, pvl, pvh), "NPV % (95% CI)": f(nv, nvl, nvh),
            "LR+ (95% CI)": g(lp_, lpl, lph), "LR- (95% CI)": g(ln_, lnl, lnh),
            "_raw": (se, sel, seh, sp, spl, sph, pv, pvl, pvh)}


def marrow_screen_data(df, flags, key, diag_path):
    d = df.merge(flags[[key] + MARROW_ICD + ["solid_cancer"]], on=key, how="left")
    d[MARROW_ICD + ["solid_cancer"]] = d[MARROW_ICD + ["solid_cancer"]].fillna(0)
    dx = _read_dx(d, key, diag_path)
    d["chemo_drug"] = d[key].isin(_flag(dx, key, CHEMO_DRUG)).astype(int)
    d = d[d.MCV.notna() & d.RDW.notna() & d.Platelets.notna() & d.WBC.notna()].copy()
    d["marrow_icd"] = d[MARROW_ICD].max(1).astype(int)
    d["marrow_like"] = (d.marrow_icd.astype(bool) & (d.multilineage == 1)).astype(int)
    return d.reset_index(drop=True)


def marrow_screen(d):
    """Diagnostic accuracy of Bessman-based index tests (index CBC, first admission)
    against three reference standards; whole cohort and two clinically relevant subsets."""
    tests = {
        "Macrocytic (MCV >100 fL)": d.MCV > 100,
        f"RDW >{RDW_CUT}% (any MCV)": d.RDW > RDW_CUT,
        f"{MH}": d.bessman == MH,
        "Any morphology other than normocytic-homogeneous": d.bessman != BESSMAN_REF,
        f"{MH} AND multilineage cytopenia": (d.bessman == MH) & (d.multilineage == 1),
        "Macrocytic AND multilineage cytopenia": (d.MCV > 100) & (d.multilineage == 1),
    }
    refs = {
        "Marrow disorder (ICD: MDS / haem malignancy / aplastic anaemia / other marrow failure)": d.marrow_icd,
        "Multilineage cytopenia (lab: platelets <150 and/or WBC <4)": d.multilineage,
        "Marrow-failure-like phenotype (multilineage cytopenia + marrow ICD)": d.marrow_like,
    }
    pops = {
        "All anaemic inpatients": np.ones(len(d), bool),
        "Excluding chemotherapy/drug-related codes and solid cancer":
            ((d.chemo_drug == 0) & (d.solid_cancer == 0)).values,
        "Within multilineage cytopenia only": (d.multilineage == 1).values,
    }
    rows = []
    for pname, pm in pops.items():
        for rname, r in refs.items():
            # a test that contains the reference definition is circular -> skipped
            for tname, t in tests.items():
                circular = ("multilineage" in tname and "Multilineage" in rname) or \
                           ("multilineage" in tname and "phenotype" in rname) or \
                           (pname.startswith("Within") and ("Multilineage" in rname or "multilineage" in tname
                                                            or "phenotype" in rname))
                if circular or r[pm].sum() < 5:
                    continue
                m = diag_metrics(t[pm], r[pm])
                rows.append({"Population": pname, "n": int(pm.sum()), "Reference standard": rname,
                             "Index test": tname, **m})
    return pd.DataFrame(rows)


def _cbc_matrix(d, cols, kn):
    parts = []
    for c in cols:
        x = d[c].values.astype(float)
        if c in ("Platelets", "WBC"):
            x = np.log(np.clip(x, 0.1, None))
        if c in ("age",) or c == "female":
            parts.append(x[:, None])
        else:
            parts.append(rcs_basis(x, kn[c]))
    return pd.DataFrame(np.column_stack(parts))


CIRCULAR_COLS = {"marrow_like": {"Platelets", "WBC"}}


def marrow_auc(d, outdir, ref="marrow_icd", n_boot=1000):
    """Continuous CBC models (cross-validated, tuned-L2 logistic with splines) for the ICD
    marrow-disorder reference. Key question: do MCV/RDW add to platelets + WBC + Hb?"""
    sets = {
        "MCV": ["MCV"], "RDW": ["RDW"], "MCV + RDW": ["MCV", "RDW"],
        "Hb + platelets + WBC": ["Hemoglobin", "Platelets", "WBC"],
        "Full CBC (Hb, platelets, WBC, MCV, RDW)": ["Hemoglobin", "Platelets", "WBC", "MCV", "RDW"],
        "Full CBC + age + sex": ["Hemoglobin", "Platelets", "WBC", "MCV", "RDW", "age", "female"],
    }
    # The marrow-like phenotype is DEFINED partly by platelets/WBC (multilineage cytopenia),
    # so any model containing them would be circular -> those models are not fitted.
    banned = CIRCULAR_COLS.get(ref, set())
    sets = {k: v for k, v in sets.items() if not set(v) & banned}
    dd = d[d.Hemoglobin.notna()].reset_index(drop=True)
    y = dd[ref].astype(int)
    kn = {}
    for c in ["MCV", "RDW", "Hemoglobin", "Platelets", "WBC"]:
        x = dd[c].values.astype(float)
        if c in ("Platelets", "WBC"):
            x = np.log(np.clip(x, 0.1, None))
        kn[c] = np.percentile(x, KNOT_PCT)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(dd, y))
    preds, rows = {}, []
    rng = np.random.default_rng(SEED)
    for name, cols in sets.items():
        X = _cbc_matrix(dd, cols, kn)
        p = oof_predict(make_lr_tuned, X, y, folds)
        preds[name] = p
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if y.values[i].sum() > 0:
                bs.append(roc_auc_score(y.values[i], p[i]))
        rows.append([name, roc_auc_score(y, p), *np.percentile(bs, [2.5, 97.5]),
                     average_precision_score(y, p)])
    perf = pd.DataFrame(rows, columns=["CBC model", "AUROC (5-fold CV)", "CI low", "CI high", "AUPRC"])
    perf.insert(0, "Reference", ref)
    perf["n"], perf["cases"] = len(y), int(y.sum())
    comps = [("Hb + platelets + WBC", "Full CBC (Hb, platelets, WBC, MCV, RDW)",
              "Adding MCV + RDW to Hb + platelets + WBC"),
             ("MCV", "MCV + RDW", "Adding RDW to MCV"),
             ("RDW", "MCV + RDW", "Adding MCV to RDW")]
    drows = []
    for a, b, label in comps:
        if a in preds and b in preds:
            drows.append([ref, label, *boot_delta_auc(y, preds[a], preds[b], n_boot)])
    delta = pd.DataFrame(drows, columns=["Reference", "Comparison", "delta_AUROC", "CI_low",
                                         "CI_high", "p_boot"])
    perf["Note"] = ("platelet/WBC models omitted: they define this reference (circular)"
                    if banned else "")
    fig, ax = plt.subplots(figsize=(5.2, 5))
    palette = ["#9aa5b1", "#577590", "#2a9d8f", "#f4a261", "#e76f51", "#264653"]
    for (name, p), c in zip(preds.items(), palette):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, lw=1.4, label=f"{name} ({roc_auc_score(y, p):.3f})")
    for tname, t in [("MCV >100", dd.MCV > 100), (MH, dd.bessman == MH),
                     (f"RDW >{RDW_CUT}", dd.RDW > RDW_CUT)]:
        m = diag_metrics(t, y)["_raw"]
        ax.plot(1 - m[3], m[0], "o", color="k", ms=5)
        ax.annotate(tname, (1 - m[3], m[0]), textcoords="offset points", xytext=(5, -10), fontsize=7)
    ax.plot([0, 1], [0, 1], color="grey", lw=.7, ls="--")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title(("Index CBC vs coded haem malignancy / marrow disorder" if ref == "marrow_icd" else
                  "Red-cell indices vs marrow-failure-like phenotype")
                 + "\n(5-fold cross-validated; dots = Bessman rules)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(alpha=.3)
    fig.tight_layout()
    save_fig(fig, outdir, f"fig16_roc_marrow_{ref}")
    return perf, delta


def marrow_forest(acc, outdir):
    """Sensitivity / specificity / PPV of the Bessman-based tests for the ICD reference."""
    sub = acc[acc["Reference standard"].str.startswith("Marrow disorder")]
    pops = list(dict.fromkeys(sub.Population))
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.55 * len(sub) + 1.5), sharey=True)
    short = {"All anaemic inpatients": "all",
             "Excluding chemotherapy/drug-related codes and solid cancer": "no chemo/solid cancer",
             "Within multilineage cytopenia only": "multilineage only"}
    labels = [f"{r['Index test'].replace('Any morphology other than', 'Not')} [{short.get(r['Population'], r['Population'])}]"
              for _, r in sub.iterrows()]
    y = np.arange(len(sub))
    shades = dict(zip(pops, ["#264653", "#2a9d8f", "#e76f51"]))
    for ax, (k, title) in zip(axes, [(0, "Sensitivity (%)"), (3, "Specificity (%)"), (6, "PPV (%)")]):
        for yi, (_, r) in zip(y, sub.iterrows()):
            v = np.array(r["_raw"][k:k + 3]) * 100
            ax.errorbar(v[0], yi, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o",
                        color=shades[r.Population], ms=4, capsize=2)
        ax.set_title(title)
        ax.set_xlim(0, 100)
        ax.grid(axis="x", alpha=.3)
    axes[0].set_yticks(y, labels, fontsize=7)
    axes[0].invert_yaxis()
    fig.suptitle("Red-cell morphology as a screen for coded marrow disorder", fontsize=10)
    fig.tight_layout()
    save_fig(fig, outdir, "fig15_marrow_screen_accuracy")
