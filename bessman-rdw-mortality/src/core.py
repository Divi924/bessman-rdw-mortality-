# -----------------------------------------------------------------------------
# Core setup: constants, cohort builder, comorbidity flags, models, metrics, figures
# Source: notebooks/Final_run_with_all_corrections.ipynb (cell 3 'Setup')
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# 3. Setup
import os
import re
import shutil
import warnings

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.compare import compare_survival
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv
from statsmodels.duration.hazard_regression import PHReg
from xgboost import XGBClassifier
from IPython.display import Image, display

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)


# Files are already in this Colab session -> no upload step
def _find(*names):
    for n in names:
        if os.path.exists(n):
            return n
    raise FileNotFoundError(f"None of {names} found in {os.getcwd()} - upload it first")

INPUT_PATH = next((f for f in os.listdir('.') if 'symile' in f.lower() and f.endswith('.csv')),
                  'symile_mimic_data.csv')
DIAG_PATH = _find("diagnoses_icd.csv", "diagnoses_icd.csv.gz")
DICT_PATH = _find("d_icd_diagnoses.csv", "d_icd_diagnoses.csv.gz")
OUTDIR = "results"
os.makedirs(OUTDIR, exist_ok=True)
print("Cohort file:", INPUT_PATH, "| diagnoses:", DIAG_PATH, "| dictionary:", DICT_PATH)

LAB_NAMES = {
    "51221": "Hematocrit", "51265": "Platelets", "50912": "Creatinine",
    "50971": "Potassium", "51222": "Hemoglobin", "51301": "WBC",
    "51249": "MCHC", "51279": "RBC", "51250": "MCV", "51248": "MCH",
    "51277": "RDW", "51006": "BUN", "50983": "Sodium", "50902": "Chloride",
    "50882": "Bicarbonate", "50868": "Anion_gap", "50931": "Glucose",
    "50960": "Magnesium", "50893": "Calcium", "50970": "Phosphate",
    "51237": "INR", "51274": "PT", "51275": "PTT", "51146": "Basophils_pct",
    "51256": "Neutrophils_pct", "51254": "Monocytes_pct",
    "51200": "Eosinophils_pct", "51244": "Lymphocytes_pct", "52172": "RDW_SD",
    "50934": "H_index", "51678": "L_index", "50947": "I_index",
    "50861": "ALT", "50878": "AST", "50813": "Lactate", "50863": "ALP",
    "50885": "Bilirubin", "50820": "pH", "50862": "Albumin",
    "50802": "Base_excess", "50821": "pO2", "50804": "Total_CO2",
    "50818": "pCO2", "52075": "Abs_neutrophils", "52073": "Abs_eosinophils",
    "52074": "Abs_monocytes", "52069": "Abs_basophils",
    "51133": "Abs_lymphocytes", "50910": "CK", "52135": "Immature_gran",
}

# Red-cell indices that encode MCV (Hct/RBC*10 = MCV) -> excluded to avoid leakage.
# Hemoglobin is kept: it defines anaemia severity and is a key confounder.
RBC_INDICES = ["Hematocrit", "RBC", "MCHC", "MCH", "MCV", "RDW", "RDW_SD"]
# Serum interference indices (haemolysis/icterus/lipaemia) are QC values, not biology.
QC_INDICES = ["H_index", "I_index", "L_index"]
MCV_ORDER = ["Microcytic", "Normocytic", "Macrocytic"]
PATTERN_ORDER = ["Isolated anaemia", "Bicytopenia", "Pancytopenia"]
RDW_CUT = 14.5   # Bessman: RDW-CV > 14.5% = heterogeneous (check your lab's upper limit)
# Alternative cut-offs for the sensitivity analysis. 15.5% is the usual upper
# reference limit for RDW (itemid 51277) in MIMIC-IV - confirm with
# labevents.ref_range_upper in your PostgreSQL copy and edit if needed.
RDW_CUTS_SENS = [14.0, 14.5, 15.0, 15.5]
BESSMAN_ORDER = [f"{m}-{h}" for m in MCV_ORDER for h in ("homogeneous", "heterogeneous")]
BESSMAN_REF = "Normocytic-homogeneous"
COLORS = {"Microcytic": "#2a9d8f", "Normocytic": "#577590", "Macrocytic": "#e76f51"}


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


def build_cohort(path):
    df = pd.read_csv(path)
    df = df.rename(columns=LAB_NAMES)
    n0 = len(df)
    flow = [("All admissions", n0, df.subject_id.nunique())]

    df["admittime"] = pd.to_datetime(df["admittime"])
    df["dod"] = pd.to_datetime(df["dod"])

    df = df[df["MCV"].notna() & df["Hemoglobin"].notna()]
    flow.append(("MCV and Hb available", len(df), df.subject_id.nunique()))

    # WHO anaemia: Hb < 13 g/dL (men), < 12 g/dL (women)
    df["female"] = (df["gender"] == "F").astype(int)
    df["anaemia"] = np.where(df.female == 1, df.Hemoglobin < 12, df.Hemoglobin < 13)
    df = df[df.anaemia]
    flow.append(("Anaemic (WHO)", len(df), df.subject_id.nunique()))

    # First admission per patient -> independent observations
    df = df.sort_values(["subject_id", "admittime"]).groupby("subject_id").head(1).copy()
    flow.append(("First admission per patient", len(df), df.subject_id.nunique()))

    # MCV class
    df["MCV_class"] = pd.cut(df.MCV, [-np.inf, 80, 100, np.inf], right=True,
                             labels=MCV_ORDER)
    df.loc[df.MCV == 80, "MCV_class"] = "Normocytic"  # 80-100 inclusive
    df["MCV_class"] = pd.Categorical(df.MCV_class, MCV_ORDER)

    # Bessman classification: MCV class x RDW (homogeneous / heterogeneous)
    df["RDW_high"] = (df.RDW > RDW_CUT).astype(int)
    bes = df.MCV_class.astype(str) + "-" + np.where(df.RDW_high == 1, "heterogeneous", "homogeneous")
    df["bessman"] = pd.Categorical(bes.where(df.RDW.notna()), BESSMAN_ORDER)

    # Cytopenia pattern (ANC is mostly missing, so total WBC < 4 is used)
    df["low_plt"] = (df.Platelets < 150).astype(int)
    df["low_wbc"] = (df.WBC < 4).astype(int)
    n_lin = 1 + df.low_plt + df.low_wbc
    df["pattern"] = pd.Categorical(
        n_lin.map({1: PATTERN_ORDER[0], 2: PATTERN_ORDER[1], 3: PATTERN_ORDER[2]}),
        PATTERN_ORDER)
    df["multilineage"] = (n_lin >= 2).astype(int)

    # Covariates
    df["emergency"] = df.admission_type.str.contains("EMER|URGENT", na=False).astype(int)
    df["age10"] = df.age / 10

    # Outcomes
    df["death_inhosp"] = df.hospital_expire_flag.astype(int)
    days = (df.dod - df.admittime.dt.normalize()).dt.days
    df["event_1y"] = (days.notna() & (days <= 365)).astype(int)
    # MIMIC records out-of-hospital deaths up to 1 year after discharge:
    # patients without a death date are treated as alive and censored at 365 days.
    df["time_1y"] = np.where(df.event_1y == 1, days.clip(lower=0) + 0.5, 365.0)

    return df.reset_index(drop=True), pd.DataFrame(
        flow, columns=["Step", "Admissions", "Patients"])


def table1(df):
    rows = []
    g = df.groupby("MCV_class", observed=False)

    def add_cat(label, mask):
        counts = [int(mask[df.MCV_class == c].sum()) for c in MCV_ORDER]
        ns = [int((df.MCV_class == c).sum()) for c in MCV_ORDER]
        ct = np.array([counts, [n - k for n, k in zip(ns, counts)]])
        p = stats.chi2_contingency(ct)[1] if ct.min() >= 0 and ct.sum(0).min() > 0 else np.nan
        tot = int(mask.sum())
        rows.append([label, f"{tot} ({100 * tot / len(df):.1f})"]
                    + [f"{k} ({100 * k / n:.1f})" for k, n in zip(counts, ns)] + [p])

    def add_cont(label, col):
        vals = [df.loc[df.MCV_class == c, col].dropna() for c in MCV_ORDER]
        p = stats.kruskal(*vals)[1]
        fmt = lambda s: f"{s.median():.1f} [{s.quantile(.25):.1f}-{s.quantile(.75):.1f}]"
        rows.append([label, fmt(df[col].dropna())] + [fmt(v) for v in vals] + [p])

    rows.append(["N", str(len(df))] + [str(int(n)) for n in g.size()] + [np.nan])
    add_cont("Age, years", "age")
    add_cat("Female, n (%)", df.female == 1)
    add_cat("Emergency admission, n (%)", df.emergency == 1)
    for col in ["Hemoglobin", "MCV", "RDW", "Platelets", "WBC", "Creatinine", "BUN",
                "Bilirubin", "ALT", "Albumin", "INR"]:
        add_cont(f"{col}, median [IQR]", col)
    for p_ in PATTERN_ORDER:
        add_cat(f"{p_}, n (%)", df.pattern == p_)
    add_cat("In-hospital death, n (%)", df.death_inhosp == 1)
    add_cat("1-year death, n (%)", df.event_1y == 1)
    out = pd.DataFrame(rows, columns=["Variable", "Overall"] + MCV_ORDER + ["p"])
    out["p"] = out["p"].map(lambda x: "" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}"))
    return out


def km_plots(df, outdir):
    y = Surv.from_arrays(df.event_1y.astype(bool), df.time_1y)
    res = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for c in MCV_ORDER:
        m = df.MCV_class == c
        t, s = kaplan_meier_estimator(df.event_1y[m].astype(bool), df.time_1y[m])
        axes[0].step(t, s, where="post", color=COLORS[c], label=f"{c} (n={m.sum()})")
    chi, p = compare_survival(y, df.MCV_class.astype(str).values)
    res["log-rank MCV class"] = (chi, p)
    axes[0].set_title(f"1-year survival by MCV class (log-rank p={p:.1e})")

    df2 = df.assign(grp=df.MCV_class.astype(str) + " / "
                    + np.where(df.multilineage == 1, "multilineage", "isolated"))
    styles = {"isolated": "-", "multilineage": "--"}
    for c in MCV_ORDER:
        for k in ["isolated", "multilineage"]:
            m = df2.grp == f"{c} / {k}"
            if m.sum() < 20:
                continue
            t, s = kaplan_meier_estimator(df2.event_1y[m].astype(bool), df2.time_1y[m])
            axes[1].step(t, s, where="post", color=COLORS[c], ls=styles[k],
                         label=f"{c}, {k} (n={m.sum()})")
    chi, p = compare_survival(y, df2.grp.values)
    res["log-rank MCV x lineage"] = (chi, p)
    axes[1].set_title(f"By MCV class and cytopenia lineage (log-rank p={p:.1e})")

    for ax in axes:
        ax.set_xlabel("Days from admission")
        ax.set_ylabel("Survival probability")
        ax.set_xlim(0, 365)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save_fig(fig, outdir, "fig1_kaplan_meier")
    return pd.DataFrame(res, index=["chi2", "p"]).T


ADJ_CONT = ["age10", "Hemoglobin", "log_Creatinine", "log_Bilirubin", "Albumin", "log_INR"]


def regression_design(df, adjusted=True, interaction=False):
    X = pd.DataFrame(index=df.index)
    X["Microcytic"] = (df.MCV_class == "Microcytic").astype(float)
    X["Macrocytic"] = (df.MCV_class == "Macrocytic").astype(float)
    if interaction:
        X["Multilineage"] = df.multilineage.astype(float)
        X["Microcytic x Multilineage"] = X.Microcytic * X.Multilineage
        X["Macrocytic x Multilineage"] = X.Macrocytic * X.Multilineage
    elif adjusted:
        X["Bicytopenia"] = (df.pattern == "Bicytopenia").astype(float)
        X["Pancytopenia"] = (df.pattern == "Pancytopenia").astype(float)
    if adjusted:
        tmp = df.copy()
        for c in ["Creatinine", "Bilirubin", "INR"]:
            tmp[f"log_{c}"] = np.log(tmp[c].clip(lower=0.01))
        for c in ADJ_CONT:
            X[f"{c}_missing"] = tmp[c].isna().astype(float)
            X[c] = tmp[c].fillna(tmp[c].median())
        X = X.loc[:, X.std() > 0]  # drop all-zero missing indicators
        X["Female"] = df.female.astype(float)
        X["Emergency"] = df.emergency.astype(float)
    return X


def fmt_ratio(est, lo, hi, p):
    return f"{est:.2f} ({lo:.2f}-{hi:.2f})", ("<0.001" if p < 0.001 else f"{p:.3f}")


def logistic_models(df):
    out = []
    for name, kw in [("Unadjusted", dict(adjusted=False)),
                     ("Adjusted", dict(adjusted=True)),
                     ("Interaction", dict(adjusted=True, interaction=True))]:
        X = sm.add_constant(regression_design(df, **kw))
        fit = sm.Logit(df.death_inhosp, X).fit(disp=0)
        ci = np.exp(fit.conf_int())
        for v in X.columns[1:]:
            if v.endswith("_missing"):
                continue
            or_, p = fmt_ratio(np.exp(fit.params[v]), ci.loc[v, 0], ci.loc[v, 1], fit.pvalues[v])
            out.append([name, v, or_, p])
    return pd.DataFrame(out, columns=["Model", "Variable", "OR (95% CI)", "p"])


def grambsch_therneau(fit, names, time, event):
    """Grambsch-Therneau test of proportional hazards (as in R survival::cox.zph,
    transform="km"): scaled Schoenfeld residuals regressed on 1 - KM(t).
    Returns per-variable rho / chi2 (1 df) / p, plus a GLOBAL test (p df)."""
    time = np.asarray(time, float)
    ev = np.asarray(event).astype(bool)
    r = np.asarray(fit.schoenfeld_residuals)[ev]
    V = np.asarray(fit.cov_params())
    tk, sk = kaplan_meier_estimator(ev, time)
    idx = np.searchsorted(tk, time[ev], side="left") - 1      # KM just before t
    g = 1 - np.where(idx >= 0, sk[np.clip(idx, 0, None)], 1.0)
    gc = g - g.mean()
    d, ss = ev.sum(), (gc ** 2).sum()
    U = gc @ r
    VU = V @ U
    scaled = d * r @ V + np.asarray(fit.params)                 # scaled Schoenfeld residuals
    rows = []
    for j, v in enumerate(names):
        chi = d * VU[j] ** 2 / (V[j, j] * ss)
        rows.append([v, stats.pearsonr(gc, scaled[:, j])[0], chi, stats.chi2.sf(chi, 1)])
    chi_g = d * U @ V @ U / ss
    rows.append(["GLOBAL", np.nan, chi_g, stats.chi2.sf(chi_g, len(names))])
    return pd.DataFrame(rows, columns=["Variable", "rho_scaled_resid_vs_KM_time", "chi2", "p"])


def cox_models(df):
    out, ph = [], None
    for name, kw in [("Unadjusted", dict(adjusted=False)),
                     ("Adjusted", dict(adjusted=True)),
                     ("Interaction", dict(adjusted=True, interaction=True))]:
        X = regression_design(df, **kw)
        fit = PHReg(df.time_1y.values, X.values, status=df.event_1y.values,
                    ties="efron").fit()
        hr, ci = np.exp(fit.params), np.exp(fit.conf_int())
        for i, v in enumerate(X.columns):
            if v.endswith("_missing"):
                continue
            s, p = fmt_ratio(hr[i], ci[i, 0], ci[i, 1], fit.pvalues[i])
            out.append([name, v, s, p])
        if name == "Adjusted":
            ph = grambsch_therneau(fit, list(X.columns), df.time_1y.values,
                                   df.event_1y.values)
    return pd.DataFrame(out, columns=["Model", "Variable", "HR (95% CI)", "p"]), ph

TIME_SPLIT = 30  # days


def time_split_cox(df, design_fn, exposures, split=TIME_SPLIT):
    """Period-specific adjusted HRs (0-split days, split-365 days).
    Early: follow-up censored at `split`. Late: patients alive at `split`,
    with time re-zeroed at `split` (landmark)."""
    out = []
    early_t = np.minimum(df.time_1y.values, split)
    early_e = ((df.event_1y.values == 1) & (df.time_1y.values <= split)).astype(int)
    late = df.time_1y.values > split
    for label, d, t, e in [(f"0-{split} days", df, early_t, early_e),
                           (f"{split}-365 days", df[late], df.time_1y.values[late] - split,
                            df.event_1y.values[late])]:
        X = design_fn(d)
        fit = PHReg(t, X.values, status=e, ties="efron").fit()
        hr, ci = np.exp(fit.params), np.exp(fit.conf_int())
        for v in exposures:
            i = list(X.columns).index(v)
            sv, p = fmt_ratio(hr[i], ci[i, 0], ci[i, 1], fit.pvalues[i])
            out.append([label, len(d), int(e.sum()), v, sv, p])
    return pd.DataFrame(out, columns=["Period", "n at risk", "Deaths", "Exposure", "HR (95% CI)", "p"])


def ml_features(df):
    excl = set(RBC_INDICES + QC_INDICES)
    labs = [v for v in LAB_NAMES.values() if v not in excl and v in df.columns]
    base = ["age", "female", "emergency"] + labs
    full = base + ["MCV"]
    return base, full


def make_xgb():
    # No class re-weighting (scale_pos_weight=1): re-weighting distorted the predicted
    # probabilities (calibration-in-the-large ~ -1.5) without improving AUROC.
    return XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                         reg_lambda=1.0, scale_pos_weight=1.0,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))


def make_lr_tuned():
    """L2 logistic regression with the penalty chosen by inner 5-fold CV on log-loss
    (addresses the CV calibration slope < 1 of the fixed-C model)."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(),
                         LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=5,
                                              scoring="neg_log_loss", max_iter=3000))


def oof_predict(model_fn, X, y, folds):
    pred = np.zeros(len(y))
    for tr, te in folds:
        m = model_fn()
        m.fit(X.iloc[tr], y.iloc[tr])
        pred[te] = m.predict_proba(X.iloc[te])[:, 1]
    return pred


def boot_delta_auc(y, p1, p2, n=1000):
    rng = np.random.default_rng(SEED)
    y = np.asarray(y)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        d.append(roc_auc_score(y[i], p2[i]) - roc_auc_score(y[i], p1[i]))
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), 2 * min((d <= 0).mean(), (d >= 0).mean())


def ml_classification(df, outdir):
    base, full = ml_features(df)
    y = df.death_inhosp
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y))
    preds, rows = {}, []
    for mname, fn in [("Logistic regression", make_lr_tuned), ("XGBoost", make_xgb)]:
        for fname, feats in [("Base", base), ("Base + MCV", full)]:
            p = oof_predict(fn, df[feats], y, folds)
            preds[(mname, fname)] = p
            # per-fold AUROC for mean +/- SD
            fa = [roc_auc_score(y.iloc[te], p[te]) for _, te in folds]
            rows.append([mname, fname, len(feats), roc_auc_score(y, p), np.std(fa),
                         average_precision_score(y, p), brier_score_loss(y, p)])
    perf = pd.DataFrame(rows, columns=["Model", "Features", "n_features", "AUROC",
                                       "AUROC_SD_folds", "AUPRC", "Brier"])
    deltas = []
    for mname in ["Logistic regression", "XGBoost"]:
        d = boot_delta_auc(y, preds[(mname, "Base")], preds[(mname, "Base + MCV")])
        deltas.append([mname, *d])
    deltas = pd.DataFrame(deltas, columns=["Model", "delta_AUROC", "CI_low", "CI_high", "p_boot"])

    # Calibration (out-of-fold)
    fig, ax = plt.subplots(figsize=(5, 5))
    for (mname, fname), p in preds.items():
        if fname != "Base + MCV":
            continue
        fp, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mp, fp, "o-", label=mname)
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed in-hospital mortality")
    ax.set_title("Calibration (Base + MCV, out-of-fold)\nLR = L2-penalised, tuned by inner CV")
    ax.legend(frameon=False)
    ax.grid(alpha=.3)
    fig.tight_layout()
    save_fig(fig, outdir, "fig2_calibration")
    return perf, deltas


def survival_ml(df):
    base, full = ml_features(df)
    y = Surv.from_arrays(df.event_1y.astype(bool), df.time_1y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, df.event_1y))
    times = np.array([30, 90, 180, 330])
    rows = []
    for fname, feats in [("Base", base), ("Base + MCV", full)]:
        for mname in ["Cox (ridge)", "Random survival forest"]:
            cs, aucs = [], []
            for tr, te in folds:
                imp = SimpleImputer(strategy="median", add_indicator=True)
                Xtr = imp.fit_transform(df[feats].iloc[tr])
                Xte = imp.transform(df[feats].iloc[te])
                if mname.startswith("Cox"):
                    sc = StandardScaler().fit(Xtr)
                    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
                    m = CoxPHSurvivalAnalysis(alpha=1.0)
                else:
                    m = RandomSurvivalForest(n_estimators=300, min_samples_leaf=15,
                                             max_features="sqrt", n_jobs=-1,
                                             random_state=SEED)
                m.fit(Xtr, y[tr])
                risk = m.predict(Xte)
                cs.append(concordance_index_censored(y[te]["event"], y[te]["time"], risk)[0])
                aucs.append(cumulative_dynamic_auc(y[tr], y[te], risk, times)[0])
            aucs = np.mean(aucs, axis=0)
            rows.append([mname, fname, np.mean(cs), np.std(cs), *aucs])
    return pd.DataFrame(rows, columns=["Model", "Features", "C_index", "C_index_SD"]
                        + [f"AUC_{t}d" for t in times])


def shap_analysis(df, outdir):
    _, full = ml_features(df)
    X, y = df[full], df.death_inhosp
    model = make_xgb().fit(X, y)
    sv = shap.TreeExplainer(model).shap_values(X)

    plt.figure()
    shap.summary_plot(sv, X, max_display=20, show=False)
    plt.tight_layout()
    save_fig(plt.gcf(), outdir, "fig3_shap_summary")

    # MCV dependence: how the model uses MCV
    fig, ax = plt.subplots(figsize=(6, 4.5))
    j = full.index("MCV")
    ax.scatter(X.MCV, sv[:, j], s=6, alpha=.4,
               c=[COLORS[c] for c in df.MCV_class.astype(str)])
    for x in (80, 100):
        ax.axvline(x, color="grey", ls="--", lw=1)
    ax.axhline(0, color="k", lw=.7)
    ax.set_xlabel("MCV (fL)")
    ax.set_ylabel("SHAP value (log-odds of in-hospital death)")
    ax.set_title("Contribution of MCV to predicted mortality")
    ax.grid(alpha=.3)
    fig.tight_layout()
    save_fig(fig, outdir, "fig4_shap_mcv_dependence")

    # Drivers stratified by MCV class (mean |SHAP| within each class)
    imp = pd.DataFrame(np.abs(sv), columns=full)
    imp["MCV_class"] = df.MCV_class.astype(str).values
    strat = imp.groupby("MCV_class").mean().T[MCV_ORDER]
    overall = pd.Series(np.abs(sv).mean(0), index=full).sort_values(ascending=False)
    top = list(overall.index[:15])
    ranks = strat.rank(ascending=False).astype(int)

    fig, ax = plt.subplots(figsize=(6, 7))
    data = strat.loc[top]
    im = ax.imshow(data.values, cmap="Oranges", aspect="auto")
    ax.set_xticks(range(3), MCV_ORDER)
    ax.set_yticks(range(len(top)), top)
    for i in range(len(top)):
        for k in range(3):
            ax.text(k, i, f"#{ranks.loc[top[i]].iloc[k]}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="mean |SHAP|")
    ax.set_title("Mortality drivers by MCV class\n(cell text = rank within class)")
    fig.tight_layout()
    save_fig(fig, outdir, "fig5_shap_by_mcv_class")

    out = strat.copy()
    out.columns = [f"meanAbsSHAP_{c}" for c in MCV_ORDER]
    for c in MCV_ORDER:
        out[f"rank_{c}"] = ranks[c]
    out["meanAbsSHAP_overall"] = overall
    return out.sort_values("meanAbsSHAP_overall", ascending=False)


def covariate_block(df):
    """Adjustment set used for all adjusted models (exposure added separately)."""
    X = pd.DataFrame(index=df.index)
    X["Bicytopenia"] = (df.pattern == "Bicytopenia").astype(float)
    X["Pancytopenia"] = (df.pattern == "Pancytopenia").astype(float)
    tmp = df.copy()
    for c in ["Creatinine", "Bilirubin", "INR"]:
        tmp[f"log_{c}"] = np.log(tmp[c].clip(lower=0.01))
    for c in ADJ_CONT:
        X[f"{c}_missing"] = tmp[c].isna().astype(float)
        X[c] = tmp[c].fillna(tmp[c].median())
    X = X.loc[:, X.std() > 0]
    X["Female"] = df.female.astype(float)
    X["Emergency"] = df.emergency.astype(float)
    return X


def fit_both(df, X, label_rows):
    """Adjusted logistic (in-hospital) and Cox (1-year) for the named rows of X."""
    lg = sm.Logit(df.death_inhosp, sm.add_constant(X)).fit(disp=0)
    cx = PHReg(df.time_1y.values, X.values, status=df.event_1y.values, ties="efron").fit()
    lci, cci = np.exp(lg.conf_int()), np.exp(cx.conf_int())
    out = []
    for v in label_rows:
        i = list(X.columns).index(v)
        o, po = fmt_ratio(np.exp(lg.params[v]), lci.loc[v, 0], lci.loc[v, 1], lg.pvalues[v])
        h, ph = fmt_ratio(np.exp(cx.params[i]), cci[i, 0], cci[i, 1], cx.pvalues[i])
        out.append([v, o, po, h, ph])
    return out


def bessman_analysis(df, outdir):
    d = df[df.bessman.notna()].copy()
    g = d.groupby("bessman", observed=False)
    counts = pd.DataFrame({
        "n": g.size(),
        "pct": (100 * g.size() / len(d)).round(1),
        "inhosp_mortality_pct": (100 * g.death_inhosp.mean()).round(1),
        "1y_mortality_pct": (100 * g.event_1y.mean()).round(1),
        "median_MCV": g.MCV.median(), "median_RDW": g.RDW.median(),
    }).reindex(BESSMAN_ORDER)

    dummies = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    E = pd.DataFrame({b: (d.bessman == b).astype(float) for b in dummies}, index=d.index)
    rows = [["Unadjusted"] + r for r in fit_both(d, E, dummies)]
    X = pd.concat([E, covariate_block(d)], axis=1)
    rows += [["Adjusted"] + r for r in fit_both(d, X, dummies)]
    res = pd.DataFrame(rows, columns=["Model", f"Group (ref: {BESSMAN_REF})",
                                      "OR in-hospital (95% CI)", "p_OR",
                                      "HR 1-year (95% CI)", "p_HR"])

    # Kaplan-Meier by Bessman group
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for b in BESSMAN_ORDER:
        m = d.bessman == b
        if m.sum() < 20:
            continue
        t, sv = kaplan_meier_estimator(d.event_1y[m].astype(bool), d.time_1y[m])
        ax.step(t, sv, where="post", color=COLORS[b.split("-")[0]],
                ls="-" if b.endswith("-homogeneous") else "--",
                label=f"{b} (n={m.sum()})")
    y = Surv.from_arrays(d.event_1y.astype(bool), d.time_1y)
    chi, p = compare_survival(y, d.bessman.astype(str).values)
    ax.set_title(f"1-year survival by Bessman group (log-rank p={p:.1e})")
    ax.set_xlabel("Days from admission")
    ax.set_ylabel("Survival probability")
    ax.set_xlim(0, 365)
    ax.grid(alpha=.3)
    ax.legend(frameon=False, title=f"solid: RDW ≤{RDW_CUT}%  dashed: RDW >{RDW_CUT}%")
    fig.tight_layout()
    save_fig(fig, outdir, "fig6_km_bessman")
    return counts, res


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


def spline_analysis(df, outdir):
    specs = [("MCV", "cox", 90.0, (80, 100)),
             ("MCV", "logit", 90.0, (80, 100)),
             ("RDW", "cox", 13.5, (RDW_CUT,))]
    cov = covariate_block(df)
    tests, curves = [], []
    for var, model, ref, cuts in specs:
        d = df[df[var].notna()]
        x = d[var].values
        knots = np.percentile(x, [5, 35, 65, 95])
        B = rcs_basis(x, knots)
        k = B.shape[1]
        X = np.column_stack([B, cov.loc[d.index].values])
        if model == "cox":
            fit = PHReg(d.time_1y.values, X, status=d.event_1y.values, ties="efron").fit()
            beta, V = fit.params[:k], fit.cov_params()[:k, :k]
        else:
            fit = sm.Logit(d.death_inhosp.values, sm.add_constant(X)).fit(disp=0)
            beta, V = fit.params[1:k + 1], fit.cov_params()[1:k + 1, 1:k + 1]
        beta, V = np.asarray(beta), np.asarray(V)
        # Wald tests: overall association (all terms) and non-linearity (spline terms)
        w_all = beta @ np.linalg.solve(V, beta)
        b_nl, V_nl = beta[1:], V[1:, 1:]
        w_nl = b_nl @ np.linalg.solve(V_nl, b_nl)
        tests.append([var, "Cox, 1-year HR" if model == "cox" else "Logistic, in-hospital OR",
                      ", ".join(f"{q:.1f}" for q in knots), ref,
                      w_all, stats.chi2.sf(w_all, k), w_nl, stats.chi2.sf(w_nl, k - 1)])
        grid = np.linspace(*np.percentile(x, [1, 99]), 200)
        D = rcs_basis(grid, knots) - rcs_basis([ref], knots)
        lp = D @ beta
        se = np.sqrt(np.einsum("ij,jk,ik->i", D, V, D))
        curves.append((var, model, ref, cuts, x, grid, lp, se, stats.chi2.sf(w_nl, k - 1)))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (var, model, ref, cuts, x, grid, lp, se, pnl) in zip(axes, curves):
        ax.fill_between(grid, np.exp(lp - 1.96 * se), np.exp(lp + 1.96 * se),
                        color="#e76f51", alpha=.2, lw=0)
        ax.plot(grid, np.exp(lp), color="#e76f51")
        ax.axhline(1, color="k", lw=.7)
        for c in cuts:
            ax.axvline(c, color="grey", ls="--", lw=.8)
        ax.set_yscale("log")
        lo_, hi_ = np.exp(lp - 1.96 * se).min(), np.exp(lp + 1.96 * se).max()
        ticks = [t for t in [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8] if lo_ * 0.9 <= t <= hi_ * 1.1]
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"{var} ({'fL' if var == 'MCV' else '%'})")
        ax.set_ylabel(("Adjusted HR, 1-year death" if model == "cox"
                       else "Adjusted OR, in-hospital death") + f" (ref {ref:g})")
        ax.set_title(f"{var}: p non-linearity = {pnl:.3g}")
        ax.grid(alpha=.3, which="both")
        h = ax.twinx()
        h.hist(x[(x >= grid[0]) & (x <= grid[-1])], bins=40, color="grey", alpha=.25)
        h.set_ylim(0, h.get_ylim()[1] * 4)
        h.set_yticks([])
        ax.set_zorder(h.get_zorder() + 1)
        ax.patch.set_visible(False)
    fig.tight_layout()
    save_fig(fig, outdir, "fig7_restricted_cubic_splines")
    return pd.DataFrame(tests, columns=["Variable", "Model", "Knots (5/35/65/95th pct)",
                                        "Reference", "Wald_chi2_overall", "p_overall",
                                        "Wald_chi2_nonlinear", "p_nonlinear"])


RISK_CATS = [0, 0.05, 0.20, 1.0]   # categorical NRI thresholds (low / intermediate / high)


def nri_idi(y, p_old, p_new):
    y = np.asarray(y).astype(bool)
    up, down = p_new > p_old, p_new < p_old
    nri_e = up[y].mean() - down[y].mean()
    nri_ne = down[~y].mean() - up[~y].mean()
    c_old = np.digitize(p_old, RISK_CATS[1:-1])
    c_new = np.digitize(p_new, RISK_CATS[1:-1])
    cat = ((c_new > c_old)[y].mean() - (c_new < c_old)[y].mean()
           + (c_new < c_old)[~y].mean() - (c_new > c_old)[~y].mean())
    idi = (p_new[y].mean() - p_new[~y].mean()) - (p_old[y].mean() - p_old[~y].mean())
    return np.array([nri_e + nri_ne, nri_e, nri_ne, cat, idi])


def net_benefit(y, p, thresholds):
    y = np.asarray(y)
    n = len(y)
    out = []
    for pt in thresholds:
        pos = p >= pt
        tp = (pos & (y == 1)).sum() / n
        fp = (pos & (y == 0)).sum() / n
        out.append(tp - fp * pt / (1 - pt))
    return np.array(out)


def incremental_value(df, outdir, n_boot=500):
    base, _ = ml_features(df)
    d = df[df.bessman.notna()].copy()
    for b in BESSMAN_ORDER:
        if b != BESSMAN_REF:
            d[f"B_{b}"] = (d.bessman == b).astype(int)
    bes_cols = [f"B_{b}" for b in BESSMAN_ORDER if b != BESSMAN_REF]
    sets = {"Base": base, "Base + MCV": base + ["MCV"],
            "Base + MCV + RDW": base + ["MCV", "RDW"],
            "Base + Bessman groups": base + bes_cols}
    y = d.death_inhosp.reset_index(drop=True)
    d = d.reset_index(drop=True)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, y))
    preds, perf = {}, []
    for mname, fn in [("Logistic regression", make_lr_tuned), ("XGBoost", make_xgb)]:
        for sname, feats in sets.items():
            p = oof_predict(fn, d[feats], y, folds)
            preds[(mname, sname)] = p
            perf.append([mname, sname, roc_auc_score(y, p), average_precision_score(y, p)])
    perf = pd.DataFrame(perf, columns=["Model", "Features", "AUROC", "AUPRC"])

    # delta AUROC vs Base (bootstrap)
    deltas = []
    for mname in ["Logistic regression", "XGBoost"]:
        for sname in list(sets)[1:]:
            dm, lo, hi, pb = boot_delta_auc(y, preds[(mname, "Base")], preds[(mname, sname)], n_boot)
            deltas.append([mname, f"{sname} vs Base", dm, lo, hi, pb])
    deltas = pd.DataFrame(deltas, columns=["Model", "Comparison", "delta_AUROC",
                                           "CI_low", "CI_high", "p_boot"])

    # NRI / IDI on the tuned-L2 (calibrated) logistic regression predictions
    rng = np.random.default_rng(SEED)
    yv = y.values
    comps = [("Base", "Base + MCV"), ("Base", "Base + MCV + RDW"),
             ("Base", "Base + Bessman groups"), ("Base + MCV", "Base + MCV + RDW")]
    names = ["NRI_continuous", "NRI_events", "NRI_nonevents", "NRI_categorical", "IDI"]
    rows = []
    for old, new in comps:
        po, pn = preds[("Logistic regression", old)], preds[("Logistic regression", new)]
        est = nri_idi(yv, po, pn)
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(yv), len(yv))
            bs.append(nri_idi(yv[i], po[i], pn[i]))
        bs = np.array(bs)
        for j, nm in enumerate(names):
            lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
            p = 2 * min((bs[:, j] <= 0).mean(), (bs[:, j] >= 0).mean())
            rows.append([f"{new} vs {old}", nm, est[j], lo, hi, p])
    reclass = pd.DataFrame(rows, columns=["Comparison", "Metric", "Estimate",
                                          "CI_low", "CI_high", "p_boot"])

    # Decision curve analysis
    th = np.arange(0.01, 0.51, 0.01)
    prev = yv.mean()
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.plot(th, prev - (1 - prev) * th / (1 - th), color="grey", lw=1, label="Treat all")
    ax.axhline(0, color="k", lw=1, label="Treat none")
    styles = {"Base": ("#577590", "-"), "Base + MCV": ("#e76f51", "--"),
              "Base + MCV + RDW": ("#2a9d8f", "-."), "Base + Bessman groups": ("#8e7dbe", ":")}
    dca = {"threshold": th}
    for sname, (col, ls) in styles.items():
        nb = net_benefit(yv, preds[("Logistic regression", sname)], th)
        dca[sname] = nb
        ax.plot(th, nb, color=col, ls=ls, label=sname)
    ax.set_ylim(-0.02, prev * 1.1)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve: in-hospital mortality\n(tuned-L2 logistic, out-of-fold)")
    ax.grid(alpha=.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_fig(fig, outdir, "fig8_decision_curve")
    return perf, deltas, reclass, pd.DataFrame(dca)


EXPOSURES = ["Microcytic", "Macrocytic"]


def _exposure_rows(scenario, d):
    X = regression_design(d, adjusted=True)
    return [[scenario, len(d), int(d.death_inhosp.sum()), int(d.event_1y.sum())] + r
            for r in fit_both(d, X, EXPOSURES)]


def multiple_imputation(df, m=20):
    """MICE (IterativeImputer with posterior sampling), pooled with Rubin's rules."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    target = ["Hemoglobin", "Creatinine", "Bilirubin", "Albumin", "INR"]
    aux = ["age", "female", "emergency", "Platelets", "WBC", "BUN", "AST", "ALT", "ALP",
           "Glucose", "Bicarbonate", "Anion_gap", "MCV", "RDW", "death_inhosp", "event_1y"]
    logv = ["Creatinine", "Bilirubin", "INR", "AST", "ALT", "ALP", "BUN"]
    M = df[target + aux].copy()
    for c in logv:
        M[c] = np.log(M[c].clip(lower=0.01))
    M["log_time"] = np.log(df.time_1y)
    est = {"logit": [], "cox": []}
    for i in range(m):
        imp = IterativeImputer(sample_posterior=True, max_iter=15, random_state=SEED + i)
        A = pd.DataFrame(imp.fit_transform(M), columns=M.columns, index=df.index)
        d = df.copy()
        for c in target:
            d[c] = np.exp(A[c]) if c in logv else A[c]
        X = regression_design(d, adjusted=True)
        lg = sm.Logit(d.death_inhosp, sm.add_constant(X)).fit(disp=0)
        cx = PHReg(d.time_1y.values, X.values, status=d.event_1y.values, ties="efron").fit()
        idx = [list(X.columns).index(v) for v in EXPOSURES]
        est["logit"].append((lg.params[EXPOSURES].values,
                             np.diag(lg.cov_params().loc[EXPOSURES, EXPOSURES])))
        est["cox"].append((cx.params[idx], np.diag(cx.cov_params())[idx]))
    pooled = {}
    for k, lst in est.items():
        q = np.array([a for a, _ in lst])
        u = np.array([b for _, b in lst])
        qbar, W, B = q.mean(0), u.mean(0), q.var(0, ddof=1)
        T = W + (1 + 1 / m) * B
        r = (1 + 1 / m) * B / W
        dfree = (m - 1) * (1 + 1 / r) ** 2       # Rubin (1987) degrees of freedom
        tcrit = stats.t.ppf(0.975, dfree)
        p = 2 * stats.t.sf(np.abs(qbar / np.sqrt(T)), dfree)
        pooled[k] = [fmt_ratio(np.exp(qbar[j]), np.exp(qbar[j] - tcrit[j] * np.sqrt(T[j])),
                               np.exp(qbar[j] + tcrit[j] * np.sqrt(T[j])), p[j])
                     for j in range(len(EXPOSURES))]
    return [[f"Multiple imputation (m={m})", len(df), int(df.death_inhosp.sum()),
             int(df.event_1y.sum()), v, *pooled["logit"][j], *pooled["cox"][j]]
            for j, v in enumerate(EXPOSURES)]


def sensitivity_analyses(df, m=20):
    rows = []
    rows += _exposure_rows("Primary analysis", df)
    rows += _exposure_rows("Exclude bilirubin >2 mg/dL", df[~(df.Bilirubin > 2)])
    rows += _exposure_rows("Exclude albumin <3.0 g/dL", df[~(df.Albumin < 3.0)])
    rows += _exposure_rows("Exclude either (liver-cause proxy)",
                           df[~((df.Bilirubin > 2) | (df.Albumin < 3.0))])
    rows += _exposure_rows("Exclude AST or ALT >3x ULN (>120 U/L)",
                           df[~((df.AST > 120) | (df.ALT > 120))])
    cc = df.dropna(subset=["Hemoglobin", "Creatinine", "Bilirubin", "Albumin", "INR"])
    rows += _exposure_rows("Complete cases", cc)
    rows += multiple_imputation(df, m)
    return pd.DataFrame(rows, columns=["Scenario", "n", "In-hospital deaths", "1-year deaths",
                                       "Exposure (ref: Normocytic)", "OR in-hospital (95% CI)",
                                       "p_OR", "HR 1-year (95% CI)", "p_HR"])


METRICS = ["AUROC", "AUPRC", "Brier", "Calibration_slope", "Calibration_in_the_large"]


def perf_metrics(y, p):
    y = np.asarray(y)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(pc / (1 - pc))
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(),
                  offset=lp).fit().params[0]
    return np.array([roc_auc_score(y, p), average_precision_score(y, p),
                     brier_score_loss(y, p), slope, citl])


def _632plus(err_app, err_oob, gamma):
    """Efron & Tibshirani (1997) .632+ estimator for an error-type metric."""
    err_oob_c = min(err_oob, gamma)
    R = (err_oob_c - err_app) / (gamma - err_app) if (err_oob_c > err_app and gamma > err_app) else 0.0
    w = 0.632 / (1 - 0.368 * R)
    return (1 - w) * err_app + w * err_oob_c


def optimism_correction(df, n_boot=200):
    """Internal validation of the in-hospital mortality models, four ways.

    Cross_validated    : 5-fold CV (out-of-fold predictions)
    Apparent           : model fitted and evaluated on all patients (optimistic)
    Optimism_corrected : Harrell's bootstrap - apparent minus mean optimism, where
                         optimism = perf(bootstrap model on bootstrap sample)
                                    - perf(bootstrap model on original data)
    Bootstrap_OOB      : out-of-bag bootstrap - each bootstrap model scored only on the
                         patients it did not see (slightly pessimistic)
    Bootstrap_632plus  : Efron's .632+ - weights apparent and out-of-bag performance.
    Harrell's method is reliable for regression models but under-corrects for
    flexible learners (e.g. XGBoost) that memorise duplicated bootstrap rows, so it
    is set to NaN for XGBoost; report the CV, OOB and .632+ estimates for it.
    The optimism-corrected calibration slope of the fixed-C logistic model is the
    bootstrap shrinkage factor; the tuned-L2 model shows the effect of penalisation.
    """
    base, _ = ml_features(df)
    sets = {"Base": base, "Base + MCV": base + ["MCV"], "Base + MCV + RDW": base + ["MCV", "RDW"]}
    d = df.reset_index(drop=True)
    y = d.death_inhosp
    yv = y.values
    prev = yv.mean()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, y))
    rng = np.random.default_rng(SEED)
    boot_idx = [rng.integers(0, len(d), len(d)) for _ in range(n_boot)]
    rows = []
    models = [("Logistic regression", make_lr),
              ("Logistic regression (tuned L2)", make_lr_tuned),
              ("XGBoost", make_xgb)]
    for mname, fn in models:
        for sname, feats in sets.items():
            X = d[feats]
            cv = perf_metrics(y, oof_predict(fn, X, y, folds))
            p_app = fn().fit(X, y).predict_proba(X)[:, 1]
            app = perf_metrics(y, p_app)
            opt, oob = [], []
            for i in boot_idx:
                m = fn().fit(X.iloc[i], y.iloc[i])
                opt.append(perf_metrics(y.iloc[i], m.predict_proba(X.iloc[i])[:, 1])
                           - perf_metrics(y, m.predict_proba(X)[:, 1]))
                o = np.setdiff1d(np.arange(len(d)), i)
                po = m.predict_proba(X.iloc[o])[:, 1]
                oob.append([roc_auc_score(yv[o], po), average_precision_score(yv[o], po),
                            brier_score_loss(yv[o], po)])
            opt, oob = np.array(opt), np.array(oob).mean(0)
            # .632+ on error scales: 1-AUROC (no-information 0.5), 1-AUPRC (1-prevalence),
            # Brier (no-information = mean over all (y_i, p_j) pairs)
            g_brier = np.mean(yv ** 2) - 2 * yv.mean() * p_app.mean() + np.mean(p_app ** 2)
            b632 = [1 - _632plus(1 - app[0], 1 - oob[0], 0.5),
                    1 - _632plus(1 - app[1], 1 - oob[1], 1 - prev),
                    _632plus(app[2], oob[2], g_brier), np.nan, np.nan]
            oobv = [oob[0], oob[1], oob[2], np.nan, np.nan]
            for j, met in enumerate(METRICS):
                corr = app[j] - opt[:, j]
                harrell = [opt[:, j].mean(), corr.mean(), *np.percentile(corr, [2.5, 97.5])]
                if mname == "XGBoost":
                    # Harrell's correction is invalid for trees that memorise duplicated
                    # bootstrap rows -> not reported; use CV / OOB / .632+ instead.
                    harrell = [np.nan] * 4
                rows.append([mname, sname, met, cv[j], app[j], *harrell, oobv[j], b632[j]])
    long = pd.DataFrame(rows, columns=["Model", "Features", "Metric", "Cross_validated",
                                       "Apparent", "Optimism", "Optimism_corrected",
                                       "Corrected_2.5pct", "Corrected_97.5pct",
                                       "Bootstrap_OOB", "Bootstrap_632plus"])
    cols = ["Cross_validated", "Apparent", "Optimism_corrected", "Bootstrap_OOB",
            "Bootstrap_632plus"]
    wide = long.pivot_table(index=["Model", "Features"], columns="Metric", values=cols,
                            sort=False, dropna=False)
    wide = wide.swaplevel(0, 1, axis=1)
    wide = wide.reindex(columns=[(m, v) for m in METRICS for v in cols])
    wide = wide.dropna(axis=1, how="all")
    return long, wide


# ---------------------------------------------------------------------------
# Additional analyses requested in review
# ---------------------------------------------------------------------------
def assign_bessman(df, cut):
    b = df.MCV_class.astype(str) + "-" + np.where(df.RDW > cut, "heterogeneous", "homogeneous")
    return pd.Categorical(b.where(df.RDW.notna()), BESSMAN_ORDER)


def bessman_cytopenia(df):
    """Cytopenia pattern within each Bessman group (n, row %) and tests."""
    d = df[df.bessman.notna()].copy()
    d["detail"] = np.select(
        [(d.low_plt == 1) & (d.low_wbc == 1), d.low_plt == 1, d.low_wbc == 1],
        ["Pancytopenia", "Anaemia + thrombocytopenia", "Anaemia + leukopenia"],
        "Isolated anaemia")
    order = ["Isolated anaemia", "Anaemia + thrombocytopenia", "Anaemia + leukopenia", "Pancytopenia"]
    ct = pd.crosstab(d.bessman, d.detail).reindex(index=BESSMAN_ORDER, columns=order, fill_value=0)
    pct = (100 * ct.div(ct.sum(1), axis=0)).round(1)
    tab = ct.astype(str) + " (" + pct.astype(str) + ")"
    tab["N"] = ct.sum(1)
    tab["Multilineage, n (%)"] = [f"{int(r)} ({100 * r / n:.1f})" for r, n in
                                  zip(ct[order[1:]].sum(1), ct.sum(1))]
    tests = []
    chi, p, dof, _ = stats.chi2_contingency(ct.values)
    tests.append(["All Bessman groups x 4 patterns", "Chi-square", chi, dof, p])
    ml = d.multilineage == 1
    for g in [b for b in BESSMAN_ORDER if b != BESSMAN_REF]:
        a = d.bessman == g
        r = d.bessman == BESSMAN_REF
        t2 = [[(a & ml).sum(), (a & ~ml).sum()], [(r & ml).sum(), (r & ~ml).sum()]]
        orr, pf = stats.fisher_exact(t2)
        tests.append([f"Multilineage: {g} vs {BESSMAN_REF}", "Fisher OR", orr, np.nan, pf])
    tests = pd.DataFrame(tests, columns=["Comparison", "Test", "Statistic", "df", "p"])
    return tab, tests


def _bessman_adjusted(d, scenario):
    dummies = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    E = pd.DataFrame({b: (d.bessman == b).astype(float) for b in dummies}, index=d.index)
    X = pd.concat([E, covariate_block(d)], axis=1)
    X = X.loc[:, X.std() > 0]
    keep = [b for b in dummies if b in X.columns]
    res = fit_both(d, X, keep)
    n_by = d.bessman.value_counts()
    return [[scenario, len(d), int(n_by.get(r[0], 0)), int(d.death_inhosp[d.bessman == r[0]].sum()),
             int(d.event_1y[d.bessman == r[0]].sum())] + r for r in res]


BES_COLS = ["Scenario", "n total", "n in group", "In-hospital deaths (group)",
            "1-year deaths (group)", f"Group (ref: {BESSMAN_REF})",
            "OR in-hospital (95% CI)", "p_OR", "HR 1-year (95% CI)", "p_HR"]


def bessman_sensitivity(df):
    """Liver-cause and complete-case sensitivity analyses for the Bessman groups."""
    d = df[df.bessman.notna()]
    sc = [("Primary analysis", d),
          ("Exclude bilirubin >2 mg/dL", d[~(d.Bilirubin > 2)]),
          ("Exclude albumin <3.0 g/dL", d[~(d.Albumin < 3.0)]),
          ("Exclude either (liver-cause proxy)", d[~((d.Bilirubin > 2) | (d.Albumin < 3.0))]),
          ("Exclude AST or ALT >120 U/L", d[~((d.AST > 120) | (d.ALT > 120))]),
          ("Complete cases", d.dropna(subset=["Hemoglobin", "Creatinine", "Bilirubin", "Albumin", "INR"]))]
    rows = []
    for name, sub in sc:
        rows += _bessman_adjusted(sub, name)
    return pd.DataFrame(rows, columns=BES_COLS)


def rdw_cutoff_sensitivity(df, cuts=RDW_CUTS_SENS):
    """Re-run the adjusted Bessman models with alternative RDW cut-offs."""
    rows = []
    for cut in cuts:
        d = df.copy()
        d["bessman"] = assign_bessman(d, cut)
        d = d[d.bessman.notna()]
        rows += _bessman_adjusted(d, f"RDW cut-off {cut}%" + (" (primary)" if cut == RDW_CUT else ""))
    out = pd.DataFrame(rows, columns=BES_COLS)
    # how many macrocytic-homogeneous patients sit close to the primary cut-off
    m = df[df.bessman == "Macrocytic-homogeneous"]
    near = pd.DataFrame({
        "Macrocytic-homogeneous, n": [len(m)],
        f"RDW within 0.5 of {RDW_CUT}% (>{RDW_CUT - 0.5}), n (%)":
            [f"{(m.RDW > RDW_CUT - 0.5).sum()} ({100 * (m.RDW > RDW_CUT - 0.5).mean():.1f})"],
        f"RDW within 1.0 of {RDW_CUT}% (>{RDW_CUT - 1.0}), n (%)":
            [f"{(m.RDW > RDW_CUT - 1.0).sum()} ({100 * (m.RDW > RDW_CUT - 1.0).mean():.1f})"],
        "RDW min-max": [f"{m.RDW.min():.1f}-{m.RDW.max():.1f}"]})
    return out, near


def forest_bessman(sens, rdw, outdir):
    """Forest plot of adjusted 1-year HRs for the macrocytic groups across scenarios."""
    both = pd.concat([sens, rdw])
    gcol = f"Group (ref: {BESSMAN_REF})"
    groups = ["Macrocytic-homogeneous", "Macrocytic-heterogeneous", "Normocytic-heterogeneous"]
    cols = {"Macrocytic-homogeneous": "#e76f51", "Macrocytic-heterogeneous": "#9c2c13",
            "Normocytic-heterogeneous": "#577590"}
    scen = list(dict.fromkeys(both.Scenario))
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(scen) * len(groups) / 2 + 1.5))
    yt, yl, y0 = [], [], 0
    for s_ in scen:
        for k, g in enumerate(groups):
            r = both[(both.Scenario == s_) & (both[gcol] == g)]
            if r.empty:
                continue
            est, lo, hi = map(float, re.findall(r"[\d.]+", r["HR 1-year (95% CI)"].iloc[0])[:3])
            yy = y0 - k * 0.25
            ax.errorbar(est, yy, xerr=[[est - lo], [hi - est]], fmt="o", ms=4,
                        color=cols[g], capsize=2, label=g if s_ == scen[0] else None)
        yt.append(y0 - 0.25)
        yl.append(s_)
        y0 -= 1
    ax.axvline(1, color="k", lw=.7)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 3, 4])
    ax.set_xticklabels(["0.5", "1", "2", "3", "4"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(y0 + 0.4, 0.4)
    ax.set_yticks(yt, yl)
    ax.set_xlabel(f"Adjusted HR, 1-year mortality (ref: {BESSMAN_REF})")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    save_fig(fig, outdir, "fig9_forest_bessman_sensitivity")


def cytopenia_definition_check(df):
    """Why does bicytopenia look protective? Split it by lineage and separate
    leukocytosis (WBC > 11) from 'isolated anaemia'."""
    d = df.copy()
    X0 = regression_design(d, adjusted=True)
    base_cols = [c for c in X0.columns if c not in ("Bicytopenia", "Pancytopenia")]
    X = X0[base_cols].copy()
    X["Anaemia + thrombocytopenia"] = ((d.low_plt == 1) & (d.low_wbc == 0)).astype(float)
    X["Anaemia + leukopenia"] = ((d.low_plt == 0) & (d.low_wbc == 1)).astype(float)
    X["Pancytopenia"] = ((d.low_plt == 1) & (d.low_wbc == 1)).astype(float)
    r1 = fit_both(d, X, ["Macrocytic", "Anaemia + thrombocytopenia",
                         "Anaemia + leukopenia", "Pancytopenia"])
    X2 = X.copy()
    X2["Leukocytosis (WBC >11)"] = (d.WBC > 11).astype(float)
    r2 = fit_both(d, X2, ["Macrocytic", "Anaemia + thrombocytopenia", "Anaemia + leukopenia",
                          "Pancytopenia", "Leukocytosis (WBC >11)"])
    out = pd.DataFrame([["Lineage split"] + r for r in r1] +
                       [["Lineage split + leukocytosis"] + r for r in r2],
                       columns=["Model", "Variable", "OR in-hospital (95% CI)", "p_OR",
                                "HR 1-year (95% CI)", "p_HR"])
    ref = d[(d.low_plt == 0) & (d.low_wbc == 0)]
    desc = pd.DataFrame({
        "Group": ["Isolated anaemia (all)", "  of which WBC >11", "  of which WBC 4-11",
                  "Bicytopenia", "Pancytopenia"],
        "n": [len(ref), (ref.WBC > 11).sum(), ((ref.WBC >= 4) & (ref.WBC <= 11)).sum(),
              (d.pattern == "Bicytopenia").sum(), (d.pattern == "Pancytopenia").sum()],
        "In-hospital mortality %": [100 * ref.death_inhosp.mean(),
                                    100 * ref.death_inhosp[ref.WBC > 11].mean(),
                                    100 * ref.death_inhosp[(ref.WBC >= 4) & (ref.WBC <= 11)].mean(),
                                    100 * d.death_inhosp[d.pattern == "Bicytopenia"].mean(),
                                    100 * d.death_inhosp[d.pattern == "Pancytopenia"].mean()]})
    desc["In-hospital mortality %"] = desc["In-hospital mortality %"].round(1)
    return desc, out


# ---------------------------------------------------------------------------
# ICD-based comorbidity (MIMIC-IV hosp/diagnoses_icd + d_icd_diagnoses). No prescriptions.
# ---------------------------------------------------------------------------
# "index"   : codes from the index (first anaemic) admission only - needs hadm_id in the
#             Symile CSV. Recommended.
# "subject" : codes from ANY admission of the patient (also later ones -> look-ahead bias;
#             use only if hadm_id is unavailable, and say so).
COMORB_SCOPE = "index"

# MIMIC stores ICD codes without dots. Regex patterns are matched from the start of the code.
ICD_FLAGS = {
    # potential confounders -> used for adjustment
    "liver_disease":     {10: r"K7[0-4]|K76",        9: r"57[12]"},
    "alcohol_use":       {10: r"F10",                9: r"303|3050"},
    "solid_cancer":      {10: r"C[0-7]\d|C80",       9: r"1[4-9]\d"},
    "haem_malignancy":   {10: r"C8[1-9]|C9[0-6]",    9: r"20[0-8]"},
    "ckd":               {10: r"N18",                9: r"585"},
    "hypothyroidism":    {10: r"E0[23]",             9: r"24[34]"},
    # marrow disorders -> adjustment in a separate model (causes of macrocytosis)
    "mds":               {10: r"D46",                9: r"2387[2-5]"},
    # TRUE aplastic anaemia: constitutional (D61.0x / 284.0x), drug-induced (D61.1),
    # other external agents (D61.2), idiopathic (D61.3), other specified (D61.89 / 284.89),
    # unspecified (D61.9 / 284.9). Pancytopenia codes are deliberately excluded.
    "aplastic_anaemia":  {10: r"D610|D611|D612|D613|D6189|D619",
                          9:  r"2840|28489|2849"},
    # other marrow failure: pure red cell aplasia (D60 / 284.81), myelophthisis (D61.82 / 284.2)
    "other_marrow_failure": {10: r"D60|D6182",       9: r"28481|2842"},
    # coded pancytopenia (incl. chemotherapy- and drug-induced: D61.810/.811/.818, 284.11/.12/.19)
    # -> DESCRIPTIVE ONLY: near-collinear with the lab-defined cytopenia pattern
    "pancytopenia_coded": {10: r"D6181",             9: r"2841"},
    # aetiology of the anaemia -> DESCRIPTIVE ONLY (they define the exposure; adjusting
    # for them would remove the effect being studied)
    "b12_folate_deficiency": {10: r"D51|D52|E538",   9: r"2811|2812|2662"},
    "iron_deficiency":   {10: r"D50",                9: r"280"},
    "haemolytic_anaemia": {10: r"D5[5-9]",           9: r"28[23]"},
}
CONFOUNDER_FLAGS = ["liver_disease", "alcohol_use", "solid_cancer", "haem_malignancy",
                    "ckd", "hypothyroidism"]
MARROW_FLAGS = ["mds", "aplastic_anaemia", "other_marrow_failure"]
DESCRIPTIVE_FLAGS = ["pancytopenia_coded", "b12_folate_deficiency", "iron_deficiency",
                     "haemolytic_anaemia"]


def build_comorbidities(df, diag_path, dict_path, scope=COMORB_SCOPE):
    """Read diagnoses_icd in chunks, keep the cohort's rows, return one row per patient
    with 0/1 flags, plus a table of the codes that triggered each flag (with titles)."""
    if scope == "index" and "hadm_id" not in df.columns:
        print("hadm_id not in the Symile CSV - falling back to scope='subject'.")
        scope = "subject"
    key = "hadm_id" if scope == "index" else "subject_id"
    keep_ids = set(df[key].dropna().astype("int64"))
    parts = []
    for ch in pd.read_csv(diag_path, usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
                          dtype={"icd_code": str}, chunksize=1_000_000):
        parts.append(ch[ch[key].isin(keep_ids)])
    dx = pd.concat(parts, ignore_index=True)
    dx["icd_code"] = dx.icd_code.str.strip().str.upper()
    print(f"diagnoses_icd rows for the cohort: {len(dx):,} "
          f"({dx[key].nunique():,} of {len(keep_ids):,} {key}s have >=1 code)")

    flags = pd.DataFrame({key: sorted(keep_ids)})
    hits = []
    for name, pat in ICD_FLAGS.items():
        m = np.zeros(len(dx), bool)
        for ver, rx in pat.items():
            m |= (dx.icd_version == ver).values & dx.icd_code.str.match(f"(?:{rx})").values
        ids = set(dx.loc[m, key])
        flags[name] = flags[key].isin(ids).astype(int)
        h = dx.loc[m].groupby(["icd_version", "icd_code"])[key].nunique().reset_index(name="patients")
        h.insert(0, "flag", name)
        hits.append(h)
    hits = pd.concat(hits, ignore_index=True)
    if dict_path and os.path.exists(dict_path):
        dd = pd.read_csv(dict_path, dtype={"icd_code": str})
        dd["icd_code"] = dd.icd_code.str.strip().str.upper()
        hits = hits.merge(dd, on=["icd_code", "icd_version"], how="left")
    hits = hits.sort_values(["flag", "patients"], ascending=[True, False])
    flags["any_code"] = flags[key].isin(set(dx[key])).astype(int)
    return flags, hits, key


def comorbidity_prevalence(df, flags, key):
    """n (%) of each flag by MCV class and by Bessman group, with chi-square p."""
    d = df.merge(flags, on=key, how="left")
    out = []
    for grp_col, order in [("MCV_class", MCV_ORDER), ("bessman", BESSMAN_ORDER)]:
        dd = d[d[grp_col].notna()]
        for f in ICD_FLAGS:
            ct = pd.crosstab(dd[grp_col], dd[f]).reindex(index=order, columns=[0, 1], fill_value=0)
            p = stats.chi2_contingency(ct.values)[1] if ct[1].sum() > 0 else np.nan
            row = {"Grouping": grp_col, "Flag": f}
            for g in order:
                n, k = ct.loc[g].sum(), ct.loc[g, 1]
                row[g] = f"{k} ({100 * k / n:.1f})" if n else ""
            row["p"] = p
            out.append(row)
    out = pd.DataFrame(out)
    return {g: out[out.Grouping == g].dropna(axis=1, how="all").reset_index(drop=True)
            for g in ["MCV_class", "bessman"]}


def comorbidity_adjusted(df, flags, key):
    """Adjusted OR/HR for MCV class and Bessman groups: primary covariates,
    + confounder flags, + confounder and marrow-disorder flags."""
    d = df.merge(flags, on=key, how="left")
    allf = CONFOUNDER_FLAGS + MARROW_FLAGS
    d[allf] = d[allf].fillna(0)
    rows = []
    dummies = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    for name, extra in [("Primary covariates", []),
                        ("+ comorbidities", CONFOUNDER_FLAGS),
                        ("+ comorbidities + MDS/aplastic anaemia/marrow failure", allf)]:
        X = regression_design(d, adjusted=True)
        for f in extra:
            X[f] = d[f].astype(float)
        X = X.loc[:, X.std() > 0]
        rows += [[name] + r for r in fit_both(d, X, EXPOSURES)]
        dd = d[d.bessman.notna()]
        E = pd.DataFrame({b: (dd.bessman == b).astype(float) for b in dummies}, index=dd.index)
        XB = pd.concat([E, covariate_block(dd)] + [dd[[f]].astype(float) for f in extra], axis=1)
        XB = XB.loc[:, XB.std() > 0]
        rows += [[name] + r for r in fit_both(dd, XB, dummies)]
    return pd.DataFrame(rows, columns=["Model", "Exposure", "OR in-hospital (95% CI)", "p_OR",
                                       "HR 1-year (95% CI)", "p_HR"])


# ---- build only what the new analyses need ------------------------------------
save = lambda d, n: d.to_csv(os.path.join(OUTDIR, n), index=False)
