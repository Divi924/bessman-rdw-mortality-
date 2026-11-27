# -----------------------------------------------------------------------------
# Definitions: frozen-model external validation in eICU-CRD, single analytic cohort, recalibration, IPW
# Source: notebooks/Final_run_with_all_corrections.ipynb (cells V1 and V1b)
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# CELL V1: EXTERNAL VALIDATION IN eICU - DEFINITIONS
# Development = Symile-MIMIC (df, cm_flags from the setup cell). Validation = eICU-CRD.
# Models are fitted ONCE on the development data, frozen (coefficients, knots, imputation
# medians, column lists) and applied unchanged to eICU. Outcome: in-hospital mortality only
# (eICU has no post-discharge follow-up).
# Needs the setup cell and cell N1 (helpers: rcs_basis, _surface_cols, _bessman_dummies,
# perf_metrics, boot_delta_auc, make_lr_tuned, _cbc_matrix, marrow_screen_data,
# marrow_screen, diag_metrics, save_fig, build_cohort, build_comorbidities ...).
# =============================================================================
import zipfile
from scipy.special import expit, logit
from statsmodels.nonparametric.smoothers_lowess import lowess

N_BOOT_VAL = 500              # bootstrap replicates for validation CIs
MIN_HOSP_EVENTS = 10          # hospitals need >= 10 deaths and >= 10 survivors for per-hospital AUROC
MIN_HOSP_RDW = 50             # hospitals need >= 50 patients with RDW for RDW quantile mapping
VAL_MODELS = ["Covariates only", "Bessman (classic cut-offs)", "Additive splines MCV + RDW",
              "Spline RDW only", "Tensor surface MCV x RDW"]


# ----------------------------------------------------------------------------- data
def load_eicu(zip_path="eicu_validation_files.zip", folder="eicu"):
    """Unzip the BigQuery extract, apply the same eligibility as development, return
    (cohort df in build_cohort format, comorbidity flags, key, diagnoses path, keyword flags, flow)."""
    os.makedirs(folder, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(folder)
    raw = pd.read_csv(os.path.join(folder, "eicu_validation_data.csv"))
    flow = [("eICU first ICU stay per patient", len(raw), raw.hospitalid.nunique())]
    raw = raw[raw.age >= 18]
    flow.append(("Age >= 18", len(raw), raw.hospitalid.nunique()))
    raw = raw[raw.gender.isin(["F", "M"])]
    flow.append(("Sex recorded", len(raw), raw.hospitalid.nunique()))
    raw = raw[raw.hospital_expire_flag.notna()]
    flow.append(("Discharge status recorded", len(raw), raw.hospitalid.nunique()))
    path = os.path.join(folder, "eicu_eligible.csv")
    raw.to_csv(path, index=False)
    d, f2 = build_cohort(path)                      # same MCV/Hb, WHO anaemia, class rules
    for step, n_adm, _ in f2.itertuples(index=False):
        if step != "All admissions":
            flow.append((f"eICU: {step}", n_adm, d.hospitalid.nunique() if step.startswith("First") else np.nan))
    diag = os.path.join(folder, "eicu_diagnoses_icd.csv")
    flags, _, key = build_comorbidities(d, diag_path=diag, dict_path=None)
    kw = pd.read_csv(os.path.join(folder, "eicu_keyword_flags.csv"))
    return d, flags, key, diag, kw, pd.DataFrame(flow, columns=["Step", "Patients", "Hospitals"])


# ----------------------------------------------------------------------------- frozen design
def _dedup(X):
    """Drop constant columns and exact duplicates (e.g. lab panels that are missing together,
    giving identical missing-indicator columns) so the logistic fit is not singular."""
    X = X.loc[:, X.std() > 0]
    return X.loc[:, ~X.T.duplicated()]


def _logs(d):
    t = d.copy()
    for c in ["Creatinine", "Bilirubin", "INR"]:
        t[f"log_{c}"] = np.log(t[c].clip(lower=0.01))
    return t


def make_spec(dev, drop=()):
    """Everything the design matrix needs, taken from the DEVELOPMENT data only.
    REVISION: `drop` removes covariates from the frozen design (harmonised-covariate
    sensitivity analysis), e.g. ("Emergency", "log_INR", "log_INR_missing")."""
    t = _logs(dev)
    s = dev[dev.MCV.notna() & dev.RDW.notna()]
    return {"med": {c: float(t[c].median()) for c in ADJ_CONT},
            "mk": np.percentile(s.MCV, KNOT_PCT), "rk": np.percentile(s.RDW, KNOT_PCT),
            "cov_cols": None, "drop": list(drop)}


def cov_frozen(d, spec):
    t = _logs(d)
    X = pd.DataFrame(index=d.index)
    X["Bicytopenia"] = (d.pattern == "Bicytopenia").astype(float)
    X["Pancytopenia"] = (d.pattern == "Pancytopenia").astype(float)
    for c in ADJ_CONT:
        X[f"{c}_missing"] = t[c].isna().astype(float)
        X[c] = t[c].fillna(spec["med"][c])
    X["Female"] = d.female.astype(float)
    X["Emergency"] = d.emergency.astype(float)
    X = X.drop(columns=[c for c in spec.get("drop", []) if c in X])
    if spec["cov_cols"] is None:                       # fixed on development data
        spec["cov_cols"] = list(_dedup(X).columns)
    return X[spec["cov_cols"]]


def design(d, name, spec):
    cov = cov_frozen(d, spec)
    if name == "Covariates only":
        E = pd.DataFrame(index=d.index)
    elif name == "Bessman (classic cut-offs)":
        E = _bessman_dummies(d)
    elif name == "Additive splines MCV + RDW":
        S, n = _surface_cols(d.MCV.values, d.RDW.values, spec["mk"], spec["rk"], interaction=False)
        E = pd.DataFrame(S, columns=n, index=d.index)
    elif name == "Spline RDW only":
        E = pd.DataFrame(rcs_basis(d.RDW.values, spec["rk"]), index=d.index,
                         columns=[f"RDW_s{j}" for j in range(3)])
    elif name == "Tensor surface MCV x RDW":
        S, n = _surface_cols(d.MCV.values, d.RDW.values, spec["mk"], spec["rk"], interaction=True)
        E = pd.DataFrame(S, columns=n, index=d.index)
    return sm.add_constant(pd.concat([E, cov], axis=1), has_constant="add")


def freeze_models(dev, drop=()):
    """Fit each mortality model once on development data (complete MCV and RDW)."""
    d = dev[dev.MCV.notna() & dev.RDW.notna()]
    spec = make_spec(d, drop)
    frozen = {}
    for name in VAL_MODELS:
        X = design(d, name, spec)
        fit = sm.Logit(d.death_inhosp.values, X).fit(disp=0, maxiter=300)
        frozen[name] = {"cols": list(X.columns), "beta": np.asarray(fit.params)}
    return spec, frozen


def predict_frozen(d, name, spec, frozen):
    X = design(d, name, spec)[frozen[name]["cols"]]
    return expit(X.values @ frozen[name]["beta"])


# ----------------------------------------------------------------------------- metrics
def _citl(y, p):
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    return sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]


def val_metrics(y, p, n_boot=N_BOOT_VAL, seed=SEED):
    """AUROC, AUPRC, Brier, calibration slope, calibration-in-the-large (+ O/E) with bootstrap CIs."""
    y = np.asarray(y)
    est = list(perf_metrics(y, p)) + [y.mean() / p.mean()]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(list(perf_metrics(y[i], p[i])) + [y[i].mean() / p[i].mean()])
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    names = ["AUROC", "AUPRC", "Brier", "Calibration slope", "Calibration-in-the-large", "O/E ratio"]
    return {n: f"{e:.3f} ({l:.3f}-{h:.3f})" for n, e, l, h in zip(names, est, lo, hi)}, dict(zip(names, est))


def boot_delta_logloss(y, p1, p2, n_boot=N_BOOT_VAL, seed=SEED):
    """Mean log-loss of model 1 minus model 2 (positive = model 2 better)."""
    y = np.asarray(y)
    ll = lambda p: -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    d = ll(p1) - ll(p2)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), 2 * d.sum()   # last = deviance gain


def calibration_figure(y, preds, outdir, name, title):
    """Decile points + LOESS curve for each model, frozen and intercept-recalibrated."""
    y = np.asarray(y)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    pal = {"Bessman (classic cut-offs)": "#577590", "Additive splines MCV + RDW": "#e76f51",
           "Covariates only": "#9aa5b1", "Spline RDW only": "#2a9d8f", "Tensor surface MCV x RDW": "#264653"}
    top = 0
    for ax, recal in zip(axes, [False, True]):
        for m, p in preds.items():
            if recal:
                p = expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) + _citl(y, p))
            q = pd.qcut(p, 10, labels=False, duplicates="drop")
            g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").mean()
            sm_ = lowess(y, p, frac=0.4, it=0, return_sorted=True)   # it=0: no robustness step for 0/1 y
            ax.plot(sm_[:, 0], sm_[:, 1], color=pal.get(m, "k"), lw=1.4, label=m)
            ax.plot(g.p, g.y, "o", color=pal.get(m, "k"), ms=3.5)
            top = max(top, g.p.max(), g.y.max())
        ax.set_title("Frozen development model" if not recal else "After intercept recalibration")
        ax.set_xlabel("Predicted risk of in-hospital death")
        ax.grid(alpha=.3)
    for ax in axes:
        ax.plot([0, top * 1.05], [0, top * 1.05], color="grey", ls="--", lw=.8)
        ax.set_xlim(0, top * 1.05)
        ax.set_ylim(0, top * 1.05)
    axes[0].set_ylabel("Observed proportion")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    save_fig(fig, outdir, name)


# ----------------------------------------------------------------------------- hospital heterogeneity
def _hanley_se(auc, n1, n0):
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0))


def hospital_meta(v, preds, outdir):
    """Per-hospital AUROC, pooled with DerSimonian-Laird random effects on the logit scale."""
    rows, per = [], {}
    for m, p in preds.items():
        recs = []
        for h, g in v.assign(p=p).groupby("hospitalid"):
            n1, n0 = int(g.death_inhosp.sum()), int((1 - g.death_inhosp).sum())
            if n1 < MIN_HOSP_EVENTS or n0 < MIN_HOSP_EVENTS:
                continue
            a = roc_auc_score(g.death_inhosp, g.p)
            a = np.clip(a, 0.501, 0.999)
            se = _hanley_se(a, n1, n0) / (a * (1 - a))          # delta method, logit scale
            recs.append((h, n1 + n0, n1, a, logit(a), se))
        r = pd.DataFrame(recs, columns=["hospitalid", "n", "deaths", "AUROC", "logit", "se"])
        per[m] = r
        if len(r) < 3:
            rows.append([m, len(r)] + [np.nan] * 6)
            continue
        w = 1 / r.se ** 2
        fe = (w * r.logit).sum() / w.sum()
        Q = (w * (r.logit - fe) ** 2).sum()
        k = len(r)
        tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        wr = 1 / (r.se ** 2 + tau2)
        mu = (wr * r.logit).sum() / wr.sum()
        se_mu = np.sqrt(1 / wr.sum())
        tcrit = stats.t.ppf(.975, k - 2)
        pi = (mu - tcrit * np.sqrt(tau2 + se_mu ** 2), mu + tcrit * np.sqrt(tau2 + se_mu ** 2))
        i2 = max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0
        rows.append([m, k, expit(mu), expit(mu - 1.96 * se_mu), expit(mu + 1.96 * se_mu),
                     expit(pi[0]), expit(pi[1]), i2])
    meta = pd.DataFrame(rows, columns=["Model", "Hospitals", "Pooled AUROC", "CI low", "CI high",
                                       "95% PI low", "95% PI high", "I2 %"])
    show = [m for m in ["Bessman (classic cut-offs)", "Additive splines MCV + RDW"] if m in per]
    fig, axes = plt.subplots(1, len(show), figsize=(5.5 * len(show), 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, show):
        r = per[m].sort_values("AUROC").reset_index(drop=True)
        lo = expit(r.logit - 1.96 * r.se)
        hi = expit(r.logit + 1.96 * r.se)
        ax.errorbar(r.index, r.AUROC, yerr=[r.AUROC - lo, hi - r.AUROC], fmt="o", ms=3,
                    color="#577590", ecolor="#c7cdd4", lw=1)
        mrow = meta[meta.Model == m].iloc[0]
        ax.axhline(mrow["Pooled AUROC"], color="#e76f51", lw=1.2, label=f"pooled {mrow['Pooled AUROC']:.3f}")
        ax.axhspan(mrow["95% PI low"], mrow["95% PI high"], color="#e76f51", alpha=.12, label="95% prediction interval")
        ax.axhline(0.5, color="grey", ls=":", lw=.8)
        ax.set_title(m, fontsize=9)
        ax.set_xlabel(f"Hospitals (>= {MIN_HOSP_EVENTS} deaths), sorted")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("AUROC, in-hospital mortality")
    fig.tight_layout()
    save_fig(fig, outdir, "figV2_hospital_auroc")
    return meta, pd.concat({m: r for m, r in per.items()}, names=["Model"]).reset_index(level=0)


# ----------------------------------------------------------------------------- RDW harmonisation
def rdw_quantile_map(v, dev):
    """Sensitivity analysis for analyser differences: replace each eICU RDW by the development
    RDW at the same within-hospital percentile (hospitals with >= MIN_HOSP_RDW patients)."""
    v = v.copy()
    ref = dev.RDW.dropna().values
    mapped = v.RDW.copy()
    for h, g in v[v.RDW.notna()].groupby("hospitalid"):
        if len(g) >= MIN_HOSP_RDW:
            pct = g.RDW.rank(pct=True, method="average") - 0.5 / len(g)
            mapped.loc[g.index] = np.quantile(ref, pct.clip(0, 1))
    v["RDW_raw"] = v.RDW
    v["RDW"] = mapped
    v["RDW_high"] = (v.RDW > RDW_CUT).astype(int)
    v["bessman"] = assign_bessman(v, RDW_CUT)
    return v


# ----------------------------------------------------------------------------- case mix
def case_mix(dev, val):
    def summ(d, label):
        r = {"Cohort": label, "n": len(d), "Hospitals": d.hospitalid.nunique() if "hospitalid" in d else 1,
             "Age, median [IQR]": _med(d.age), "Female, %": round(100 * d.female.mean(), 1),
             "Emergency admission, %": round(100 * d.emergency.mean(), 1)}
        for c in ["Hemoglobin", "MCV", "RDW", "Platelets", "WBC", "Creatinine", "Bilirubin", "Albumin", "INR"]:
            r[f"{c}, median [IQR]"] = _med(d[c])
            r[f"{c} missing, %"] = round(100 * d[c].isna().mean(), 1)
        for b in BESSMAN_ORDER:
            r[f"{b}, %"] = round(100 * (d.bessman == b).mean(), 1)
        for p_ in PATTERN_ORDER:
            r[f"{p_}, %"] = round(100 * (d.pattern == p_).mean(), 1)
        r["In-hospital mortality, %"] = round(100 * d.death_inhosp.mean(), 1)
        return r
    return pd.DataFrame([summ(dev, "Development: Symile-MIMIC"), summ(val, "Validation: eICU-CRD")]).T


def _med(s):
    s = pd.Series(s).dropna()
    return f"{s.median():.1f} [{s.quantile(.25):.1f}-{s.quantile(.75):.1f}]" if len(s) else ""


# ----------------------------------------------------------------------------- replication
def replicate_bessman(dev, val, n_boot=200):
    """Adjusted ORs for the Bessman groups re-estimated in each cohort (association replication)
    and the in-hospital population attributable fraction.
    REVISION: (i) the PAF is now standardised (g-computation, std_paf_logit from cell N1)
    instead of Miettinen's formula with the OR, which overstates the PAF when mortality is
    10-15%; (ii) in eICU the OR CIs are cluster-robust by hospital (patients within a hospital
    are not independent); the bootstrap for the eICU PAF resamples hospitals."""
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    out = []

    def _fit(dd):
        E = pd.DataFrame({b: (dd.bessman == b).astype(float) for b in groups}, index=dd.index)
        X = sm.add_constant(_dedup(pd.concat([E, covariate_block(dd)], axis=1)), has_constant="add")
        return X, sm.Logit(dd.death_inhosp.values, X).fit(disp=0, maxiter=300)

    for label, d in [("Symile-MIMIC", dev), ("eICU", val)]:
        d = d[d.bessman.notna()].reset_index(drop=True)
        X, fit = _fit(d)
        clustered = "hospitalid" in d and d.hospitalid.nunique() > 1
        if clustered:
            fit_ci = sm.Logit(d.death_inhosp.values, X).fit(disp=0, maxiter=300, cov_type="cluster",
                                                            cov_kwds={"groups": d.hospitalid.values})
        else:
            fit_ci = fit
        ci = np.exp(fit_ci.conf_int())
        sets = {g: [g] for g in groups if g in X.columns}
        sets["All non-reference groups"] = list(sets)
        est = std_paf_logit(X, fit.params, sets)
        rng = np.random.default_rng(SEED)
        bs = []
        hosp = d.hospitalid.unique() if clustered else None
        by_h = d.groupby("hospitalid").indices if clustered else None
        for _ in range(n_boot):
            if clustered:                               # cluster bootstrap: resample hospitals
                idx = np.concatenate([by_h[h] for h in rng.choice(hosp, len(hosp), replace=True)])
            else:
                idx = rng.integers(0, len(d), len(d))
            db = d.iloc[idx].reset_index(drop=True)
            try:
                Xb, fb = _fit(db)
                bs.append(std_paf_logit(Xb, fb.params, sets))
            except Exception:
                pass
        for g in sets:
            arr = np.array([b[g][0] for b in bs if g in b])
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            paf_txt = f"{100 * est[g][0]:.1f} ({100 * lo:.1f} to {100 * hi:.1f})"
            if g == "All non-reference groups":
                out.append([label, g, "", "", "", "", paf_txt, round(est[g][1])])
                continue
            n_g = int((d.bessman == g).sum())
            p = fit_ci.pvalues[g]
            out.append([label, g, f"{n_g} ({100 * n_g / len(d):.1f})", int(d.death_inhosp[d.bessman == g].sum()),
                        f"{np.exp(fit.params[g]):.2f} ({ci.loc[g, 0]:.2f}-{ci.loc[g, 1]:.2f})",
                        "<0.001" if p < .001 else f"{p:.3f}", paf_txt, round(est[g][1])])
    return pd.DataFrame(out, columns=["Cohort", f"Group (ref: {BESSMAN_REF})", "n (%)", "In-hospital deaths",
                                      "Adjusted OR (95% CI; eICU cluster-robust)", "p",
                                      "Standardised PAF in-hospital, % (95% CI)", "Excess in-hospital deaths"])


# ----------------------------------------------------------------------------- Aim 2 in eICU
def marrow_validation(dev, dev_flags, dev_key, dev_diag, val, val_flags, val_key, val_diag, kw, outdir):
    """(i) diagnostic accuracy of the Bessman rules in eICU with ICD-only and ICD-or-text references;
    (ii) CBC models fitted on Symile-MIMIC (frozen) applied to eICU."""
    dD = marrow_screen_data(dev, dev_flags, dev_key, dev_diag)
    dV = marrow_screen_data(val, val_flags, val_key, val_diag)
    dV = dV.merge(kw.drop(columns=["subject_id", "patientunitstayid"], errors="ignore"), on="hadm_id", how="left")
    kwc = [c for c in kw.columns if c.startswith("kw_")]
    dV[kwc] = dV[kwc].fillna(0)
    dV["marrow_text"] = dV[["kw_haem_malignancy", "kw_mds", "kw_aplastic_marrow_failure"]].max(1)
    dV["chemo_drug"] = dV[["chemo_drug", "kw_chemo"]].max(1)
    dV["solid_cancer"] = dV[["solid_cancer", "kw_solid_cancer"]].max(1)
    refs = {"ICD codes only": dV.marrow_icd.values,
            "ICD codes or diagnosis/past-history text": np.maximum(dV.marrow_icd.values, dV.marrow_text.values)}
    acc = []
    for lab, r in refs.items():
        x = dV.copy()
        x["marrow_icd"] = r
        x["marrow_like"] = ((x.marrow_icd == 1) & (x.multilineage == 1)).astype(int)
        a = marrow_screen(x)
        a.insert(0, "eICU reference definition", lab)
        acc.append(a)
    acc = pd.concat(acc, ignore_index=True)

    # frozen CBC models
    sets = {"MCV + RDW": ["MCV", "RDW"], "Hb + platelets + WBC": ["Hemoglobin", "Platelets", "WBC"],
            "Full CBC (Hb, platelets, WBC, MCV, RDW)": ["Hemoglobin", "Platelets", "WBC", "MCV", "RDW"]}
    dD = dD[dD.Hemoglobin.notna()].reset_index(drop=True)
    kn = {}
    for c in ["MCV", "RDW", "Hemoglobin", "Platelets", "WBC"]:
        x = dD[c].values.astype(float)
        if c in ("Platelets", "WBC"):
            x = np.log(np.clip(x, 0.1, None))
        kn[c] = np.percentile(x, KNOT_PCT)
    dV = dV[dV.Hemoglobin.notna()].reset_index(drop=True)
    yV = np.maximum(dV.marrow_icd.values, dV.marrow_text.values)
    preds, rows = {}, []
    rng = np.random.default_rng(SEED)
    for name, cols in sets.items():
        mdl = make_lr_tuned().fit(_cbc_matrix(dD, cols, kn), dD.marrow_icd.astype(int))
        p = mdl.predict_proba(_cbc_matrix(dV, cols, kn))[:, 1]
        preds[name] = p
        bs = [roc_auc_score(yV[i], p[i]) for i in (rng.integers(0, len(yV), len(yV)) for _ in range(N_BOOT_VAL))
              if 0 < yV[i].sum() < len(i)]
        rows.append(["ICD or text", name, roc_auc_score(yV, p), *np.percentile(bs, [2.5, 97.5]),
                     average_precision_score(yV, p), len(yV), int(yV.sum())])
    auc = pd.DataFrame(rows, columns=["eICU reference", "Frozen CBC model", "AUROC", "CI low", "CI high",
                                      "AUPRC", "n", "cases"])
    dm, lo, hi, pb = boot_delta_auc(yV, preds["Hb + platelets + WBC"],
                                    preds["Full CBC (Hb, platelets, WBC, MCV, RDW)"], N_BOOT_VAL)
    delta = pd.DataFrame([["ICD or text", "Adding MCV + RDW to Hb + platelets + WBC", dm, lo, hi, pb]],
                         columns=["eICU reference", "Comparison", "delta_AUROC", "CI_low", "CI_high", "p_boot"])
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for (name, p), c in zip(preds.items(), ["#2a9d8f", "#f4a261", "#e76f51"]):
        fpr, tpr, _ = roc_curve(yV, p)
        ax.plot(fpr, tpr, color=c, lw=1.4, label=f"{name} ({roc_auc_score(yV, p):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=.7, ls="--")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("eICU: frozen CBC models vs haem malignancy /\nmarrow disorder (ICD or text)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(alpha=.3)
    fig.tight_layout()
    save_fig(fig, outdir, "figV3_roc_marrow_eicu")
    prev = pd.DataFrame({"Reference": list(refs), "eICU cases": [int(r.sum()) for r in refs.values()],
                         "eICU prevalence %": [round(100 * r.mean(), 1) for r in refs.values()]})
    return acc, auc, delta, prev

# =============================================================================
# CELL V1b: PATCH - SINGLE ANALYTIC COHORT + LOGISTIC RECALIBRATION (definitions)
# Run after CELL V1 (definitions) and before the revised CELL V2.
#
# 1) Single denominator. Every eICU analysis now uses ONE analytic cohort: anaemic first
#    ICU admissions with a complete index CBC (Hb, MCV, RDW, platelets, WBC). Previously
#    Table V1 used all 73,258 anaemic patients, Tables V2-V6 used the RDW-complete subset
#    (68,872) and the marrow analyses used the complete-CBC subset (67,995). In addition,
#    patients with missing platelets/WBC were silently classed as "no thrombocytopenia /
#    no leucopenia" in the cytopenia pattern (a covariate) - the complete-CBC rule removes
#    that misclassification. The same rule is applied to the development cohort.
#
# 2) Recalibration. For each frozen model, three versions are evaluated in eICU:
#      frozen                  - development coefficients unchanged
#      intercept-recalibrated  - logit(p*) = a0 + logit(p)           (re-estimates baseline risk)
#      logistic-recalibrated   - logit(p*) = a + b * logit(p)        (intercept + slope)
#    The recalibration parameters are estimated with 5-fold cross-validation BY HOSPITAL
#    (fitted in 4/5 of hospitals, applied to the held-out hospitals), so the recalibrated
#    performance is not evaluated on the data used to recalibrate. The full-eICU
#    recalibration equations are also reported (these are what a user would apply).
#    Calibration is summarised with the integrated calibration index (ICI), E50 and E90
#    (Austin & Steyerberg, Stat Med 2019), from a LOESS calibration curve.
# =============================================================================
from sklearn.model_selection import GroupKFold

CBC_REQUIRED = ["Hemoglobin", "MCV", "RDW", "Platelets", "WBC"]
N_RECAL_FOLDS = 5
N_BOOT_RECAL = 200          # bootstrap replicates for metrics of the recalibrated versions
N_BOOT_ICI = 200            # bootstrap replicates for ICI / E50 / E90 CIs
# Runtime at n~68,000: ~0.3 s per metric replicate and ~0.1 s per ICI replicate, per model-version.
# 5 models x 3 versions at 200/200 adds ~20 min. Quick look: N_BOOT_RECAL = N_BOOT_ICI = 50.
CAL_FRAC = 0.75             # LOESS span for calibration curves (Austin & Steyerberg 2019)
RECAL_VERSIONS = ["Frozen", "Intercept-recalibrated (CV by hospital)",
                  "Logistic-recalibrated (CV by hospital)"]


# ----------------------------------------------------------------------------- denominator
def complete_cbc(d):
    """Return (analytic cohort with a complete index CBC, excluded rows)."""
    keep = d[CBC_REQUIRED].notna().all(axis=1)
    return d[keep].reset_index(drop=True), d[~keep].reset_index(drop=True)


def included_vs_excluded(inc, exc):
    """Characteristics of the analytic cohort vs patients excluded for an incomplete CBC."""
    def col(d):
        return {"n": len(d),
                "Hospitals": d.hospitalid.nunique() if "hospitalid" in d else 1,
                "Age, median [IQR]": _med(d.age),
                "Female, %": round(100 * d.female.mean(), 1),
                "Hemoglobin, median [IQR]": _med(d.Hemoglobin),
                "MCV, median [IQR]": _med(d.MCV),
                "RDW missing, n": int(d.RDW.isna().sum()),
                "Platelets missing, n": int(d.Platelets.isna().sum()),
                "WBC missing, n": int(d.WBC.isna().sum()),
                "In-hospital deaths, n": int(d.death_inhosp.sum()),
                "In-hospital mortality, %": round(100 * d.death_inhosp.mean(), 1)}
    t = pd.DataFrame({"Analytic cohort (complete CBC)": col(inc), "Excluded (incomplete CBC)": col(exc)})
    tab = [[inc.death_inhosp.sum(), len(inc) - inc.death_inhosp.sum()],
           [exc.death_inhosp.sum(), len(exc) - exc.death_inhosp.sum()]]
    t.loc["Mortality difference, chi-square p", "Excluded (incomplete CBC)"] = \
        f"{stats.chi2_contingency(tab)[1]:.3g}" if len(exc) else ""
    return t


# ----------------------------------------------------------------------------- recalibration
def _lp(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def recal_fit(y, p):
    """Intercept-only (offset) and logistic (intercept + slope) recalibration fits."""
    lp = _lp(p)
    f0 = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    f1 = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    return f0, f1


def recal_cv(y, p, groups, k=N_RECAL_FOLDS):
    """Out-of-fold recalibrated predictions, folds defined by hospital."""
    y, p = np.asarray(y), np.asarray(p)
    p_int, p_log = np.empty_like(p), np.empty_like(p)
    for tr, te in GroupKFold(n_splits=k).split(p.reshape(-1, 1), y, groups):
        f0, f1 = recal_fit(y[tr], p[tr])
        lp = _lp(p[te])
        p_int[te] = expit(f0.params[0] + lp)
        p_log[te] = expit(f1.params[0] + f1.params[1] * lp)
    return p_int, p_log


def cal_curve(y, p):
    """LOESS calibration curve evaluated at each prediction (original order)."""
    p = np.asarray(p, float)
    f = lowess(np.asarray(y, float), p, frac=CAL_FRAC, it=0,
               delta=0.005 * (p.max() - p.min()), return_sorted=False)
    return np.clip(f, 0, 1)


def ici_e50_e90(y, p):
    a = np.abs(cal_curve(y, p) - np.asarray(p))
    return np.array([a.mean(), np.median(a), np.percentile(a, 90)])


def ici_boot(y, p, n_boot=N_BOOT_ICI, seed=SEED):
    y, p = np.asarray(y), np.asarray(p)
    est = ici_e50_e90(y, p)
    rng = np.random.default_rng(seed)
    bs = [ici_e50_e90(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return {n: f"{e:.3f} ({l:.3f}-{h:.3f})" for n, e, l, h in zip(["ICI", "E50", "E90"], est, lo, hi)}


def recalibration_analysis(y, preds, groups):
    """Returns (performance by version, recalibration equations, dict of recalibrated predictions)."""
    perf_rows, eq_rows, versions = [], [], {}
    for m, p in preds.items():
        p_int, p_log = recal_cv(y, p, groups)
        versions[m] = dict(zip(RECAL_VERSIONS, [p, p_int, p_log]))
        for v, pv in versions[m].items():
            txt, _ = val_metrics(y, pv, n_boot=N_BOOT_RECAL)
            perf_rows.append({"Model": m, "Version": v, **txt, **ici_boot(y, pv)})
        f0, f1 = recal_fit(y, p)
        c0, c1 = f0.conf_int(), f1.conf_int()
        eq_rows.append({"Model": m,
                        "Intercept-only: a0 (95% CI)": f"{f0.params[0]:.3f} ({c0[0, 0]:.3f} to {c0[0, 1]:.3f})",
                        "Logistic: intercept a (95% CI)": f"{f1.params[0]:.3f} ({c1[0, 0]:.3f} to {c1[0, 1]:.3f})",
                        "Logistic: slope b (95% CI)": f"{f1.params[1]:.3f} ({c1[1, 0]:.3f} to {c1[1, 1]:.3f})",
                        "Updated model": f"logit(p_eICU) = {f1.params[0]:.3f} + {f1.params[1]:.3f} x logit(p_dev)"})
    return pd.DataFrame(perf_rows), pd.DataFrame(eq_rows), versions


def calibration_figure3(y, versions, models, outdir, name, title):
    """Decile points + LOESS curve: frozen | intercept-recalibrated | logistic-recalibrated."""
    y = np.asarray(y)
    pal = {"Bessman (classic cut-offs)": "#577590", "Additive splines MCV + RDW": "#e76f51",
           "Covariates only": "#9aa5b1", "Spline RDW only": "#2a9d8f", "Tensor surface MCV x RDW": "#264653"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    top = 0
    for ax, v in zip(axes, RECAL_VERSIONS):
        for m in models:
            p = versions[m][v]
            o = np.argsort(p)
            f = cal_curve(y, p)
            ax.plot(p[o], f[o], color=pal.get(m, "k"), lw=1.4, label=m)
            q = pd.qcut(p, 10, labels=False, duplicates="drop")
            g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").mean()
            ax.plot(g.p, g.y, "o", color=pal.get(m, "k"), ms=3.5)
            top = max(top, g.p.max(), g.y.max())
        ax.set_title(v.replace(" (CV by hospital)", "\n(5-fold cross-validated by hospital)"), fontsize=10)
        ax.set_xlabel("Predicted risk of in-hospital death")
        ax.grid(alpha=.3)
    for ax in axes:
        ax.plot([0, top * 1.05], [0, top * 1.05], color="grey", ls="--", lw=.8)
        ax.set_xlim(0, top * 1.05)
        ax.set_ylim(0, top * 1.05)
    axes[0].set_ylabel("Observed proportion")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    save_fig(fig, outdir, name)


# =============================================================================
# REVISION: two further eICU sensitivity analyses (definitions; run in CELL V2)
#
# 3) Harmonised covariates. The frozen models are poorly calibrated in eICU (slope ~0.55)
#    for EVERY model including covariates-only, so the base covariate set - not MCV/RDW -
#    transports badly. Two covariates are not comparable between the cohorts:
#      * Emergency admission: MIMIC admission_type EMER/URGENT (76.8%) vs the eICU extract
#        (34.9%) - different source fields, not a real case-mix difference;
#      * INR: missing in 10.6% (MIMIC) vs 48.4% (eICU), so its frozen missing-indicator
#        coefficient carries a different meaning.
#    All models are refrozen on the development data WITHOUT these covariates and re-applied.
#    If the calibration slope moves towards 1 and the MCV/RDW comparisons do not change,
#    the miscalibration is attributable to covariate definitions, not to the morphology terms.
#
# 4) Selection into the analytic cohort. Patients excluded for an incomplete CBC (mostly
#    missing RDW) died more often (12.4% vs 10.7%). Inverse-probability-of-selection weights
#    (stabilised, truncated at the 1st/99th percentile) re-weight the analytic cohort to the
#    full anaemic eICU cohort; the Bessman ORs (cluster-robust) and frozen-model AUROCs are
#    re-estimated with these weights.
# =============================================================================
HARMONISE_DROP = ("Emergency", "log_INR", "log_INR_missing")


def harmonised_sensitivity(dev, val, drop=HARMONISE_DROP, n_boot=N_BOOT_VAL):
    """Frozen-model performance in eICU when the non-transportable covariates are removed."""
    spec_h, frozen_h = freeze_models(dev, drop=drop)
    y = val.death_inhosp.values
    preds_h = {m: predict_frozen(val, m, spec_h, frozen_h) for m in VAL_MODELS}
    rows = []
    for m, p in preds_h.items():
        txt, _ = val_metrics(y, p, n_boot=n_boot)
        rows.append({"Model": m, "Covariates": "harmonised (no Emergency, no INR)", **txt})
    perf = pd.DataFrame(rows)
    comp = []
    for a, b in [("Bessman (classic cut-offs)", "Additive splines MCV + RDW"),
                 ("Spline RDW only", "Additive splines MCV + RDW"),
                 ("Additive splines MCV + RDW", "Tensor surface MCV x RDW")]:
        dm, lo, hi, pb = boot_delta_auc(y, preds_h[a], preds_h[b], n_boot)
        comp.append([f"{b}  vs  {a}", dm, lo, hi, pb])
    comp = pd.DataFrame(comp, columns=["Comparison (second vs first), harmonised covariates",
                                       "delta_AUROC", "CI_low", "CI_high", "p_boot"])
    return perf, comp, preds_h


def selection_weights(val_all, trunc=(1, 99)):
    """Stabilised inverse-probability-of-selection weights for the complete-CBC cohort.
    Selection model (logistic): age, sex, Hb, MCV, emergency, log creatinine (+ missing
    indicator), in-hospital death, and the hospital's smoothed complete-CBC rate (logit).
    Returns (weights aligned to complete_cbc(val_all)[0], diagnostics dict)."""
    d = val_all.reset_index(drop=True).copy()
    s = d[CBC_REQUIRED].notna().all(axis=1).astype(int)
    g = d.assign(s=s).groupby("hospitalid").s
    rate = (g.transform("sum") + 0.5) / (g.transform("count") + 1.0)
    lc = np.log(d.Creatinine.clip(lower=0.01))
    Z = pd.DataFrame({"age10": d.age10, "female": d.female, "Hemoglobin": d.Hemoglobin, "MCV": d.MCV,
                      "emergency": d.emergency, "log_Creatinine": lc.fillna(lc.median()),
                      "log_Creatinine_missing": lc.isna().astype(float),
                      "death_inhosp": d.death_inhosp, "hosp_rate_logit": logit(rate)})
    Z = sm.add_constant(Z.loc[:, Z.std() > 0], has_constant="add")
    f = sm.Logit(s.values, Z).fit(disp=0, maxiter=300)
    ps = np.clip(f.predict(Z), 1e-4, 1)
    w = (s.mean() / ps)[s.values == 1]
    lo, hi = np.percentile(w, trunc)
    w = np.clip(w, lo, hi)
    diag = {"Selected n": int(s.sum()), "Excluded n": int((1 - s).sum()),
            "Weight mean": round(float(w.mean()), 3), "Weight min": round(float(w.min()), 3),
            "Weight max": round(float(w.max()), 3),
            "Effective sample size": int(w.sum() ** 2 / (w ** 2).sum()),
            "Selection-model AUROC": round(roc_auc_score(s, ps), 3)}
    return np.asarray(w), diag


def ipw_sensitivity(val, w, preds):
    """Bessman ORs (cluster-robust by hospital) and frozen-model AUROCs, IPW vs unweighted."""
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    d = val.reset_index(drop=True)
    E = pd.DataFrame({b: (d.bessman == b).astype(float) for b in groups})
    X = sm.add_constant(_dedup(pd.concat([E, covariate_block(d).reset_index(drop=True)], axis=1)),
                        has_constant="add")
    rows = []
    for lab, ww in [("Unweighted", np.ones(len(d))), ("IPW (complete-CBC selection)", w)]:
        f = sm.GLM(d.death_inhosp.values, X, family=sm.families.Binomial(), var_weights=ww).fit(
            cov_type="cluster", cov_kwds={"groups": d.hospitalid.values})
        ci = np.exp(f.conf_int())
        for g in groups:
            if g in f.params.index:
                rows.append([lab, g, f"{np.exp(f.params[g]):.2f} ({ci.loc[g, 0]:.2f}-{ci.loc[g, 1]:.2f})",
                             "<0.001" if f.pvalues[g] < .001 else f"{f.pvalues[g]:.3f}"])
    ors = pd.DataFrame(rows, columns=["Analysis", f"Group (ref: {BESSMAN_REF})",
                                      "Adjusted OR (95% CI, cluster-robust)", "p"])
    y = d.death_inhosp.values
    auc = pd.DataFrame([[m, roc_auc_score(y, p), roc_auc_score(y, p, sample_weight=w)]
                        for m, p in preds.items()],
                       columns=["Model", "AUROC unweighted", "AUROC IPW"])
    return ors, auc
