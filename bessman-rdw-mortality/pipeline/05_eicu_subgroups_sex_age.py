# -----------------------------------------------------------------------------
# Stage 05: eICU subgroup performance by sex and age (Tables S13a-d)
# Source: notebooks/External_validation_additional_with_sex_and_age.ipynb (cell V3)
# Needs the objects created by stage 04 in the same run.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# CELL V3: SUBGROUP ANALYSIS BY SEX AND AGE (eICU-CRD)  -  fairness / SAGER / TRIPOD+AI 14, 23a
# Run AFTER CELL V2 (needs: vc, y, preds, versions, val_metrics, boot_delta_auc,
# covariate_block, _dedup, BESSMAN_ORDER, BESSMAN_REF, VOUT, vsave, SEED).
#
# (1) Performance of the frozen models within each subgroup: AUROC, AUPRC, Brier,
#     calibration slope, calibration-in-the-large and O/E - for the frozen model and for the
#     logistic-recalibrated model (recalibrated on ALL eICU, cross-validated by hospital).
#     A recalibrated model that stays calibrated within each subgroup has no systematic
#     over- or under-prediction for that group.
# (2) Paired delta-AUROC (additive splines vs Bessman groups) within each subgroup.
# (3) Do the Bessman associations differ by sex or age? Adjusted ORs fitted within each
#     subgroup (CIs clustered by hospital) and a likelihood-ratio test of the
#     Bessman-group x subgroup interaction (5 df).
# Output: Tables S13a-c in results/external_validation_v2/ and subgroup_results.zip.
# Runtime ~10-15 min (N_BOOT_SUB bootstrap replicates per subgroup and model).
# =============================================================================
from scipy import stats as _st

N_BOOT_SUB = 200
AGE_CUT = 65
SUB_MODELS = ["Covariates only", "Bessman (classic cut-offs)", "Additive splines MCV + RDW",
              "Spline RDW only", "Tensor surface MCV x RDW"]
REC = "Logistic-recalibrated (CV by hospital)"

vs = vc.reset_index(drop=True).copy()
vs["Sex"] = np.where(vs.female == 1, "Female", "Male")
vs["Age group"] = np.where(vs.age >= AGE_CUT, f"{AGE_CUT} years or older", f"Under {AGE_CUT} years")
SUBGROUPS = [("Sex", "Female"), ("Sex", "Male"),
             ("Age group", f"Under {AGE_CUT} years"), ("Age group", f"{AGE_CUT} years or older")]

# ---- (1) + (2) performance within subgroups ------------------------------------
perf_rows, delta_rows = [], []
for var, lev in SUBGROUPS:
    m = (vs[var] == lev).values
    ys = y[m]
    for model in SUB_MODELS:
        for version, p in [("Frozen", preds[model]), ("Logistic-recalibrated", versions[model][REC])]:
            txt, _ = val_metrics(ys, np.asarray(p)[m], n_boot=N_BOOT_SUB)
            perf_rows.append({"Subgroup": var, "Level": lev, "n": int(m.sum()), "Deaths": int(ys.sum()),
                              "Mortality, %": round(100 * ys.mean(), 1), "Model": model,
                              "Version": version, **txt})
    dm, lo, hi, pb = boot_delta_auc(ys, np.asarray(preds["Bessman (classic cut-offs)"])[m],
                                    np.asarray(preds["Additive splines MCV + RDW"])[m], N_BOOT_SUB)
    dr, lor, hir, pbr = boot_delta_auc(ys, np.asarray(preds["Spline RDW only"])[m],
                                       np.asarray(preds["Additive splines MCV + RDW"])[m], N_BOOT_SUB)
    delta_rows.append({"Subgroup": var, "Level": lev,
                       "dAUROC splines vs Bessman (95% CI)": f"{dm:.4f} ({lo:.4f} to {hi:.4f})", "p": round(pb, 3),
                       "dAUROC splines vs RDW only (95% CI)": f"{dr:.4f} ({lor:.4f} to {hir:.4f})", "p (RDW only)": round(pbr, 3)})
sub_perf = pd.DataFrame(perf_rows)
sub_delta = pd.DataFrame(delta_rows)

# ---- (3) association heterogeneity --------------------------------------------
groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]


def _design_sub(d):
    E = pd.DataFrame({b: (d.bessman == b).astype(float) for b in groups}, index=d.index)
    return sm.add_constant(_dedup(pd.concat([E, covariate_block(d)], axis=1)), has_constant="add")


or_rows, int_rows = [], []
for var in ["Sex", "Age group"]:
    levels = [lev for v, lev in SUBGROUPS if v == var]
    for lev in levels:
        d = vs[vs[var] == lev].reset_index(drop=True)
        X = _design_sub(d)
        f = sm.Logit(d.death_inhosp.values, X).fit(disp=0, maxiter=300, cov_type="cluster",
                                                   cov_kwds={"groups": d.hospitalid.values})
        ci = np.exp(f.conf_int())
        for g in groups:
            if g in f.params.index:
                or_rows.append({"Subgroup": var, "Level": lev, "Bessman group": g,
                                "n in group": int((d.bessman == g).sum()),
                                "Deaths in group": int(d.death_inhosp[d.bessman == g].sum()),
                                "Adjusted OR (95% CI)": f"{np.exp(f.params[g]):.2f} ({ci.loc[g, 0]:.2f}-{ci.loc[g, 1]:.2f})"})
    # likelihood-ratio test: Bessman x subgroup interaction (whole cohort)
    ind = (vs[var] == levels[1]).astype(float)
    X0 = _design_sub(vs)
    if var == "Age group":                     # age is already in the covariates as age10; add the band
        X0 = X0.assign(age_band=ind)
    Xi = X0.copy()
    for g in groups:
        if g in Xi:
            Xi[f"{g} x {levels[1]}"] = Xi[g] * ind
    f0 = sm.Logit(vs.death_inhosp.values, X0).fit(disp=0, maxiter=300)
    f1 = sm.Logit(vs.death_inhosp.values, Xi).fit(disp=0, maxiter=300)
    lr = 2 * (f1.llf - f0.llf)
    dfree = Xi.shape[1] - X0.shape[1]
    int_rows.append({"Interaction tested": f"Bessman group x {var.lower()}", "LR chi2": round(lr, 2),
                     "df": dfree, "p": round(_st.chi2.sf(lr, dfree), 4)})
sub_or = pd.DataFrame(or_rows)
sub_int = pd.DataFrame(int_rows)

# ---- save and show ---------------------------------------------------------------
vsave(sub_perf, "tableS13a_subgroup_performance_sex_age.csv")
vsave(sub_delta, "tableS13b_subgroup_delta_auroc.csv")
vsave(sub_or, "tableS13c_subgroup_bessman_or.csv")
vsave(sub_int, "tableS13d_subgroup_interaction_tests.csv")
show_cols = ["Subgroup", "Level", "n", "Deaths", "Model", "Version", "AUROC", "Calibration slope",
             "Calibration-in-the-large", "O/E ratio"]
display(sub_perf[sub_perf.Model.isin(["Bessman (classic cut-offs)", "Additive splines MCV + RDW"])][show_cols])
display(sub_delta)
display(sub_or)
display(sub_int)

with zipfile.ZipFile("subgroup_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir(VOUT):
        if f.startswith("tableS13"):
            z.write(os.path.join(VOUT, f), f)
print("Saved subgroup_results.zip")
try:
    from google.colab import files
    files.download("subgroup_results.zip")
except ImportError:
    pass
