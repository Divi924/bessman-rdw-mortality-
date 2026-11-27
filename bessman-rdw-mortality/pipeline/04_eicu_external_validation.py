# -----------------------------------------------------------------------------
# Stage 04: eICU-CRD frozen external validation (Tables V0-V10, Figs V1-V3)
# Source: notebooks/Final_run_with_all_corrections.ipynb (cell V2 revised)
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# CELL V2 (REVISED): EXTERNAL VALIDATION IN eICU - RUN
# Replaces the original CELL V2. Needs: setup cell, cell N1, CELL V1, CELL V1b, and
# eicu_validation_files.zip uploaded. Runtime ~15-30 min (bootstraps; set N_BOOT_VAL = 200
# and N_BOOT_ICI = 100 for a quick look).
# Changes vs original: single analytic cohort (complete CBC) for every table; new
# Table V0b (included vs excluded); new Tables V2b/V2c (recalibration); Fig V1 now has
# three panels; denominator audit at the end.
# REVISION (Oct 2026): Table V6 now has a standardised PAF + cluster-robust ORs; new
# Tables V2d/V2e/V3b (harmonised covariates, no Emergency/INR) and V10a-c (IPW for the
# complete-CBC selection).
# =============================================================================
VOUT = os.path.join(OUTDIR, "external_validation_v2")
os.makedirs(VOUT, exist_ok=True)
vsave = lambda d, n, idx=False: d.to_csv(os.path.join(VOUT, n), index=idx)

# ---- data + single analytic cohort --------------------------------------------
val_all, val_flags, val_key, val_diag, val_kw, val_flow = load_eicu("eicu_validation_files.zip")
val, val_excl = complete_cbc(val_all)
dev, dev_excl = complete_cbc(df)
if len(dev_excl):
    print(f"NOTE: {len(dev_excl)} development patients lack a complete CBC and are excluded "
          f"from the validation analyses (development n = {len(dev)})")
val_flow.loc[len(val_flow)] = ["eICU: complete index CBC (Hb, MCV, RDW, platelets, WBC) = ANALYTIC COHORT",
                               len(val), val.hospitalid.nunique()]
vsave(val_flow, "tableV0_eicu_flow.csv")
display(val_flow)
inc_exc = included_vs_excluded(val, val_excl)
vsave(inc_exc, "tableV0b_included_vs_excluded.csv", idx=True)
display(inc_exc)
N_ANALYTIC = len(val)
print(f"eICU analytic cohort: n={N_ANALYTIC}, deaths={int(val.death_inhosp.sum())}, "
      f"hospitals={val.hospitalid.nunique()} | development n={len(dev)}")

cmix = case_mix(dev, val)
vsave(cmix, "tableV1_case_mix.csv", idx=True)
display(cmix)

# ---- freeze development models, apply to eICU --------------------------------
spec, frozen = freeze_models(dev)
vc = val                                   # already complete for MCV and RDW
y = vc.death_inhosp.values
preds = {m: predict_frozen(vc, m, spec, frozen) for m in VAL_MODELS}

rows = []
for m, p in preds.items():
    txt, _ = val_metrics(y, p)
    rows.append({"Model": m, **txt})
perf_v = pd.DataFrame(rows)
vsave(perf_v, "tableV2_frozen_model_performance.csv")
display(perf_v)

# ---- recalibration (NEW) -------------------------------------------------------
recal_perf, recal_eq, versions = recalibration_analysis(y, preds, vc.hospitalid.values)
vsave(recal_perf, "tableV2b_recalibrated_performance.csv")
vsave(recal_eq, "tableV2c_recalibration_equations.csv")
display(recal_perf)
display(recal_eq)

# key comparison: continuous vs Bessman in eICU (paired, frozen models)
comp = []
for a, b in [("Bessman (classic cut-offs)", "Additive splines MCV + RDW"),
             ("Covariates only", "Bessman (classic cut-offs)"),
             ("Covariates only", "Additive splines MCV + RDW"),
             ("Spline RDW only", "Additive splines MCV + RDW"),
             ("Additive splines MCV + RDW", "Tensor surface MCV x RDW")]:
    dm, lo, hi, pb = boot_delta_auc(y, preds[a], preds[b], N_BOOT_VAL)
    ll, llo, lhi, dev_gain = boot_delta_logloss(y, preds[a], preds[b])
    # log-loss after logistic recalibration: compares models once miscalibration is removed
    pa = versions[a]["Logistic-recalibrated (CV by hospital)"]
    pb_ = versions[b]["Logistic-recalibrated (CV by hospital)"]
    llr, llrlo, llrhi, _ = boot_delta_logloss(y, pa, pb_)
    comp.append([f"{b}  vs  {a}", dm, lo, hi, pb, ll, llo, lhi, dev_gain, llr, llrlo, llrhi])
comp = pd.DataFrame(comp, columns=["Comparison (second vs first)", "delta_AUROC", "CI_low", "CI_high",
                                   "p_boot", "delta_logloss (+ = better)", "LL CI low", "LL CI high",
                                   "Deviance gain", "delta_logloss recalibrated (+ = better)",
                                   "LLr CI low", "LLr CI high"])
vsave(comp, "tableV3_paired_comparisons.csv")
display(comp.round(4))

calibration_figure3(y, versions, ["Bessman (classic cut-offs)", "Additive splines MCV + RDW"],
                    VOUT, "figV1_calibration_eicu",
                    "eICU external validation: in-hospital mortality (models frozen from Symile-MIMIC)")
display(Image(os.path.join(VOUT, "figV1_calibration_eicu.png"), width=1100))

# ---- hospital heterogeneity --------------------------------------------------
meta, per_hosp = hospital_meta(vc, preds, VOUT)
vsave(meta, "tableV4_hospital_random_effects.csv")
vsave(per_hosp, "tableV4b_per_hospital_auroc.csv")
display(meta.round(3))
display(Image(os.path.join(VOUT, "figV2_hospital_auroc.png"), width=900))

# ---- RDW analyser harmonisation (sensitivity) -------------------------------
vq = rdw_quantile_map(vc, dev)
yq = vq.death_inhosp.values
rows = []
for m in VAL_MODELS:
    txt, _ = val_metrics(yq, predict_frozen(vq, m, spec, frozen))
    rows.append({"Model": m, "RDW": "within-hospital quantile-mapped", **txt})
perf_q = pd.DataFrame(rows)
dm, lo, hi, pb = boot_delta_auc(yq, predict_frozen(vq, "Bessman (classic cut-offs)", spec, frozen),
                                predict_frozen(vq, "Additive splines MCV + RDW", spec, frozen), N_BOOT_VAL)
perf_q.loc[len(perf_q)] = {"Model": "delta AUROC splines vs Bessman", "RDW": "quantile-mapped",
                           "AUROC": f"{dm:.4f} ({lo:.4f}-{hi:.4f}), p={pb:.3f}"}
vsave(perf_q, "tableV5_rdw_harmonised_sensitivity.csv")
display(perf_q)

# ---- replication of associations + PAF --------------------------------------
rep = replicate_bessman(dev, val)
vsave(rep, "tableV6_bessman_or_paf_replication.csv")
display(rep)

# ---- REVISION: harmonised-covariate sensitivity (calibration transport) ----------
perf_h, comp_h, preds_h = harmonised_sensitivity(dev, vc)
recal_perf_h, recal_eq_h, _ = recalibration_analysis(y, preds_h, vc.hospitalid.values)
vsave(perf_h, "tableV2d_harmonised_covariates_performance.csv")
vsave(comp_h, "tableV3b_harmonised_covariates_comparisons.csv")
vsave(recal_eq_h, "tableV2e_harmonised_covariates_recalibration_equations.csv")
print("Harmonised covariates: frozen models refitted on development data without", HARMONISE_DROP)
display(perf_h)
display(comp_h.round(4))
display(recal_eq_h)

# ---- REVISION: selection (complete-CBC) IPW sensitivity -----------------------
w_sel, w_diag = selection_weights(val_all)
assert len(w_sel) == len(vc), "IPW weights not aligned with the analytic cohort"
ipw_or, ipw_auc = ipw_sensitivity(vc, w_sel, preds)
vsave(pd.DataFrame([w_diag]), "tableV10a_ipw_weight_diagnostics.csv")
vsave(ipw_or, "tableV10b_ipw_bessman_or.csv")
vsave(ipw_auc, "tableV10c_ipw_frozen_auroc.csv")
display(pd.DataFrame([w_diag]))
display(ipw_or)
display(ipw_auc.round(3))

# ---- Aim 2: marrow screen in eICU -------------------------------------------
acc_v, auc_v, dauc_v, prev_v = marrow_validation(dev, cm_flags, cm_key, DIAG_PATH,
                                                 val, val_flags, val_key, val_diag, val_kw, VOUT)
vsave(prev_v, "tableV7_marrow_reference_prevalence.csv")
vsave(acc_v.drop(columns="_raw"), "tableV7b_marrow_screen_accuracy_eicu.csv")
vsave(auc_v, "tableV8_frozen_cbc_auroc_eicu.csv")
vsave(dauc_v, "tableV8b_frozen_cbc_delta_auroc_eicu.csv")
display(prev_v)
display(acc_v[acc_v["Reference standard"].str.startswith("Marrow disorder")].drop(columns="_raw"))
display(auc_v.round(3))
display(dauc_v.round(4))
display(Image(os.path.join(VOUT, "figV3_roc_marrow_eicu.png"), width=500))

# ---- denominator audit: every eICU table must use the same n -------------------
rep_e = rep[(rep.Cohort == "eICU") & (rep["n (%)"] != "")]
n_rep = int(rep_e["n (%)"].str.split().str[0].astype(int).sum()) + \
        int((val.bessman == BESSMAN_REF).sum())
audit = pd.DataFrame({
    "Table": ["V0 flow (analytic row)", "V1 case mix", "V2-V5 model performance", "V6 Bessman ORs / PAF",
              "V7b marrow screen accuracy", "V8 frozen CBC AUROC"],
    "eICU n": [int(val_flow.iloc[-1].Patients), int(cmix.loc["n"].iloc[1]), len(vc), n_rep,
               int(acc_v.loc[acc_v.Population == "All anaemic inpatients", "n"].iloc[0]),
               int(auc_v.n.iloc[0])]})
audit["Matches analytic cohort"] = np.where(audit["eICU n"] == N_ANALYTIC, "yes", "NO")
vsave(audit, "tableV9_denominator_audit.csv")
display(audit)
assert (audit["eICU n"] == N_ANALYTIC).all(), \
    "Denominator mismatch - check the table flagged NO"

# ---- zip (aggregate results only - no patient-level data) --------------------
with zipfile.ZipFile("external_validation_results_v2.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(VOUT):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), VOUT))
print("Saved external_validation_results_v2.zip (aggregate tables and figures only)")
try:
    from google.colab import files
    files.download("external_validation_results_v2.zip")
except ImportError:
    pass
