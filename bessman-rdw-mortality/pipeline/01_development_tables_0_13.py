# -----------------------------------------------------------------------------
# Stage 01: development analyses, Tables 0-13 and Figures 1-9 (Symile-MIMIC)
# Source: notebooks/SYMILE_Bessman_MCV_3_MODEL_final.ipynb (combined corrected cell)
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
save(flow, "table0_cohort_flow.csv")
display(flow)


t1 = table1(df)
save(t1, "table1_baseline_by_mcv.csv")
display(t1)


xt = pd.crosstab(df.MCV_class, df.pattern, margins=True)
xt.to_csv(os.path.join(OUTDIR, "table2_mcv_by_cytopenia_pattern.csv"))
mort = df.pivot_table(index="MCV_class", columns="pattern", values="death_inhosp",
                      aggfunc=["mean", "count"], observed=False)
mort.to_csv(os.path.join(OUTDIR, "table2b_inhosp_mortality_by_group.csv"))
display(xt)
display((mort["mean"] * 100).round(1))


lr = km_plots(df, OUTDIR)
lr.to_csv(os.path.join(OUTDIR, "table3_logrank.csv"))
display(lr)
display(Image(os.path.join(OUTDIR, "fig1_kaplan_meier.png"), width=1000))


lg = logistic_models(df)
save(lg, "table4_logistic_inhospital.csv")
display(lg)


cy_desc, cy_models = cytopenia_definition_check(df)
save(cy_desc, "table4b_cytopenia_groups.csv")
save(cy_models, "table4c_cytopenia_definition_check.csv")
display(cy_desc)
display(cy_models)


cx, ph = cox_models(df)
save(cx, "table5_cox_1year.csv")
save(ph, "table5b_ph_assumption.csv")
display(cx)
display(ph.round(3))
ts_mcv = time_split_cox(df, lambda d: regression_design(d, adjusted=True), EXPOSURES)
save(ts_mcv, "table5c_time_split_hr_mcv.csv")
display(ts_mcv)


perf, deltas = ml_classification(df, OUTDIR)
save(perf, "table6_ml_inhospital_performance.csv")
save(deltas, "table6b_delta_auroc_mcv.csv")
display(perf.round(3))
display(deltas.round(4))
display(Image(os.path.join(OUTDIR, "fig2_calibration.png"), width=450))


surv = survival_ml(df)
save(surv, "table7_survival_ml_1year.csv")
display(surv.round(3))


sh = shap_analysis(df, OUTDIR)
sh.to_csv(os.path.join(OUTDIR, "table8_shap_by_mcv_class.csv"))
display(sh.head(15).round(4))
for f in ["fig3_shap_summary.png", "fig4_shap_mcv_dependence.png", "fig5_shap_by_mcv_class.png"]:
    display(Image(os.path.join(OUTDIR, f), width=650))


bc, br = bessman_analysis(df, OUTDIR)
bc.to_csv(os.path.join(OUTDIR, "table9_bessman_groups.csv"))
save(br, "table9b_bessman_models.csv")
display(bc)
display(br)
display(Image(os.path.join(OUTDIR, "fig6_km_bessman.png"), width=700))


bx_tab, bx_tests = bessman_cytopenia(df)
bx_tab.to_csv(os.path.join(OUTDIR, "table9c_bessman_by_cytopenia.csv"))
save(bx_tests, "table9d_bessman_cytopenia_tests.csv")
display(bx_tab)
display(bx_tests.round(4))


bsens = bessman_sensitivity(df)
save(bsens, "table9e_bessman_sensitivity.csv")
display(bsens)


brdw, bnear = rdw_cutoff_sensitivity(df)
save(brdw, "table9f_bessman_rdw_cutoffs.csv")
save(bnear, "table9g_macro_homog_near_cutoff.csv")
display(bnear)
display(brdw)
forest_bessman(bsens, brdw, OUTDIR)
display(Image(os.path.join(OUTDIR, "fig9_forest_bessman_sensitivity.png"), width=700))


bes_dummies = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
def _bes_design(d):
    E = pd.DataFrame({b: (d.bessman == b).astype(float) for b in bes_dummies}, index=d.index)
    return pd.concat([E, covariate_block(d)], axis=1)
dB = df[df.bessman.notna()]
ts_bes = time_split_cox(dB, _bes_design, bes_dummies)
save(ts_bes, "table9h_time_split_hr_bessman.csv")
display(ts_bes)


sp = spline_analysis(df, OUTDIR)
save(sp, "table10_spline_tests.csv")
display(sp.round(4))
display(Image(os.path.join(OUTDIR, "fig7_restricted_cubic_splines.png"), width=1100))


iv_perf, iv_delta, iv_nri, iv_dca = incremental_value(df, OUTDIR)
save(iv_perf, "table11_incremental_performance.csv")
save(iv_delta, "table11b_incremental_delta_auroc.csv")
save(iv_nri, "table11c_nri_idi.csv")
save(iv_dca, "table11d_decision_curve_net_benefit.csv")
display(iv_perf.round(4))
display(iv_delta.round(4))
display(iv_nri.round(4))
display(Image(os.path.join(OUTDIR, "fig8_decision_curve.png"), width=650))


sens = sensitivity_analyses(df, m=20)
save(sens, "table12_sensitivity_analyses.csv")
display(sens)


cm_flags, cm_codes, cm_key = build_comorbidities(df, diag_path=DIAG_PATH, dict_path=DICT_PATH)
save(cm_flags, "comorbidity_flags_per_patient.csv")
save(cm_codes, "tableS_icd_codes_used.csv")
cm_prev = comorbidity_prevalence(df, cm_flags, cm_key)
save(cm_prev["MCV_class"], "table12b_comorbidity_prevalence_mcv.csv")
save(cm_prev["bessman"], "table12b2_comorbidity_prevalence_bessman.csv")
cm_res = comorbidity_adjusted(df, cm_flags, cm_key)
save(cm_res, "table12c_comorbidity_adjusted.csv")
display(cm_prev["MCV_class"])
display(cm_prev["bessman"])
display(cm_res)
display(cm_codes.groupby("flag").head(5))


# Check the marrow-failure split: true aplastic anaemia should now be a small group,
# separate from coded (mostly chemotherapy/drug-induced) pancytopenia.
display(cm_flags[["aplastic_anaemia", "other_marrow_failure", "pancytopenia_coded", "mds"]].sum()
        .rename("patients"))
display(cm_codes[cm_codes.flag.isin(["aplastic_anaemia", "other_marrow_failure",
                                     "pancytopenia_coded"])])


ov_long, ov_wide = optimism_correction(df, n_boot=200)
save(ov_long, "table13_internal_validation_long.csv")
# saved after the .632+ fix in the next cell


# .632+ is designed for error rates; with near-perfect apparent fit (XGBoost apparent
# AUROC ~0.96) it is pulled toward the apparent value and overstates performance.
# Blank it for XGBoost; report cross-validated and out-of-bag estimates instead.
ov_long.loc[ov_long.Model == "XGBoost", "Bootstrap_632plus"] = np.nan
rows = np.where(ov_wide.index.get_level_values("Model") == "XGBoost")[0]
cols = np.where(ov_wide.columns.get_level_values(1) == "Bootstrap_632plus")[0]
ov_wide.iloc[rows, cols] = np.nan

save(ov_long, "table13_internal_validation_long.csv")
ov_wide.to_csv(os.path.join(OUTDIR, "table13b_internal_validation_wide.csv"))
with open(os.path.join(OUTDIR, "table13_footnote.txt"), "w") as f:
    f.write("Harrell optimism correction and the .632+ bootstrap are not reported for "
            "XGBoost: tree ensembles memorise duplicated bootstrap rows (apparent AUROC "
            "~0.96 vs ~0.78 cross-validated), which makes both estimators optimistic. "
            "Cross-validated and out-of-bag bootstrap estimates are reported instead. "
            "Logistic models: 'Logistic regression' = fixed C=0.5; 'tuned L2' = penalty "
            "chosen by inner 5-fold CV on log-loss (used for Tables 6/11, Figs 2/8).\n")
display(ov_wide.round(3))
