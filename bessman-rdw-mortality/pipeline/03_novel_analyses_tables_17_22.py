# -----------------------------------------------------------------------------
# Stage 03: risk surface, thresholds, standardised PAF, anaemia coding, marrow screen (Tables 17-22, Figs 12-16)
# Source: notebooks/Final_run_with_all_corrections.ipynb (cell N2)
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# CELL N2: NEW ANALYSES - RUN (development cohort, Symile-MIMIC)
# Run AFTER the setup cell (df, cm_flags, cm_key, DIAG_PATH, OUTDIR) and CELL N1
# (definitions). Produces the Aim 1 / 1b / 2 tables and Figures 12-16.
#   Aim 1   MCV x RDW risk surface, nested model tests, data-driven thresholds
#   Aim 1b  Normocytic-heterogeneous anaemia: standardised attributable fraction and
#           how the anaemia was coded at discharge
#   Aim 2   Red-cell morphology as a screen for a coded marrow disorder
# Outputs: results/new_analyses/ (tables 17-22, figures 12-16) and new_analyses_results.zip
# Runtime: ~20-40 min, mostly the threshold bootstrap and marrow AUROC bootstraps.
# For a quick look set QUICK = True (fewer bootstrap replicates; do NOT report those CIs).
# =============================================================================
import time
import zipfile

QUICK = False
NB_THRESH = 20 if QUICK else 100        # bootstrap replicates, cut-point stability
NB_PAF = 50 if QUICK else 200           # bootstrap replicates, attributable fraction
NB_AUC = 200 if QUICK else 1000         # bootstrap replicates, marrow AUROC deltas
WORKUP_PATH = "anaemia_workup.csv"      # optional (haematinic tests); skipped if not uploaded

NOUT = os.path.join(OUTDIR, "new_analyses")
os.makedirs(NOUT, exist_ok=True)
nsave = lambda d, n, idx=False: d.to_csv(os.path.join(NOUT, n), index=idx)
_t0 = time.time()
_tick = lambda msg: print(f"[{(time.time() - _t0) / 60:5.1f} min] {msg}")

d_surf, _, _ = surface_data(df)
print(f"Development cohort: n={len(df)} | with MCV and RDW: n={len(d_surf)} | "
      f"in-hospital deaths={int(d_surf.death_inhosp.sum())} | 1-year deaths={int(d_surf.event_1y.sum())}")

# ---- Aim 1: risk surface and nested model comparisons -------------------------
surf_models, surf_tests = surface_models(df)
nsave(surf_models, "table17_surface_model_comparison.csv")
nsave(surf_tests, "table17b_surface_lr_tests.csv")
display(surf_models.round(2))
display(surf_tests.round(4))
_tick("surface models done")

surf_grid = surface_plot(df, NOUT)
nsave(surf_grid, "table17c_surface_grid_hr_or.csv")
display(Image(os.path.join(NOUT, "fig12_mcv_rdw_risk_surface.png"), width=900))
_tick("risk surface figure done")

# ---- Aim 1: data-driven thresholds vs classic Bessman cut-offs ----------------
cuts, cut_cv, fold_cuts, boot_cuts = threshold_analysis(df, NOUT, n_boot=NB_THRESH)
nsave(cuts, "table18_thresholds_classic_vs_data_driven.csv")
nsave(cut_cv, "table18b_thresholds_cross_validation.csv")
nsave(fold_cuts, "table18c_thresholds_by_fold.csv", idx=True)
nsave(boot_cuts, "table18d_thresholds_bootstrap_draws.csv")
display(cuts)
display(cut_cv.round(4))
display(fold_cuts)
display(Image(os.path.join(NOUT, "fig13_threshold_profiles.png"), width=900))
_tick("threshold analysis done")

# ---- Aim 1b: attributable burden (STANDARDISED PAF, revised) -------------------
paf_tab = attributable_burden(df, NOUT, n_boot=NB_PAF)
nsave(paf_tab, "table19_attributable_fraction_standardised.csv")
display(paf_tab)
display(Image(os.path.join(NOUT, "fig14_attributable_fraction.png"), width=700))
_tick("attributable fraction done")

# ---- Aim 1b: how was the anaemia coded at discharge? ---------------------------
code_tab, code_tests, workup, coding_flags = anaemia_coding(
    df, cm_key, DIAG_PATH, workup_path=WORKUP_PATH if os.path.exists(WORKUP_PATH) else None)
nsave(code_tab, "table20_anaemia_coding_by_bessman.csv", idx=True)
nsave(code_tests, "table20b_anaemia_coding_tests.csv")
display(code_tab)
display(code_tests)
if workup is not None:
    nsave(workup, "table20c_haematinic_workup_by_bessman.csv", idx=True)
    display(workup)
else:
    print(f"({WORKUP_PATH} not uploaded - haematinic work-up table skipped)")
_tick("anaemia coding done")

# ---- Aim 2: morphology as a screen for a coded marrow disorder -----------------
dM = marrow_screen_data(df, cm_flags, cm_key, DIAG_PATH)
print(f"Marrow-screen cohort (complete CBC): n={len(dM)} | marrow ICD cases={int(dM.marrow_icd.sum())} "
      f"({100 * dM.marrow_icd.mean():.1f}%) | marrow-failure-like={int(dM.marrow_like.sum())}")
acc = marrow_screen(dM)
nsave(acc.drop(columns="_raw", errors="ignore"), "table21_marrow_screen_accuracy.csv")
display(acc[acc["Reference standard"].str.startswith("Marrow disorder")].drop(columns="_raw", errors="ignore"))
marrow_forest(acc, NOUT)
display(Image(os.path.join(NOUT, "fig15_marrow_screen_accuracy.png"), width=800))

auc_tabs, dauc_tabs = [], []
for ref in ["marrow_icd", "marrow_like"]:
    if dM[ref].sum() < 10:
        print(f"{ref}: fewer than 10 cases - AUROC models skipped")
        continue
    perf_m, delta_m = marrow_auc(dM, NOUT, ref=ref, n_boot=NB_AUC)
    if "Reference" not in perf_m:
        perf_m.insert(0, "Reference", ref)
    auc_tabs.append(perf_m)
    dauc_tabs.append(delta_m)
    display(Image(os.path.join(NOUT, f"fig16_roc_marrow_{ref}.png"), width=500))
if auc_tabs:
    auc_m, dauc_m = pd.concat(auc_tabs, ignore_index=True), pd.concat(dauc_tabs, ignore_index=True)
    nsave(auc_m, "table22_marrow_cbc_auroc_cv.csv")
    nsave(dauc_m, "table22b_marrow_cbc_delta_auroc.csv")
    display(auc_m.round(3))
    display(dauc_m.round(4))
_tick("marrow screen done")

# ---- zip (aggregate results only - no patient-level data) ----------------------
with zipfile.ZipFile("new_analyses_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(NOUT):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), NOUT))
print("Saved new_analyses_results.zip")
try:
    from google.colab import files
    files.download("new_analyses_results.zip")
except ImportError:
    pass
