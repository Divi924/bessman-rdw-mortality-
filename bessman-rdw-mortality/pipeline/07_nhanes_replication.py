# -----------------------------------------------------------------------------
# Stage 07: NHANES replication, unweighted (Tables 23-24, Fig 17)
# Source: notebooks/Final_run_with_all_corrections.ipynb
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# ---------------------------------------------------------------- run
nhd = load_nhanes()
print(f"NHANES anaemic adults: n={len(nhd)} | deaths all={nhd.event_all.sum()} | "
      f"5 y={nhd.event_5y.sum()} | median follow-up {nhd.PERMTH_EXM.median():.0f} months")
nh_cov_rules = nh_set_covariate_rules(nhd)          # REVISION: fixed once, used by every model
print("Sparse-covariate rules (decided once on the full cohort):", NH_COV_RULES)
display(nh_cov_rules)
nh_base = nh_baseline(nhd)
nh_hr = nh_bessman_hr(nhd)
nh_models, nh_tests = nh_surface_models(nhd)
nh_cvres = nh_cv(nhd)
nh_spline_plot(nhd, NH_OUT)
nh_pafs = nh_paf(nhd)
nh_ph = nh_ph_check(nhd)
for tab, name in [(nh_cov_rules, "table23_0_nhanes_sparse_covariate_rules.csv"),
                  (nh_base, "table23_nhanes_bessman_groups.csv"), (nh_hr, "table23b_nhanes_bessman_hr.csv"),
                  (nh_pafs, "table23c_nhanes_attributable_fraction.csv"),
                  (nh_ph, "table23e_nhanes_ph_test.csv"),
                  (nh_models, "table24_nhanes_model_comparison.csv"), (nh_tests, "table24b_nhanes_lr_tests.csv"),
                  (nh_cvres, "table24c_nhanes_cv_comparison.csv")]:
    tab.to_csv(os.path.join(NH_OUT, name), index=False)
    display(tab.round(4))

display(Image(os.path.join(NH_OUT, "fig17_nhanes_splines.png"), width=900))
with zipfile.ZipFile("nhanes_replication.zip", "w") as z:
    for f in glob.glob(os.path.join(NH_OUT, "**", "*"), recursive=True):
        if os.path.isfile(f):
            z.write(f, os.path.relpath(f, NH_OUT))
try:
    from google.colab import files
    files.download("nhanes_replication.zip")
except ImportError:
    print("Saved nhanes_replication.zip")
