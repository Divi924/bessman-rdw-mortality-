# -----------------------------------------------------------------------------
# Stage 08: NHANES survey-weighted models (Tables 23b_w-24b_w, Fig 17w)
# Source: notebooks/Final_run_with_all_corrections.ipynb
# Needs stage 07 in the same run.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
nhw = nhd[nhd.wt_pooled.notna() & (nhd.wt_pooled > 0) & nhd.strata.notna() & nhd.psu.notna()].reset_index(drop=True)
print(f"Weighted analysis set: n={len(nhw)} (dropped {len(nhd) - len(nhw)} with missing/zero design variables); "
      f"weighted population = {nhw.wt_pooled.sum() / 1e6:.1f} million anaemic US adults")
nh_check = _self_check(nhw)
nh_check.to_csv(os.path.join(NH_OUT, "table23_check_weighted_cox_self_check.csv"), index=False)

nh_hr_w = nh_bessman_hr_w(nhw)
nh_wald_w = nh_surface_wald_w(nhw)
nh_paf_wt = nh_paf_w(nhw)
nh_spline_plot_w(nhw, NH_OUT)

# side-by-side: unweighted (Table 23b) vs weighted HRs
cmp = nh_hr.merge(nh_hr_w[["Outcome", "Model", f"Group (ref: {BESSMAN_REF})", "Weighted %",
                           "Weighted HR (95% CI)", "p (design-based)"]],
                  on=["Outcome", "Model", f"Group (ref: {BESSMAN_REF})"])
cmp = cmp.rename(columns={"HR (95% CI)": "Unweighted HR (95% CI)", "p": "p (model-based)"})

for tab, name in [(nh_hr_w, "table23b_w_nhanes_bessman_hr_weighted.csv"),
                  (nh_paf_wt, "table23c_w_nhanes_paf_weighted.csv"),
                  (nh_wald_w, "table24b_w_nhanes_wald_tests_weighted.csv"),
                  (cmp, "table23d_nhanes_hr_weighted_vs_unweighted.csv")]:
    tab.to_csv(os.path.join(NH_OUT, name), index=False)
    display(tab.round(4))
display(Image(os.path.join(NH_OUT, "fig17w_nhanes_splines_weighted.png"), width=900))

with zipfile.ZipFile("nhanes_weighted.zip", "w") as z:
    for f in glob.glob(os.path.join(NH_OUT, "**", "*"), recursive=True):
        if os.path.isfile(f):
            z.write(f, os.path.relpath(f, NH_OUT))
try:
    from google.colab import files
    files.download("nhanes_weighted.zip")
except ImportError:
    print("Saved nhanes_weighted.zip")
