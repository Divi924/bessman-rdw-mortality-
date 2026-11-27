# -----------------------------------------------------------------------------
# Stage 00: build the development cohort (df) and ICD comorbidity flags (cm_flags)
# Source: notebooks/Final_run_with_all_corrections.ipynb
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
df, flow = build_cohort(INPUT_PATH)
display(flow)

cm_flags, cm_codes, cm_key = build_comorbidities(df, diag_path=DIAG_PATH, dict_path=DICT_PATH)
print("Setup done:", len(df), "patients |", cm_key, "flags ready")
