# -----------------------------------------------------------------------------
# Stage 06: export frozen model coefficients, imputation values and spline knots (Additional file 1, Table S18)
# Source: written for the revision
# Re-freezes the models on the complete-CBC development cohort if stage 04 was not run.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
if 'frozen' not in globals():
    dev, _ = complete_cbc(df)
    spec, frozen = freeze_models(dev)
# Writes the frozen development-model coefficients, imputation values and knots for Additional file 1, Table S18.
import os, numpy as np, pandas as pd
os.makedirs("results", exist_ok=True)

coef = pd.DataFrame([{"Model": name, "Term": col, "Coefficient (log-odds)": round(float(b), 6)}
                     for name, m in frozen.items() for col, b in zip(m["cols"], m["beta"])])
coef.to_csv("results/tableS18c_frozen_coefficients.csv", index=False)

med = pd.DataFrame({"Covariate": list(spec["med"]),
                    "Imputation value (log scale for log_ terms)": [round(v, 6) for v in spec["med"].values()],
                    "Back-transformed": [round(float(np.exp(v)), 4) if k.startswith("log_") else round(v, 4)
                                         for k, v in spec["med"].items()]})
med.to_csv("results/tableS18d_imputation_values_exact.csv", index=False)

knots = pd.DataFrame({"Variable": ["MCV", "RDW"],
                      "Knots (5th, 35th, 65th, 95th percentiles)": [", ".join(f"{x:.3f}" for x in spec["mk"]),
                                                                     ", ".join(f"{x:.3f}" for x in spec["rk"])]})
knots.to_csv("results/tableS18e_knots_exact.csv", index=False)

display(coef.pivot(index="Term", columns="Model", values="Coefficient (log-odds)"))
display(med); display(knots)
