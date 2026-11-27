# Frozen model specification

These files hold the five in-hospital mortality models fitted once in the development cohort (Symile-MIMIC) and applied unchanged in eICU-CRD (manuscript Additional file 1, Table S18). They contain aggregate parameters only, with no patient data.

| File | Content |
|---|---|
| `frozen_model_coefficients.csv` | Logistic coefficients (log-odds) for each term and model; a blank means the term is not in that model |
| `spline_knots.csv` | Restricted cubic spline knots for MCV and RDW (5th, 35th, 65th and 95th development percentiles) |
| `imputation_values.csv` | Development medians used to fill missing covariates (log scale for `log_` terms) |
| `predict_frozen_models.py` | Stand-alone predictor that needs only numpy and pandas: `python predict_frozen_models.py` runs a worked example |

To apply the models, build the terms exactly as in `predict_frozen_models.py`. Only the full linear predictor is interpretable. The individual spline and tensor-product coefficients are large and alternate in sign because the terms are collinear. The creatinine-missing coefficient (about −18) reflects quasi-complete separation in development: very few patients lacked creatinine and none of them died.

Stage `pipeline/06_export_frozen_model_coefficients.py` regenerates these values from the data.
