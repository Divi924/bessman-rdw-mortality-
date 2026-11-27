"""Apply the frozen development models to new data (external validation or local recalibration).

Needs only numpy and pandas, plus the three files in this folder:
  frozen_model_coefficients.csv, imputation_values.csv, spline_knots.csv

Input: a DataFrame with one row per patient and the columns
  age (years), female (0/1), emergency (0/1), Hemoglobin (g/dL), MCV (fL), RDW (RDW-CV, %),
  Platelets (x10^9/L), WBC (x10^9/L), Creatinine (mg/dL), Bilirubin (mg/dL), Albumin (g/dL), INR
Creatinine, Bilirubin, Albumin and INR may be missing (NaN). Hb, MCV and RDW must be present.
The cytopenia pattern uses platelets < 150 and WBC < 4.0: isolated anaemia (neither),
bicytopenia (one) or pancytopenia (both). Anaemia is defined by WHO criteria (Hb < 12 g/dL in
women and < 13 g/dL in men). The models were developed in anaemic adults only.

Output: predicted probability of in-hospital death for each model.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Covariates only", "Bessman (classic cut-offs)", "Additive splines MCV + RDW",
          "Spline RDW only", "Tensor surface MCV x RDW"]
BESSMAN = ["Microcytic-homogeneous", "Microcytic-heterogeneous", "Normocytic-heterogeneous",
           "Macrocytic-homogeneous", "Macrocytic-heterogeneous"]      # reference: Normocytic-homogeneous


def rcs_basis(x, t):
    """Harrell restricted cubic spline: linear term + 2 nonlinear terms (4 knots)."""
    x = np.asarray(x, float); t = np.asarray(t, float)
    p3 = lambda u: np.clip(u, 0, None) ** 3
    cols = [x]
    for j in range(2):
        cols.append((p3(x - t[j]) - p3(x - t[2]) * (t[3] - t[j]) / (t[3] - t[2])
                     + p3(x - t[3]) * (t[2] - t[j]) / (t[3] - t[2])) / (t[3] - t[0]) ** 2)
    return np.column_stack(cols)


def load_spec(folder=HERE):
    coef = pd.read_csv(os.path.join(folder, "frozen_model_coefficients.csv"), index_col="Term")
    med = pd.read_csv(os.path.join(folder, "imputation_values.csv")).set_index("Covariate")["Value (model scale)"]
    k = pd.read_csv(os.path.join(folder, "spline_knots.csv")).set_index("Variable")
    knots = {v: [float(x) for x in k.loc[v, "Knots"].split(";")] for v in ("MCV", "RDW")}
    return coef, med, knots


def design(d, med, knots):
    d = d.copy()
    X = pd.DataFrame(index=d.index)
    X["const"] = 1.0
    X["age10"] = d.age / 10
    X["Female"] = d.female.astype(float)
    X["Emergency"] = d.emergency.astype(float)
    n_low = (d.Platelets < 150).astype(int) + (d.WBC < 4.0).astype(int)
    X["Bicytopenia"] = (n_low == 1).astype(float)
    X["Pancytopenia"] = (n_low == 2).astype(float)
    X["Hemoglobin"] = d.Hemoglobin.astype(float)
    for c, logged in [("Creatinine", True), ("Bilirubin", True), ("Albumin", False), ("INR", True)]:
        name = f"log_{c}" if logged else c
        v = np.log(d[c].clip(lower=0.01)) if logged else d[c].astype(float)
        X[f"{name}_missing"] = v.isna().astype(float)
        X[name] = v.fillna(med[name])
    band = np.where(d.MCV < 80, "Microcytic", np.where(d.MCV > 100, "Macrocytic", "Normocytic"))
    cell = pd.Series(band, index=d.index) + "-" + np.where(d.RDW > 14.5, "heterogeneous", "homogeneous")
    for b in BESSMAN:
        X[b] = (cell == b).astype(float)
    Bm, Br = rcs_basis(d.MCV, knots["MCV"]), rcs_basis(d.RDW, knots["RDW"])
    for i in range(3):
        X[f"MCV_s{i}"] = Bm[:, i]
        X[f"RDW_s{i}"] = Br[:, i]
    for i in range(3):
        for j in range(3):
            X[f"MCVxRDW_{i}{j}"] = Bm[:, i] * Br[:, j]
    return X


def predict(d, folder=HERE):
    coef, med, knots = load_spec(folder)
    X = design(d, med, knots)
    out = pd.DataFrame(index=d.index)
    for m in MODELS:
        b = coef[m].dropna()
        out[m] = 1 / (1 + np.exp(-(X[b.index].values @ b.values)))
    return out


if __name__ == "__main__":
    demo = pd.DataFrame({"age": [71, 71, 71], "female": [0, 0, 0], "emergency": [1, 1, 1],
                         "Hemoglobin": [10.5] * 3, "MCV": [92, 92, 104], "RDW": [13.2, 16.6, 17.5],
                         "Platelets": [212] * 3, "WBC": [9.6] * 3, "Creatinine": [1.1] * 3,
                         "Bilirubin": [0.5] * 3, "Albumin": [3.4] * 3, "INR": [1.2] * 3})
    print(predict(demo).round(3).to_string())
