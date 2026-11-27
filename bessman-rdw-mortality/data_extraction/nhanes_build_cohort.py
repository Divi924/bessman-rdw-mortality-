# -----------------------------------------------------------------------------
# NHANES 2005-2018 anaemic adult cohort with public-use linked mortality (to 31 Dec 2019)
# Source: notebooks/Symile_bessman_MCV_external_validation_NHANES.ipynb (cell 10)
# Downloads public CDC files; writes nhanes_anaemia_cohort.csv.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# NHANES 2005-2018 anaemia cohort with linked mortality (public-use LMF, follow-up to 31 Dec 2019)
# Run in Google Colab (needs internet). Output: nhanes_anaemia_cohort.csv
#   Files per cycle: DEMO (demographics + survey design), CBC (blood count), BIOPRO (chemistry)
#   Mortality:       NHANES_<cycle>_MORT_2019_PUBLIC.dat from the CDC FTP site
# =============================================================================
import os
import numpy as np
import pandas as pd

NHANES_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start}/DataFiles/{name}.xpt"
MORT_URL = ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
            "NHANES_{start}_{end}_MORT_2019_PUBLIC.dat")
CACHE = "nhanes_raw"
os.makedirs(CACHE, exist_ok=True)

# 2005-2006 (suffix D) ... 2017-2018 (suffix J): same file names and variable names.
CYCLES = {2005: "D", 2007: "E", 2009: "F", 2011: "G", 2013: "H", 2015: "I", 2017: "J"}

DEMO_VARS = {"SEQN": "SEQN", "RIAGENDR": "sex_code", "RIDAGEYR": "age", "RIDEXPRG": "pregnant",
             "WTMEC2YR": "wt_mec2yr", "SDMVPSU": "psu", "SDMVSTRA": "strata"}
CBC_VARS = {"LBXHGB": "Hemoglobin", "LBXMCVSI": "MCV", "LBXRDW": "RDW",
            "LBXPLTSI": "Platelets", "LBXWBCSI": "WBC", "LBXHCT": "Hematocrit"}
BIO_VARS = {"LBXSAL": "Albumin", "LBXSTB": "Bilirubin", "LBXSCR": "Creatinine",
            "LBXSBU": "BUN", "LBXSATSI": "ALT", "LBXSASSI": "AST"}

# Public-use LMF layout for continuous NHANES (from CDC's R_ReadInProgramAllSurveys.R)
MORT_COLS = [("SEQN", 0, 6), ("ELIGSTAT", 14, 15), ("MORTSTAT", 15, 16),
             ("UCOD_LEADING", 16, 19), ("DIABETES", 19, 20), ("HYPERTEN", 20, 21),
             ("PERMTH_INT", 42, 45), ("PERMTH_EXM", 45, 48)]


def _get(url, fname):
    """Download once into the cache folder, then read from disk."""
    path = os.path.join(CACHE, fname)
    if not os.path.exists(path):
        import urllib.request
        urllib.request.urlretrieve(url, path)
    return path


def read_xpt(start, name, keep):
    p = _get(NHANES_URL.format(start=start, name=name), f"{name}.xpt")
    d = pd.read_sas(p, format="xport", encoding="latin-1")
    missing = [v for v in keep if v not in d.columns]
    if missing:
        print(f"  {name}: variables not found {missing}")
    return d[[v for v in keep if v in d.columns]].rename(columns=keep)


def read_mort(start):
    p = _get(MORT_URL.format(start=start, end=start + 1), f"MORT_{start}.dat")
    m = pd.read_fwf(p, colspecs=[(a, b) for _, a, b in MORT_COLS],
                    names=[n for n, _, _ in MORT_COLS], na_values=["."], dtype=str)
    return m.apply(pd.to_numeric, errors="coerce")


def build_nhanes():
    parts = []
    for start, suf in CYCLES.items():
        print(f"Cycle {start}-{start + 1} ({suf})")
        demo = read_xpt(start, f"DEMO_{suf}", DEMO_VARS)
        cbc = read_xpt(start, f"CBC_{suf}", CBC_VARS | {"SEQN": "SEQN"})
        bio = read_xpt(start, f"BIOPRO_{suf}", BIO_VARS | {"SEQN": "SEQN"})
        mort = read_mort(start)
        d = (demo.merge(cbc, on="SEQN", how="inner")
                 .merge(bio, on="SEQN", how="left")
                 .merge(mort, on="SEQN", how="left"))
        d["cycle"] = f"{start}-{start + 1}"
        parts.append(d)
    nh = pd.concat(parts, ignore_index=True)
    nh["SEQN"] = nh.SEQN.astype(int)
    return nh


def nhanes_cohort(nh):
    flow = [("Examined with CBC, 2005-2018", len(nh))]
    d = nh[nh.age >= 18].copy()
    flow.append(("Age >= 18", len(d)))
    d = d[d.pregnant != 1]
    flow.append(("Not pregnant", len(d)))
    d = d[d.ELIGSTAT == 1]
    flow.append(("Eligible for mortality linkage", len(d)))
    d = d[d.Hemoglobin.notna() & d.MCV.notna() & d.RDW.notna()]
    flow.append(("Hb, MCV and RDW available", len(d)))
    d["female"] = (d.sex_code == 2).astype(int)
    d["anaemia"] = np.where(d.female == 1, d.Hemoglobin < 12, d.Hemoglobin < 13)
    d = d[d.anaemia].copy()
    flow.append(("Anaemic (WHO)", len(d)))

    # same derived variables as the Symile-MIMIC code
    d["MCV_class"] = pd.cut(d.MCV, [-np.inf, 79.999, 100, np.inf], labels=MCV_ORDER)
    d["RDW_high"] = (d.RDW > RDW_CUT).astype(int)
    d["bessman"] = pd.Categorical(d.MCV_class.astype(str) + "-" +
                                  np.where(d.RDW_high == 1, "heterogeneous", "homogeneous"),
                                  BESSMAN_ORDER)
    d["low_plt"] = (d.Platelets < 150).astype(int)
    d["low_wbc"] = (d.WBC < 4).astype(int)
    d["multilineage"] = ((d.low_plt + d.low_wbc) >= 1).astype(int)
    d["age10"] = d.age / 10

    # mortality: months from MEC examination to death or 31 Dec 2019
    d["death_any"] = (d.MORTSTAT == 1).astype(int)
    d["time_months"] = d.PERMTH_EXM
    for yrs in (1, 5):
        d[f"death_{yrs}y"] = ((d.MORTSTAT == 1) & (d.PERMTH_EXM <= 12 * yrs)).astype(int)
    d["time_5y_days"] = np.minimum(d.PERMTH_EXM, 60) * 30.4375
    # pooled 7-cycle examination weight (NCHS guidance: divide 2-year weight by no. of cycles)
    d["wt_pooled"] = d.wt_mec2yr / len(CYCLES)
    return d.reset_index(drop=True), pd.DataFrame(flow, columns=["Step", "n"])


# ---------------------------------------------------------------------------
# If the main Symile cell has not been run in this session, define the shared constants
if "MCV_ORDER" not in globals():
    MCV_ORDER = ["Microcytic", "Normocytic", "Macrocytic"]
    RDW_CUT = 14.5
    BESSMAN_ORDER = [f"{m}-{h}" for m in MCV_ORDER for h in ("homogeneous", "heterogeneous")]

nh_raw = build_nhanes()
nh, nh_flow = nhanes_cohort(nh_raw)
nh.to_csv("nhanes_anaemia_cohort.csv", index=False)
print(nh_flow.to_string(index=False))

# --- sanity checks: the mortality layout must decode correctly ------------------------
print("\nELIGSTAT values (expect 1, 2, 3):", sorted(nh_raw.ELIGSTAT.dropna().unique()))
print("MORTSTAT values (expect 0, 1):   ", sorted(nh_raw.MORTSTAT.dropna().unique()))
print("PERMTH_EXM range (months):       ", nh.PERMTH_EXM.min(), "-", nh.PERMTH_EXM.max())
print("\nDeaths in anaemic cohort: any", int(nh.death_any.sum()),
      "| within 5 y", int(nh.death_5y.sum()), "| within 1 y", int(nh.death_1y.sum()))
print(nh.bessman.value_counts().reindex(BESSMAN_ORDER))
