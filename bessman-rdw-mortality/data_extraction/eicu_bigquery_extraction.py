# -----------------------------------------------------------------------------
# eICU-CRD v2.0 cohort extraction from BigQuery (physionet-data.eicu_crd)
# Source: notebooks/eICU_collabrative_databse_using_bigquery.ipynb (cells 1-6)
# Set GCP_BILLING_PROJECT to your own Google Cloud project; requires PhysioNet credentialed access to eICU-CRD.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
import os
# 1. Settings  ->  EDIT THE PROJECT ID
BILLING_PROJECT = os.environ.get("GCP_BILLING_PROJECT", "YOUR-GCP-PROJECT-ID")   # <- your Google Cloud Project ID (NOT physionet-data)
EICU = "physionet-data.eicu_crd"

# Lab window, minutes relative to ICU admission (eICU offsets are relative to ICU admission).
# Earliest value in [max(hospital admission, LAB_WIN_START), LAB_WIN_END] is used,
# mirroring "first CBC within 24 h" in Symile-MIMIC.
LAB_WIN_START = -1440      # 24 h before ICU admission (labs from the ward/ED, if recorded)
LAB_WIN_END = 1440         # 24 h after ICU admission

# eICU labname (lower-case)  ->  MIMIC-IV itemid used as column name in your Symile CSV
EICU_LABS = {
    "hgb": "51222", "mcv": "51250", "rdw": "51277", "platelets x 1000": "51265",
    "wbc x 1000": "51301", "hct": "51221", "rbc": "51279", "mch": "51248", "mchc": "51249",
    "creatinine": "50912", "bun": "51006", "total bilirubin": "50885", "albumin": "50862",
    "pt - inr": "51237", "pt": "51274", "ptt": "51275", "potassium": "50971", "sodium": "50983",
    "chloride": "50902", "bicarbonate": "50882", "anion gap": "50868", "glucose": "50931",
    "magnesium": "50960", "calcium": "50893", "phosphate": "50970", "alt (sgpt)": "50861",
    "ast (sgot)": "50878", "alkaline phos.": "50863", "lactate": "50813", "ph": "50820",
    "pao2": "50821", "paco2": "50818", "base excess": "50802", "-basos": "51146",
    "-polys": "51256", "-monos": "51254", "-eos": "51200", "-lymphs": "51244", "cpk": "50910",
}


# 2. Sign in and connect
# (install via requirements.txt) !pip install -q google-cloud-bigquery db-dtypes
try:
    from google.colab import auth
    auth.authenticate_user()
except ImportError:
    pass  # outside Colab: run `gcloud auth application-default login` first          # sign in with the Google account linked in PhysioNet

import os, re, zipfile
import numpy as np
import pandas as pd
from google.cloud import bigquery

client = bigquery.Client(project=BILLING_PROJECT)


def run(sql, dry=False):
    cfg = bigquery.QueryJobConfig(dry_run=dry, use_query_cache=not dry)
    job = client.query(sql, job_config=cfg)
    if dry:
        return job.total_bytes_processed / 1e9
    return job.to_dataframe()


# Access test: should print a number (~200,000 ICU stays)
print(run(f"SELECT COUNT(*) AS n FROM `{EICU}.patient`"))


# 3. (Optional, recommended) check that the lab names exist as expected
check_sql = f'''
SELECT LOWER(TRIM(labname)) AS labname, COUNT(*) AS n,
       APPROX_QUANTILES(labresult, 4)[OFFSET(2)] AS median
FROM `{EICU}.lab`
WHERE REGEXP_CONTAINS(LOWER(labname),
      r'hgb|mcv|rdw|platelet|wbc|albumin|bilirubin|creatinine|inr|bun|^hct$|^rbc$|mch')
GROUP BY 1 ORDER BY n DESC
'''
print(f"Approx. data scanned: {run(check_sql, dry=True):.2f} GB")
labnames = run(check_sql)
display(labnames)
missing = [k for k in ["hgb", "mcv", "rdw", "platelets x 1000", "wbc x 1000", "creatinine",
                       "total bilirubin", "albumin", "pt - inr"] if k not in set(labnames.labname)]
print("Key labs missing from eICU names:", missing or "none")


# 4. Extract (runs in BigQuery; only the cohort is downloaded)
FIRST_STAY = f'''
first_stay AS (
  SELECT * EXCEPT(rn) FROM (
    SELECT p.patientunitstayid, p.uniquepid, p.patienthealthsystemstayid, p.hospitalid,
           p.gender, p.age, p.hospitaladmitsource, p.unitadmitsource, p.unittype,
           p.hospitaladmitoffset, p.hospitaldischargeoffset, p.hospitaldischargestatus,
           p.hospitaldischargeyear, p.unitvisitnumber, p.unitdischargestatus,
           ROW_NUMBER() OVER (PARTITION BY p.uniquepid
                              ORDER BY p.hospitaldischargeyear, p.patienthealthsystemstayid,
                                       p.unitvisitnumber) AS rn
    FROM `{EICU}.patient` p
  ) WHERE rn = 1
)'''

lab_list = ", ".join("'" + k + "'" for k in EICU_LABS)
sql_patients = f"WITH {FIRST_STAY} SELECT * FROM first_stay"
sql_labs = f'''
WITH {FIRST_STAY},
l AS (
  SELECT l.patientunitstayid, LOWER(TRIM(l.labname)) AS labname, l.labresult, l.labresultoffset,
         ROW_NUMBER() OVER (PARTITION BY l.patientunitstayid, LOWER(TRIM(l.labname))
                            ORDER BY l.labresultoffset, l.labid) AS k
  FROM `{EICU}.lab` l
  JOIN first_stay f ON f.patientunitstayid = l.patientunitstayid
  WHERE LOWER(TRIM(l.labname)) IN ({lab_list})
    AND l.labresult IS NOT NULL
    AND l.labresultoffset BETWEEN GREATEST({LAB_WIN_START}, f.hospitaladmitoffset) AND {LAB_WIN_END}
)
SELECT patientunitstayid, labname, labresult, labresultoffset FROM l WHERE k = 1
'''
sql_dx = f'''
WITH {FIRST_STAY}
SELECT d.patientunitstayid, d.diagnosisoffset, d.diagnosisstring, d.icd9code
FROM `{EICU}.diagnosis` d JOIN first_stay f ON f.patientunitstayid = d.patientunitstayid
'''
sql_ph = f'''
WITH {FIRST_STAY}
SELECT h.patientunitstayid, h.pasthistorypath, h.pasthistoryvalue
FROM `{EICU}.pasthistory` h JOIN first_stay f ON f.patientunitstayid = h.patientunitstayid
'''
gb = sum(run(s, dry=True) for s in [sql_patients, sql_labs, sql_dx, sql_ph])
print(f"Total data scanned by the 4 queries: ~{gb:.1f} GB (sandbox free tier: 1,000 GB / month)")

pt = run(sql_patients);  print("patients (first ICU stay):", len(pt))
labs = run(sql_labs);    print("lab rows:", len(labs))
dx = run(sql_dx);        print("diagnosis rows:", len(dx))
ph = run(sql_ph);        print("past-history rows:", len(ph))


# 5. Convert to the Symile-MIMIC file format
ICD9_LIKE = re.compile(r"^(\d|E\d{3}|V\d{2})")


def parse_age(a):
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return np.nan
    a = str(a).strip()
    if a.startswith(">"):
        return 90.0
    try:
        return float(a)
    except ValueError:
        return np.nan


def to_symile_format(pt, labs):
    """One row per patient (first ICU stay), lab columns named by MIMIC itemid."""
    d = pt.copy()
    d["subject_id"] = d.uniquepid.astype("category").cat.codes.astype("int64") + 1
    d["hadm_id"] = d.patientunitstayid.astype("int64")
    d["age"] = d.age.map(parse_age)
    d["gender"] = d.gender.map({"Female": "F", "Male": "M"})
    src = d.hospitaladmitsource.fillna("").str.lower()
    d["admission_type"] = np.where(src.str.contains("emergency"), "EMERGENCY",
                                   d.hospitaladmitsource.fillna("UNKNOWN").str.upper())
    d["hospital_expire_flag"] = (d.hospitaldischargestatus == "Expired").astype(int)
    # eICU has no dates: a placeholder admit date (discharge year) and NO post-discharge deaths.
    d["admittime"] = pd.to_datetime(d.hospitaldischargeyear.astype(int).astype(str) + "-01-01")
    d["dod"] = pd.NaT
    d["followup_1y_available"] = 0
    d["hosp_los_days"] = (d.hospitaldischargeoffset - d.hospitaladmitoffset) / 1440
    wide = labs.assign(col=labs.labname.map(EICU_LABS)).pivot_table(
        index="patientunitstayid", columns="col", values="labresult", aggfunc="first")
    wide.columns = [str(c) for c in wide.columns]
    d = d.merge(wide, left_on="patientunitstayid", right_index=True, how="left")
    for item in EICU_LABS.values():
        if item not in d.columns:
            d[item] = np.nan
    keep = ["subject_id", "hadm_id", "patientunitstayid", "uniquepid", "hospitalid", "unittype",
            "admittime", "dod", "gender", "age", "admission_type", "hospitaladmitsource",
            "hospital_expire_flag", "hosp_los_days", "followup_1y_available"] + list(EICU_LABS.values())
    return d[keep]


def to_diagnoses_icd(dx, cohort):
    """eICU icd9code holds 'ICD-9, ICD-10' strings with dots -> MIMIC layout without dots."""
    m = dx.dropna(subset=["icd9code"]).merge(
        cohort[["patientunitstayid", "subject_id", "hadm_id"]], on="patientunitstayid")
    rows = []
    for sid, hid, codes in m[["subject_id", "hadm_id", "icd9code"]].itertuples(index=False):
        for i, c in enumerate(str(codes).split(",")):
            c = c.strip().upper()
            if not c:
                continue
            ver = 9 if (ICD9_LIKE.match(c) and not (c[0] == "V" and i > 0)) else 10
            rows.append((sid, hid, c.replace(".", ""), ver))
    out = pd.DataFrame(rows, columns=["subject_id", "hadm_id", "icd_code", "icd_version"])
    return out.drop_duplicates()


KEYWORDS = {
    "kw_haem_malignancy": r"leukemi|leukaemi|lymphoma|myeloma|hematologic malignan|haematologic malignan|"
                          r"myeloproliferative|waldenstrom|plasma cell",
    "kw_mds": r"myelodysplas|\bmds\b",
    "kw_aplastic_marrow_failure": r"aplastic|marrow failure|pure red cell aplasia|myelophthis",
    "kw_pancytopenia": r"pancytopeni",
    "kw_chemo": r"chemotherap|antineoplastic|chemo\b|immunosuppress",
    "kw_solid_cancer": r"cancer|carcinoma|malignan|metasta|tumor|tumour|neoplasm",
}


def keyword_flags(dx, ph, cohort):
    """Text flags from diagnosisstring + past history. Haematological terms are removed from
    the solid-cancer text first so a lymphoma is not also counted as a solid cancer."""
    txt = pd.concat([
        dx[["patientunitstayid", "diagnosisstring"]].rename(columns={"diagnosisstring": "t"}),
        ph.assign(t=ph.pasthistorypath.fillna("") + " " + ph.pasthistoryvalue.fillna(""))[
            ["patientunitstayid", "t"]]], ignore_index=True)
    txt["t"] = txt.t.fillna("").str.lower()
    out = cohort[["subject_id", "hadm_id", "patientunitstayid"]].copy()
    haem = KEYWORDS["kw_haem_malignancy"] + "|" + KEYWORDS["kw_mds"]
    for name, rx in KEYWORDS.items():
        t = txt.t
        if name == "kw_solid_cancer":
            t = t.where(~t.str.contains(haem, regex=True), "")
        ids = set(txt.loc[t.str.contains(rx, regex=True), "patientunitstayid"])
        out[name] = out.patientunitstayid.isin(ids).astype(int)
    return out


cohort = to_symile_format(pt, labs)
dx_icd = to_diagnoses_icd(dx, cohort)
kw = keyword_flags(dx, ph, cohort)

# Flow numbers (same steps as build_cohort; anaemia uses WHO cut-offs)
c = cohort.rename(columns={"51250": "MCV", "51222": "Hemoglobin", "51277": "RDW"})
flow = [("First ICU stay per patient", len(c))]
c = c[c.age >= 18];                                flow.append(("Age >= 18", len(c)))
c = c[c.gender.isin(["F", "M"])];                  flow.append(("Sex recorded", len(c)))
c = c[c.MCV.notna() & c.Hemoglobin.notna()];       flow.append(("MCV and Hb in window", len(c)))
an = np.where(c.gender == "F", c.Hemoglobin < 12, c.Hemoglobin < 13)
c = c[an];                                         flow.append(("Anaemic (WHO)", len(c)))
flow.append(("... with RDW", int(c.RDW.notna().sum())))
flow.append(("... in-hospital deaths", int(c.hospital_expire_flag.sum())))
flow.append(("... hospitals", int(c.hospitalid.nunique())))
flow = pd.DataFrame(flow, columns=["Step", "n"])
display(flow)

# Unit sanity check vs MIMIC (medians should be similar: Hb g/dL, MCV fL, RDW %, Plt and WBC in K/uL)
names = {"51222": "Hb", "51250": "MCV", "51277": "RDW", "51265": "Platelets", "51301": "WBC",
         "50912": "Creatinine", "50885": "Bilirubin", "50862": "Albumin", "51237": "INR"}
lab_check = pd.DataFrame({
    "variable": list(names.values()),
    "available %": [round(100 * cohort[k].notna().mean(), 1) for k in names],
    "median": [cohort[k].median() for k in names],
    "p1": [cohort[k].quantile(.01) for k in names],
    "p99": [cohort[k].quantile(.99) for k in names]})
display(lab_check)
display(kw.drop(columns=["subject_id", "hadm_id", "patientunitstayid"]).sum().rename("patients"))


# 6. Save and download
cohort.to_csv("eicu_validation_data.csv", index=False)
dx_icd.to_csv("eicu_diagnoses_icd.csv", index=False)
kw.to_csv("eicu_keyword_flags.csv", index=False)
flow.to_csv("eicu_cohort_flow.csv", index=False)
lab_check.to_csv("eicu_lab_check.csv", index=False)
with zipfile.ZipFile("eicu_validation_files.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["eicu_validation_data.csv", "eicu_diagnoses_icd.csv", "eicu_keyword_flags.csv",
              "eicu_cohort_flow.csv", "eicu_lab_check.csv"]:
        z.write(f)
print({f: f"{os.path.getsize(f) / 1e6:.1f} MB" for f in os.listdir(".") if f.startswith("eicu_")})
print('Saved eicu_validation_files.zip')
