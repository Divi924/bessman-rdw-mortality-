# Input data (not included)

Put the input files in this folder, or pass another folder with `--data-dir`. Everything in `data/` except this README is git-ignored. **Never commit MIMIC-IV, Symile-MIMIC or eICU-CRD files, or any patient-level output derived from them.** The PhysioNet data use agreements forbid redistribution.

| File | Source | Access | Used by stages |
|---|---|---|---|
| `symile_mimic_data.csv` | Symile-MIMIC (PhysioNet), derived from MIMIC-IV v2.2 | PhysioNet credentialed access + CITI training + DUA | 00–06 |
| `diagnoses_icd.csv` (or `.csv.gz`) | MIMIC-IV `hosp/diagnoses_icd` | as above | 00–06 |
| `d_icd_diagnoses.csv` (or `.csv.gz`) | MIMIC-IV `hosp/d_icd_diagnoses` | as above | 00–06 |
| `anaemia_workup.csv` (optional) | MIMIC-IV labevents, query in `data_extraction/mimic_anaemia_workup.sql` | as above | 03 (Table 20c) |
| `eicu_validation_files.zip` | eICU-CRD v2.0 on BigQuery, created by `data_extraction/eicu_bigquery_extraction.py` | PhysioNet credentialed access to eICU-CRD, linked to a Google Cloud project | 04–05 |
| `nhanes_anaemia_cohort.csv` | NHANES 2005–2018 (DEMO, CBC, BIOPRO) + NCHS public-use linked mortality files (to 31 Dec 2019), created by `data_extraction/nhanes_build_cohort.py` | Public | 07–08 |
| `nhanes_anaemia_cohort_complete_cbc.csv` (optional) | Complete-CBC subset for the sensitivity check in `extras/rerun_additions_v3.py` | Public | extras |

## Creating the eICU file

```bash
pip install google-cloud-bigquery db-dtypes
gcloud auth application-default login           # Google account linked to your PhysioNet profile
export GCP_BILLING_PROJECT=<your-google-cloud-project-id>
cd data && python ../data_extraction/eicu_bigquery_extraction.py
```

Only the cohort is downloaded. Labs are taken from a ±24 h window around ICU admission, and lab columns are renamed to the MIMIC-IV itemids so the development code can be reused unchanged.

## Creating the NHANES file

```bash
cd data && python ../data_extraction/nhanes_build_cohort.py      # needs internet (CDC servers)
```

The script prints the participant flow:

| Step | n |
|---|---|
| Examined with CBC | 64,491 |
| Age ≥ 18 | 40,496 |
| Not pregnant | 39,770 |
| Eligible for mortality linkage | 39,675 |
| Hb, MCV and RDW available | 37,628 |
| Anaemic (WHO) | 3,743 |
