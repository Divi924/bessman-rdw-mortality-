# RDW and the Bessman classification as predictors of mortality

Analysis code for:

> Sankar D, Oviya IR. *Red cell distribution width and the Bessman classification as predictors of mortality in hospitalised and intensive care patients: development and external validation of prognostic models in a retrospective cohort study.* (Submitted to BMC Medicine.)

The study develops models in Symile-MIMIC (MIMIC-IV), validates them unchanged in eICU-CRD, and replicates the associations in NHANES 2005–2018 with linked mortality. It is reported according to STROBE and TRIPOD+AI.

**No patient-level data are included in this repository.** MIMIC-IV, Symile-MIMIC and eICU-CRD are available only to credentialed PhysioNet users under their data use agreements, and they must not be redistributed. NHANES files are public. See [`data/README.md`](data/README.md).

## Repository layout

```
run_pipeline.py            runs the stages below in one shared namespace
src/                       definitions (functions and constants), executed in notebook order
  core.py                  cohort builder, ICD comorbidity flags, regression/ML models, metrics, figures
  novel_analyses.py        MCV x RDW surface, thresholds, standardised PAF, anaemia coding, marrow screen
  eicu_validation.py       frozen models, single analytic cohort, recalibration, meta-analysis, IPW
  nhanes.py                NHANES replication (unweighted)
  nhanes_weighted.py       NHANES survey-weighted, design-based Cox models
pipeline/                  stage scripts that produce the tables and figures
data_extraction/           how the input files were created
  eicu_bigquery_extraction.py   eICU-CRD cohort from BigQuery
  nhanes_build_cohort.py        NHANES 2005-2018 cohort + public-use linked mortality
  mimic_anaemia_workup.sql      optional haematinic work-up flags (MIMIC-IV)
extras/rerun_additions_v3.py    consistency checks for values quoted in the manuscript
model_specification/       frozen coefficients, knots, imputation values + stand-alone predictor
notebooks/                 the original Colab notebooks (outputs removed)
data/                      put input files here (git-ignored)
```

## Why the code runs in one namespace

The analysis was written and run as Google Colab notebooks in which later cells use functions and objects defined in earlier cells. To keep the deposited code identical to the code that produced the reported results, the notebooks were split into definition files (`src/`) and stage scripts (`pipeline/`) without rewriting them, and `run_pipeline.py` executes them in the original cell order in a single namespace. The only edits were these:

- Colab-only lines were commented out or guarded (`!pip`, file upload and download).
- The Google Cloud billing project ID was replaced with an environment variable.

The notebooks in `notebooks/` are the same code with outputs removed. Outputs were removed because they can contain patient-level rows.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The analyses were run in Google Colab (Python 3.10–3.12). The definition files load and every stage's names resolve with the package versions listed in `requirements.txt`.

## Running

```bash
# 1. Create the input files (see data/README.md), then place them in data/
# 2. Run everything
python run_pipeline.py --data-dir data
# or selected stages (prerequisite stages are added automatically)
python run_pipeline.py --data-dir data --stages 3 4
python run_pipeline.py --data-dir data --stages 7 8     # NHANES only; needs no PhysioNet data
```

Outputs (CSV tables and PNG/TIFF/PDF/SVG figures, aggregate results only) are written to `data/results/`. The bootstrap stages are slow: stages 03 and 04 take about 20–40 minutes each. Set `QUICK = True` in stage 03 for a quick check, but do not report those confidence intervals. `SEED = 42` throughout.

| Stage | Script | Analysis | Main outputs |
|---|---|---|---|
| 00 | `00_setup_cohort.py` | Development cohort (first admission, WHO anaemia, index CBC) and ICD-9/10 comorbidity flags | `df`, `cm_flags` (in memory) |
| 01 | `01_development_tables_0_13.py` | Cohort flow, baseline, MCV groups, KM, logistic/Cox models, ML and SHAP, Bessman groups and sensitivity, splines, incremental value (NRI/IDI, DCA), MICE sensitivity, comorbidity adjustment, internal validation | `table0`–`table13`, `fig1`–`fig9`, `tableS_icd_codes_used` |
| 02 | `02_macrocytic_aetiology_tables_14_16.py` | Coded aetiology of macrocytic anaemia | `table14`–`table16b`, `tableS2_icd_codes_chemo_drug`, `fig10`–`fig11` |
| 03 | `03_novel_analyses_tables_17_22.py` | MCV x RDW tensor surface and nested tests, data-driven vs classic thresholds, standardised PAF, discharge anaemia coding, marrow-disorder screen | `table17`–`table22b`, `fig12`–`fig16` |
| 04 | `04_eicu_external_validation.py` | eICU-CRD frozen validation: case mix, performance, recalibration (CV by hospital), paired comparisons, hospital random-effects meta-analysis, Bessman ORs and PAF, marrow screen, harmonised covariates, IPW for complete-CBC selection | `tableV0`–`tableV10c`, `figV1`–`figV3` |
| 05 | `05_eicu_subgroups_sex_age.py` | Performance and Bessman associations by sex and age (TRIPOD+AI items 14, 23a) | `tableS13a`–`tableS13d` |
| 06 | `06_export_frozen_model_coefficients.py` | Frozen coefficients, imputation values and spline knots | `tableS18c`–`tableS18e` |
| 07 | `07_nhanes_replication.py` | NHANES Cox models, splines, CV, PAF, proportional-hazards tests | `table23`–`table24c`, `fig17` |
| 08 | `08_nhanes_survey_weighted.py` | Survey-weighted Cox models (Binder linearisation; t with PSU−strata df), F-adjusted Wald tests, weighted PAF | `table23b_w`, `table23c_w`, `table24b_w`, `fig17w` |

### Manuscript items and their sources

| Manuscript item | Source outputs (stage) |
|---|---|
| Figure 1 (flow) | `table0_cohort_flow` (01), `tableV0_eicu_flow` (04), NHANES flow printed by `data_extraction/nhanes_build_cohort.py` |
| Figure 2 (MCV x RDW risk) | `fig12_mcv_rdw_risk_surface` (03) |
| Figure 3 (standardised PAF) | `fig14_attributable_fraction` (03), `tableV6` (04), `table23c_w` (08) |
| Figure 4 (calibration in eICU) | `figV1` (04) |
| Figure 5 (hospital-level AUROC) | `tableV4_hospital_random_effects`, `figV2`/`figV3` (04) |
| Table 2 (cohort characteristics) | `table1` (01), `tableV1_case_mix` (04), `table23` (07) |
| Table 3 (Bessman associations) | `table9b` (01), eICU Bessman ORs (04), `table23b_w` (08) |
| Tables 4–7 (HRs, nested tests, CV, PAF) | `table5`, `table10` (01); `table17`–`table19` (03); `table24b_w`, `table24c` (07–08); `extras/rerun_additions_v3.py` |
| Tables 8–9 (eICU performance, paired comparisons) | `tableV2`, `tableV3` (04) |
| Table 10 (NHANES weighted HRs) | `table23b_w` (08) |
| Tables 11–12 (marrow-disorder screen) | `table21`, `table22` (03); `tableV7b`, `tableV8` (04) |
| Additional file 1, Tables S1–S18 and Figures S1–S6 | Stages 01–08: `tableS_icd_codes_used`, `tableV0b`, `table17`, `table18`, `table20`, `tableV2b/c`, `tableV4`, `tableV10a–c`, `table21`, `tableV7b`, `table22`, `table24*`, `tableS13*`, `table12c`, `table9b`, `table14–16`, `table11*`, `tableS18*` |

## Key methodological settings

- RDW is RDW-CV (MIMIC itemid 51277). Heterogeneous is defined as RDW > 14.5 %. MCV bands are < 80, 80–100 and > 100 fL. The reference group is normocytic-homogeneous.
- Restricted cubic splines (Harrell) have four knots at the 5th, 35th, 65th and 95th percentiles. The tensor surface reference point is MCV 90 fL, RDW 13.5 %.
- Adjustment set: age per 10 years, haemoglobin, log creatinine, log bilirubin, albumin and log INR, plus missingness indicators, sex, emergency admission and cytopenia pattern. NHANES omits INR and admission type.
- External validation uses frozen coefficients, knots and imputation medians. Recalibration (intercept, and intercept plus slope) is estimated by 5-fold cross-validation over hospitals.
- PAFs are standardised (g-computation) with bootstrap CIs.

## Citation

See `CITATION.cff`. Please also cite MIMIC-IV, Symile-MIMIC, eICU-CRD, PhysioNet and NHANES as their data use terms require.

## Licence

Code: MIT (see `LICENSE`). The data are governed by their own licences and are not covered by this licence.
