# -----------------------------------------------------------------------------
# Manuscript consistency checks (follow-up, Table 2 HRs, standardised PAF, NHANES complete-CBC sensitivity)
# Source: notebooks/rerun_additions_v3.ipynb
# Stand-alone Colab script: runs the final notebook's setup cells, then prints each value quoted in the manuscript.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# RERUN ADDITIONS v3 - self-contained (Colab). All manuscript fixes in one place.
# Run this ONE script from the top. It:
#   0. Uploads (or locates) the 5 data files and the notebook (.ipynb).
#   1. Runs the notebook's own setup code (cell 2) and definitions (cell 3) from the
#      uploaded notebook, so there is nothing to run by hand first.
#   2. Runs the manuscript checks in Sections 1-6.
# Do NOT run any cell that redefines event_1y or time_1y on df.
# =============================================================================
import os, re, json, ast, shutil, zipfile, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

NB_NAME = os.environ.get("FINAL_NOTEBOOK", "../notebooks/Final_run_with_all_corrections.ipynb")
NH_ORIG = "nhanes_anaemia_cohort.csv"
NH_COMPLETE = "nhanes_anaemia_cohort_complete_cbc.csv"
NH_PATH = NH_ORIG                 # set to NH_COMPLETE for the sensitivity run (Section 5)

# ---------------------------------------------------------------------------
# Section U - LOCATE / UPLOAD the input files (Colab). Runs first.
# ---------------------------------------------------------------------------
USE_DRIVE = False                         # True: search DRIVE_DIR and all subfolders
DRIVE_DIR = "/content/drive/MyDrive"

NEEDED = ["symile_mimic_data.csv", "diagnoses_icd.csv", "d_icd_diagnoses.csv",
          "eicu_validation_files.zip", NH_ORIG, NB_NAME]


def _canonical(fname):
    """Map browser-renamed copies, e.g. 'eicu_validation_files (1).zip', to the expected name."""
    base = re.sub(r"\s*\(\d+\)(?=\.[^.]+$)", "", os.path.basename(fname))
    for n in NEEDED:
        if base.lower() == n.lower():
            return n
    if "symile" in base.lower() and base.lower().endswith(".csv"):
        return "symile_mimic_data.csv"
    if base.lower().endswith(".ipynb") and "final_run" in base.lower():
        return NB_NAME
    return None


def _missing():
    return [n for n in NEEDED if not os.path.exists(n)]


if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    for root, _, fnames in os.walk(DRIVE_DIR):
        for f in fnames:
            n = _canonical(f)
            if n and not os.path.exists(n):
                shutil.copy(os.path.join(root, f), n)
                print(f"Copied {os.path.join(root, f)} -> {n}")
        if not _missing():
            break
else:
    from google.colab import files
    while _missing():
        print("Still needed:", _missing())
        uploaded = files.upload()
        if not uploaded:
            print("Nothing selected - upload stopped.")
            break
        for f in uploaded:
            n = _canonical(f)
            if n is None:
                print(f"  Ignored (not a needed file): {f}")
                os.remove(f)
            elif n != f:
                shutil.move(f, n)
                print(f"  Saved {f} as {n}")
            else:
                print(f"  Got {n}")

missing = _missing()
if missing:
    raise FileNotFoundError(f"Still missing: {missing} - re-run this cell to upload them")
with zipfile.ZipFile("eicu_validation_files.zip") as z:
    print("eICU zip contains:", z.namelist())
print("All input files ready:", NEEDED)

# ---------------------------------------------------------------------------
# Section N - run the notebook's own setup and definitions from the uploaded .ipynb
#   cell 2: imports, data loading, cohort build, regression_design, cox helpers, OUTDIR
#   cell 3: attributable_burden and its helpers (definitions only)
#   load_nhanes: the single function taken from the NHANES cell
# ---------------------------------------------------------------------------
try:
    display                               # IPython/Colab provides this
except NameError:
    display = print

with open(NB_NAME, encoding="utf8") as fh:
    _nb = json.load(fh)
_cells = ["".join(c["source"]) for c in _nb["cells"] if c["cell_type"] == "code"]


def _find_cell(marker):
    hits = [c for c in _cells if marker in c]
    if len(hits) != 1:
        raise RuntimeError(f"Expected one notebook cell containing {marker!r}, found {len(hits)}")
    return hits[0]


SETUP_SRC = _find_cell("def build_cohort")
DEFS_SRC = _find_cell("CELL N1: NEW ANALYSES - DEFINITIONS")
NHLOAD_SRC = _find_cell("def load_nhanes")

print("Running notebook setup (cell with build_cohort) ...")
exec(compile(SETUP_SRC, "notebook_setup", "exec"), globals())
print("Running notebook definitions (cell N1) ...")
exec(compile(DEFS_SRC, "notebook_defs", "exec"), globals())

# The NHANES cell starts with shell/magic lines (e.g. !pip install) that are not Python;
# comment them out so the cell parses. The function itself is untouched.
_nh_py = "\n".join("# " + l if l.lstrip().startswith(("!", "%")) else l
                  for l in NHLOAD_SRC.split("\n"))
_fn = next(n for n in ast.parse(_nh_py).body
           if isinstance(n, ast.FunctionDef) and n.name == "load_nhanes")
exec(compile(ast.Module(body=[_fn], type_ignores=[]), "load_nhanes", "exec"), globals())

NOUT = os.path.join(OUTDIR, "new_analyses")
os.makedirs(NOUT, exist_ok=True)

_needed_names = ["df", "regression_design", "attributable_burden", "load_nhanes", "OUTDIR", "NOUT"]
_absent = [n for n in _needed_names if n not in globals()]
if _absent:
    raise RuntimeError(f"Setup did not define: {_absent}")
print("Setup complete:", len(df), "patients in development cohort")

# ---------------------------------------------------------------------------
# Section 0 - NOTEBOOK EDIT (for the notebook's own validation cell, not run here)
#   Figure 5 axis label (validation cell, line ~240):
#      old: ax.set_xlabel(f"Hospitals (>= {MIN_HOSP_EVENTS} deaths), sorted")
#      new: ax.set_xlabel(f"Hospitals (>= {MIN_HOSP_EVENTS} deaths and >= {MIN_HOSP_EVENTS} survivors), sorted")
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Section 1 - Follow-up, 1-year outcome counts and reverse-KM median (Symile-MIMIC)
# Expected: n = 5,922; 1-year deaths = 1,970; censored at 365 d = 3,952;
#           in-hospital deaths = 593, all counted within 1 year; median FU = 365 d.
# ---------------------------------------------------------------------------
from sksurv.nonparametric import kaplan_meier_estimator

EXPECT = {"n": 5922, "deaths_1y": 1970, "inhosp": 593}
n_1y = len(df)
deaths_1y = int(df.event_1y.sum())
censored_1y = n_1y - deaths_1y
inhosp = int(df.death_inhosp.sum())
inhosp_within = bool(df.loc[df.death_inhosp.eq(1), "event_1y"].eq(1).all())
person_years = df.time_1y.sum() / 365.25
t_rkm, s_rkm = kaplan_meier_estimator(df.event_1y.eq(0).values, df.time_1y.values)
median_fu = t_rkm[np.argmax(s_rkm <= 0.5)] if (s_rkm <= 0.5).any() else np.nan

print(f"n={n_1y}  1-year deaths={deaths_1y}  censored at 365d={censored_1y}")
print(f"in-hospital deaths={inhosp}  all within 1 year={inhosp_within}")
print(f"person-years={person_years:.0f}  reverse-KM median follow-up={median_fu} days")
for k, v in [("n", n_1y), ("deaths_1y", deaths_1y), ("inhosp", inhosp)]:
    if v != EXPECT[k]:
        print(f"  CHECK: {k} = {v}, manuscript says {EXPECT[k]}")
if not inhosp_within:
    print("  CHECK: some in-hospital deaths lack a 1-year death date; fix dod in the setup cell.")

# ---------------------------------------------------------------------------
# Section 2 - Development 1-year Cox HRs with 95% CIs (Table 2)
# Design: Bessman group dummies (reference = Normocytic-homogeneous) plus the
# adjusted covariates from regression_design. Microcytic/Macrocytic dummies are
# dropped because the Bessman groups replace them.
# Expected HRs (in this order): 1.37, 1.64, 1.75, 1.74, 2.43.
# If these differ, check the notebook's cox_models() before using the values.
# ---------------------------------------------------------------------------
from statsmodels.duration.hazard_regression import PHReg

BESS_NONREF = ["Microcytic-homogeneous", "Microcytic-heterogeneous",
               "Normocytic-heterogeneous",
               "Macrocytic-homogeneous", "Macrocytic-heterogeneous"]
print("Bessman group counts:\n", df.bessman.value_counts().to_string())
missing_groups = [g for g in BESS_NONREF + ["Normocytic-homogeneous"] if (df.bessman == g).sum() == 0]
if missing_groups:
    raise ValueError(f"Bessman groups not found in df.bessman: {missing_groups}")

X_base = regression_design(df, adjusted=True)
X_base = X_base.drop(columns=[c for c in ["Microcytic", "Macrocytic"] if c in X_base.columns])
X_bes = pd.DataFrame({f"{g} vs Normocytic-homogeneous": (df.bessman == g).astype(float)
                      for g in BESS_NONREF}, index=df.index)
X_cox = pd.concat([X_bes, X_base], axis=1)

fit_cox = PHReg(df.time_1y.values, X_cox.values, status=df.event_1y.values, ties="efron").fit()
hr_cox = np.exp(fit_cox.params)
ci_cox = np.exp(fit_cox.conf_int())
cox_tab = pd.DataFrame({"HR": hr_cox, "CI_low": ci_cox[:, 0], "CI_high": ci_cox[:, 1]},
                       index=X_cox.columns)
cox_bessman = cox_tab.loc[X_bes.columns].round(2)
if cox_bessman.empty or cox_bessman.HR.isna().any():
    raise RuntimeError("Section 2 produced no usable Bessman HRs - check df.bessman and the design")
print(cox_bessman.to_string())
cox_bessman.to_csv(f"{OUTDIR}/table_dev_1y_cox_bessman_CI.csv")
exp_hr = [1.37, 1.64, 1.75, 1.74, 2.43]
for (name, row), e in zip(cox_bessman.iterrows(), exp_hr):
    if round(row.HR, 2) != e:
        print(f"  CHECK: {name} HR = {row.HR}, expected {e}")

# ---------------------------------------------------------------------------
# Section 3 - Standardised PAF (Table 4): the single source for Symile-MIMIC PAFs
# Patient-level bootstrap, 200 replicates, seed 42.
# Expected point estimates: in-hospital normocytic-heterogeneous 12.1%, all non-reference 24.4%.
# ---------------------------------------------------------------------------
paf_tab = attributable_burden(df, NOUT, n_boot=200)   # prints "PAF bootstrap: x/200 replicates succeeded"
print(paf_tab.to_string())
paf_tab.to_csv(f"{NOUT}/table_symile_paf_table4_source.csv", index=False)

# ---------------------------------------------------------------------------
# Section 4 - Two patients without platelet/WBC counts: sensitivity check (NHANES)
# ---------------------------------------------------------------------------
nh_raw = pd.read_csv(NH_ORIG)
miss_cbc = nh_raw[nh_raw.Platelets.isna() | nh_raw.WBC.isna()]
print("Participants lacking platelet or WBC:", miss_cbc[["SEQN", "Platelets", "WBC"]].to_dict("records"))
nh_raw.drop(miss_cbc.index).to_csv(NH_COMPLETE, index=False)
print("written", NH_COMPLETE, "rows", len(nh_raw) - len(miss_cbc))

# ---------------------------------------------------------------------------
# Section 5 - NHANES checks
#   NH_PATH = NH_ORIG       -> main results (manuscript)
#   NH_PATH = NH_COMPLETE   -> sensitivity check
# Expected (main run): 3,743 analysed; 860 deaths; 554 deaths within 5 years
#   (rule: MORTSTAT == 1 and PERMTH_EXM < 60; do NOT use the death_5y column, which gives 559);
#   weighted population 15.11 million.
# ---------------------------------------------------------------------------
nh_chk = load_nhanes(path=NH_PATH)
print("loaded from:", NH_PATH)
d5 = int(((nh_chk.MORTSTAT == 1) & (nh_chk.PERMTH_EXM < 60)).sum())
print(f"NHANES n={len(nh_chk)}  deaths={int((nh_chk.MORTSTAT == 1).sum())}  5-year deaths (rule)={d5}")
print(f"weighted population (millions) = {nh_chk.wt_pooled.sum()/1e6:.2f}")
w = nh_chk.wt_pooled
print("age median (IQR):", nh_chk.age.median(), nh_chk.age.quantile([.25, .75]).tolist())
print("female % unweighted:", round(100 * nh_chk.female.mean(), 1),
      "weighted:", round(100 * np.average(nh_chk.female, weights=w), 1))
print("Hb median (IQR):", nh_chk.Hemoglobin.median(), nh_chk.Hemoglobin.quantile([.25, .75]).tolist())

# ---------------------------------------------------------------------------
# Section 6 - Checklist of manuscript items this run supplies
#   [ ] Symile 1-yr deaths 1,970; censored 3,952; in-hospital 593 (Section 1)
#   [ ] Median follow-up 365 d, reverse KM (Section 1)
#   [ ] Development 1-year HR 95% CIs (Section 2)
#   [ ] Table 4 Symile PAFs from attributable_burden (Section 3); drop Symile row from tableV6
#   [ ] Complete-CBC sensitivity result (Sections 4-5): run again with NH_PATH = NH_COMPLETE
#   [ ] NHANES overall descriptives for Table 1 (Section 5)
#   [ ] Figure 5 label regenerated (Section 0, notebook)
# ---------------------------------------------------------------------------
print("RERUN ADDITIONS COMPLETE")
