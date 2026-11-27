#!/usr/bin/env python3
"""Run the analysis pipeline for the RDW / Bessman mortality study.

The analysis was developed as Google Colab notebooks that share one namespace across
cells. To keep the published code identical to the code that produced the manuscript,
this runner executes the definition files (src/) and stage scripts (pipeline/) in order
in ONE shared namespace, exactly as the notebook cells were run.

Usage
    python run_pipeline.py --data-dir /path/to/data                 # all stages
    python run_pipeline.py --data-dir /path/to/data --stages 0 1 3  # selected stages
    python run_pipeline.py --data-dir /path/to/data --stages 7 8    # NHANES only

Input files are read from --data-dir and results are written to <data-dir>/results/.
See data/README.md for the files each stage needs.
"""
import argparse
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")  # no display needed; figures are saved to results/

ROOT = os.path.dirname(os.path.abspath(__file__))

# stage -> (script, definition files it needs, stages that must run earlier in the same session)
STAGES = {
    0: ("00_setup_cohort.py", ["core"], []),
    1: ("01_development_tables_0_13.py", ["core"], [0]),
    2: ("02_macrocytic_aetiology_tables_14_16.py", ["core"], [0]),
    3: ("03_novel_analyses_tables_17_22.py", ["core", "novel_analyses"], [0]),
    4: ("04_eicu_external_validation.py", ["core", "novel_analyses", "eicu_validation"], [0]),
    5: ("05_eicu_subgroups_sex_age.py", ["core", "novel_analyses", "eicu_validation"], [0, 4]),
    6: ("06_export_frozen_model_coefficients.py", ["core", "novel_analyses", "eicu_validation"], [0]),
    # NHANES runs last: its standalone cell redefines shared constants (OUTDIR, OUTCOMES, ...)
    7: ("07_nhanes_replication.py", ["nhanes"], []),
    8: ("08_nhanes_survey_weighted.py", ["nhanes", "nhanes_weighted"], [7]),
}
# Definition files in the order the notebook cells ran them
DEF_ORDER = ["core", "novel_analyses", "eicu_validation", "nhanes", "nhanes_weighted"]


def _exec(path, ns):
    with open(path) as f:
        code = f.read()
    t0 = time.time()
    print(f"\n=== {os.path.relpath(path, ROOT)} ===", flush=True)
    exec(compile(code, path, "exec"), ns)
    print(f"--- done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"),
                    help="folder holding the input files (default: ./data)")
    ap.add_argument("--stages", type=int, nargs="*", default=sorted(STAGES),
                    help="stage numbers to run (default: all). Prerequisites are added automatically.")
    args = ap.parse_args()

    wanted = set()

    def add(s):
        for p in STAGES[s][2]:
            add(p)
        wanted.add(s)

    for s in args.stages:
        if s not in STAGES:
            sys.exit(f"Unknown stage {s}; choose from {sorted(STAGES)}")
        add(s)
    order = sorted(wanted)
    defs = [d for d in DEF_ORDER if any(d in STAGES[s][1] for s in order)]
    print("Stages:", order, "| definition files:", defs)

    os.chdir(os.path.abspath(args.data_dir))  # the notebooks use paths relative to the working folder
    ns = {"__name__": "__main__"}
    loaded = set()
    for s in order:
        for d in DEF_ORDER:
            if d in STAGES[s][1] and d not in loaded:
                _exec(os.path.join(ROOT, "src", d + ".py"), ns)
                loaded.add(d)
        _exec(os.path.join(ROOT, "pipeline", STAGES[s][0]), ns)
    print("\nAll requested stages finished. Results are in", os.path.join(os.getcwd(), "results"))


if __name__ == "__main__":
    main()
