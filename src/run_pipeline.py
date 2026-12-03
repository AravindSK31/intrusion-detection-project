"""
Master pipeline orchestrator. Runs every experiment script in the correct
order, then consolidates all result CSVs into one final summary. Each step
calls an existing, already-validated script as a subprocess -- nothing here
re-implements model logic, it only sequences and aggregates.

Usage: python src/run_pipeline.py
(Run from the project root, with the venv active and all data files in data/)
"""

import subprocess
import sys
import time
import pandas as pd
from pathlib import Path

SRC = Path(__file__).parent
DATA = SRC.parent / "data"

NSLKDD_TRAIN = str(DATA / "KDDTrain+.txt")
NSLKDD_TEST = str(DATA / "KDDTest+.txt")
CICIDS_WED = str(DATA / "cicids_wednesday.csv")
CICIDS_FRI_PORTSCAN = str(DATA / "cicids_friday_portscan.csv")
CICIDS_FRI_DDOS = str(DATA / "cicids_friday_ddos.csv")

STEPS = [
    ("NSL-KDD: four-method comparison + ROC curves",
     ["run_all_and_compare.py", NSLKDD_TRAIN, NSLKDD_TEST]),
    ("NSL-KDD: hybrid RF+GMM detector",
     ["hybrid_detector_nslkdd.py", NSLKDD_TRAIN, NSLKDD_TEST]),
    ("NSL-KDD: PCA 2D visualization",
     ["pca_viz.py", NSLKDD_TRAIN]),
    ("NSL-KDD: PCA ablation across all four methods",
     ["run_all_pca_ablation.py", NSLKDD_TRAIN, NSLKDD_TEST]),
    ("NSL-KDD: bootstrap confidence intervals",
     ["bootstrap_ci.py", NSLKDD_TRAIN, NSLKDD_TEST]),
    ("CICIDS2017: three-way generalization test (same-category, PortScan, DDoS) + hybrid",
     ["three_way_experiment.py", CICIDS_WED, CICIDS_FRI_PORTSCAN, CICIDS_FRI_DDOS]),
    ("CICIDS2017: bootstrap confidence intervals",
     ["bootstrap_ci_cicids.py", CICIDS_WED, CICIDS_FRI_PORTSCAN]),
    ("CICIDS2017: SHAP feature attribution analysis",
     ["shap_analysis_cicids.py", CICIDS_WED, CICIDS_FRI_PORTSCAN]),
]

RESULT_FILES = {
    "NSL-KDD core results": "results_summary.csv",
    "NSL-KDD PCA ablation": "results_summary_pca.csv",
    "NSL-KDD bootstrap CI": "results_bootstrap_ci.csv",
    "CICIDS2017 three-way results": "results_three_way_cicids.csv",
    "CICIDS2017 bootstrap CI": "results_bootstrap_ci_cicids.csv",
    "SHAP summary by group": "shap_summary_by_group.csv",
}


def run_step(description, script_and_args):
    print(f"\n{'='*70}\n{description}\n{'='*70}")
    start = time.time()
    result = subprocess.run(
        [sys.executable, str(SRC / script_and_args[0])] + script_and_args[1:],
        cwd=str(SRC.parent),
    )
    elapsed = time.time() - start
    if result.returncode != 0:
        print(f"\n!!! STEP FAILED: {description} (exit code {result.returncode}) !!!")
        print("Pipeline halted. Fix the error above and re-run.")
        sys.exit(1)
    print(f"--- Completed in {elapsed:.1f}s ---")


def print_final_summary():
    print(f"\n\n{'#'*70}\n# FINAL CONSOLIDATED SUMMARY\n{'#'*70}")
    for label, filename in RESULT_FILES.items():
        path = SRC.parent / filename
        print(f"\n--- {label} ({filename}) ---")
        if path.exists():
            df = pd.read_csv(path)
            print(df.to_string(index=False))
        else:
            print(f"  [missing -- expected at {path}]")

    print(f"\n{'#'*70}")
    print("Generated figures (open these files directly):")
    for fig in ["roc_comparison.png", "pca_2d_visualization.png", "shap_feature_importance.png"]:
        path = SRC.parent / fig
        status = "OK" if path.exists() else "MISSING"
        print(f"  [{status}] {fig}")


if __name__ == "__main__":
    pipeline_start = time.time()

    for description, script_and_args in STEPS:
        run_step(description, script_and_args)

    print_final_summary()

    total_elapsed = time.time() - pipeline_start
    print(f"\n\nFull pipeline completed in {total_elapsed/60:.1f} minutes.")