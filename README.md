# Network Intrusion Detection: Supervised vs. Unsupervised Anomaly Detection

Final project for ML (CS 6140). Compares a supervised Random Forest classifier
against three unsupervised anomaly detectors (Isolation Forest, GMM, One-Class SVM)
on NSL-KDD and CICIDS2017, testing generalization to attacks withheld from training.

## Setup

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn shap
   ```

## Data

Data files are not included in this repo (too large for GitHub). Download:

- **NSL-KDD**: `KDDTrain+.txt` and `KDDTest+.txt` from
  https://www.unb.ca/cic/datasets/nsl.html (or search "NSL-KDD" on Kaggle)
- **CICIDS2017**: from https://www.unb.ca/cic/datasets/ids-2017.html (or search
  "CICIDS2017" on Kaggle), specifically these three files:
  - `Wednesday-workingHours.pcap_ISCX.csv`
  - `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
  - `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

Place them in the `data/` folder, renamed exactly as:
```
data/KDDTrain+.txt
data/KDDTest+.txt
data/cicids_wednesday.csv
data/cicids_friday_portscan.csv
data/cicids_friday_ddos.csv
```

## Running the full pipeline

With the venv active and data in place, from the project root:

```bash
python src/run_pipeline.py
```

This runs every experiment in order (NSL-KDD comparison, hybrid detector, PCA
ablation, bootstrap confidence intervals, the CICIDS2017 three-way generalization
test, and SHAP analysis), then prints a consolidated summary of all results.
Takes roughly 5-6 minutes; the SHAP step is the slowest part.

**Outputs** (written to the project root): `results_summary.csv`,
`results_summary_pca.csv`, `results_bootstrap_ci.csv`, `results_three_way_cicids.csv`,
`results_bootstrap_ci_cicids.csv`, `shap_summary_by_group.csv`, plus the figures
`roc_comparison.png`, `pca_2d_visualization.png`, and `shap_feature_importance.png`.

## Project structure

```
src/            all pipeline code (one script per stage; see run_pipeline.py
                for the full ordered list of steps)
data/           input datasets (not included, see above)
notes/          methodology and literature-benchmark notes
```

## Report

See the final report PDF for the full write-up, including results, methodology,
and discussion.
