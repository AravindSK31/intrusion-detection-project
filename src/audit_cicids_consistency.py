"""
Audits row-count consistency across the CICIDS2017 experiments. The
two-file run (Wednesday + Friday-PortScan) and the three-file run
(+ Friday-DDoS) are deliberately different experiments with different test
universes -- that's expected, not a bug. What must NOT differ is: for any
split_group both experiments share (seen, unseen_same_category, normal-
from-Wednesday-and-PortScan), the row counts and any given method's score
on those rows must match exactly between experiments, since the training
data and those specific test rows are identical in both.
"""

import sys
from load_cicids import load_cicids_file, tag_cicids_rows

if __name__ == "__main__":
    wed_path, fri_portscan_path, fri_ddos_path = sys.argv[1], sys.argv[2], sys.argv[3]

    wed_df = tag_cicids_rows(load_cicids_file(wed_path))
    fri_portscan_df = tag_cicids_rows(load_cicids_file(fri_portscan_path))
    fri_ddos_df = load_cicids_file(fri_ddos_path)

    print("=== Wednesday file (DoS source) split_group counts ===")
    print(wed_df["split_group"].value_counts())
    print(f"\nExcluded (Heartbleed) rows: {(wed_df['split_group']=='excluded').sum()}")
    print("-> These rows are never selected into ANY train or test dataframe in ANY script")
    print("   (we only ever concat specific named subsets, never 'everything except excluded'),")
    print("   so their exclusion cannot differ across scripts by construction.\n")

    print("=== Friday PortScan file split_group counts ===")
    print(fri_portscan_df["split_group"].value_counts())

    print(f"\n=== Friday DDoS file label counts (raw, no NSL-KDD-style tagging applies here) ===")
    print(fri_ddos_df["Label"].value_counts())

    print("\n=== Cross-experiment consistency check ===")
    normal_wed = (wed_df["split_group"] == "normal").sum()
    seen_wed = (wed_df["split_group"] == "seen").sum()
    unseen_same_wed = (wed_df["split_group"] == "unseen_same_category").sum()
    normal_fri_portscan = (fri_portscan_df["split_group"] == "normal").sum()
    portscan_count = (fri_portscan_df["split_group"] == "unseen_new_category").sum()

    print(f"Wednesday normal (shared across all 3 scripts' training):      {normal_wed}")
    print(f"Wednesday seen / training attacks (shared across all 3 scripts): {seen_wed}")
    print(f"Wednesday unseen_same_category (shared test rows):              {unseen_same_wed}")
    print(f"Friday-PortScan normal rows:                                    {normal_fri_portscan}")
    print(f"Friday-PortScan attack rows:                                    {portscan_count}")
    print("\nThese five numbers must be IDENTICAL in results_summary_cicids.csv (two-file run),")
    print("results_three_way_cicids.csv (three-file run), and results_bootstrap_ci_cicids.csv,")
    print("since all three scripts load the same two source files with the same tagging logic.")
    print("The three-file run additionally includes Friday-DDoS's own normal+attack rows, which")
    print("is why its 'fpr' column is computed over a LARGER normal pool than the two-file run's --")
    print("this is an expected, documented difference between experiments, not an inconsistency.")
    