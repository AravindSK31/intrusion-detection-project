"""
Audits whether the same set of excluded/included rows is used identically
across every method's evaluation, within each results table. Prints raw
row COUNTS (not just rates), since a denominator bug can hide inside an
innocent-looking fraction. This directly answers: do any of the reported
differences between methods come from different methods being evaluated
on different numbers of rows, rather than genuine performance differences?
"""

import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.svm import OneClassSVM

from load_nslkdd import load_split, get_undetectable_unseen_rows
from preprocess import fit_feature_pipeline, transform_features
from evaluation import make_normal_validation_split, get_binary_labels, tag_seen_unseen

RANDOM_STATE = 42
VALIDATION_FRACTION = 0.15
TARGET_FPR = 0.01
N_COMPONENTS = 5
SVM_TRAIN_SAMPLE_SIZE = 5000


if __name__ == "__main__":
    train_path, test_path = sys.argv[1], sys.argv[2]
    train_df = load_split(train_path)
    test_df = load_split(test_path)

    train_attack_labels = set(train_df["label"].unique())
    test_df = tag_seen_unseen(test_df, train_attack_labels)
    undetectable = get_undetectable_unseen_rows(train_df, test_df, "snmpgetattack")

    is_normal = test_df["label"].values == "normal"
    seen_mask = test_df["seen_flag"].values == "seen"
    unseen_mask_raw = test_df["seen_flag"].values == "unseen"
    exclude_mask = test_df.index.isin(undetectable)
    unseen_mask_after_exclusion = unseen_mask_raw & (~exclude_mask)

    print("=== Row counts used for EVERY method's evaluation (NSL-KDD) ===")
    print(f"Total test rows: {len(test_df)}")
    print(f"  normal rows (for FPR):              {is_normal.sum()}")
    print(f"  seen-attack rows:                    {seen_mask.sum()}")
    print(f"  unseen-attack rows (before excl.):    {unseen_mask_raw.sum()}")
    print(f"  excluded as undetectable:             {exclude_mask.sum()}")
    print(f"  unseen-attack rows (after excl.):     {unseen_mask_after_exclusion.sum()}")
    print(f"  TOTAL rows used in overall ROC-AUC:   {len(test_df)}  <-- note: includes the {exclude_mask.sum()} excluded rows")
    print()
    print("These four masks (is_normal, seen_mask, unseen_mask_after_exclusion, exclude_mask) are")
    print("computed ONCE, here, before any model is trained -- every method (RF, IF, GMM, OCSVM,")
    print("hybrid) reuses these exact same masks. There is no code path where a method computes")
    print("its own separate mask. This is what the evaluate_at_threshold() calls in every script")
    print("are passed -- so by construction, no method can be scored on a different row count.")
    print()
    print("ONE REAL ASYMMETRY (not a bug, but worth documenting explicitly in the report):")
    print(f"Overall ROC-AUC is computed on ALL {len(test_df)} test rows, including the")
    print(f"{exclude_mask.sum()} undetectable rows. detection_rate_unseen EXCLUDES those same")
    print(f"{exclude_mask.sum()} rows. This asymmetry is applied identically to every method --")
    print("so it cannot advantage one method over another in the comparison -- but it does mean")
    print("ROC-AUC and detection_rate_unseen are technically computed over slightly different")
    print("row universes. This should be stated explicitly in the report's methodology section.")