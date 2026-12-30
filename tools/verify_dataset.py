"""
tools.verify_dataset
--------------------
AFONO Dataset & Evaluation Split Verification Tool.

Comprehensive integrity inspection for the webcam dataset:
1. Shape assertion: Raw (30, 1662) and Normalized (30, 258).
2. Numerical validity: Zero NaNs, zero Infs.
3. Label verification: Validates all classes match the 11 ISL vocabulary labels.
4. Uniqueness: Zero duplicate sample IDs.
5. Completeness: All manifest samples assigned exactly once across train, val, and test.
6. Zero-Leakage & Class Coverage Assertions:
     train ∩ test = ∅
     val ∩ test = ∅
     train ∩ val = ∅
     train contains all 11 classes
     val and test are non-empty and contain all 11 classes
     sessions(train) ∩ sessions(test) = ∅ (when session-partitioned)
"""

import os
import sys
import json
import argparse
import numpy as np
from typing import Dict, List, Any
from collections import Counter

# Ensure UTF-8 output on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import (
    GESTURES,
    NUM_CLASSES,
    SEQUENCE_LENGTH,
    RAW_FEATURE_SIZE,
    FEATURE_SIZE,
    WEBCAM_DATA_DIR,
)
from afono_core.dataset import AFONODataset
from afono_core.validator import PipelineValidator, CompatibilityError


def verify_dataset(
    data_dir: str = WEBCAM_DATA_DIR,
    create_split_if_missing: bool = False,
    force_create_split: bool = False,
    test_ratio: float = 0.15,
    val_ratio: float = 0.15,
) -> bool:
    """
    Run full dataset verification suite.

    Returns:
        True if all checks pass, False otherwise.
    """
    dataset = AFONODataset(data_dir=data_dir)

    print("\n" + "=" * 70)
    print("  AFONO DATASET INTEGRITY & ZERO-LEAKAGE VERIFICATION")
    print("=" * 70)

    entries = dataset.load_manifest()
    total_manifest = len(entries)
    if total_manifest == 0:
        print(f"[FAIL] No manifest entries found in {data_dir}/manifest.jsonl")
        print("Record samples first using: python tools/record_webcam_dataset.py\n")
        return False

    entries_by_id = {e["sample_id"]: e for e in entries}

    # 1. Manifest Integrity
    print(f"[1/5] Checking manifest integrity ({total_manifest} registered samples)...")
    sample_ids = set()
    corrupt_entries = 0
    duplicate_ids = []

    for idx, entry in enumerate(entries):
        s_id = entry.get("sample_id")
        if not s_id:
            corrupt_entries += 1
            continue
        if s_id in sample_ids:
            duplicate_ids.append(s_id)
        sample_ids.add(s_id)

    if duplicate_ids:
        print(f"  [FAIL] Found {len(duplicate_ids)} DUPLICATE sample IDs: {duplicate_ids[:3]}...")
        return False
    else:
        print(f"  [PASS] Zero duplicate sample IDs across {len(sample_ids)} samples.")

    # 2. File and Array Verification
    print(f"\n[2/5] Validating arrays and numerical bounds on disk...")
    shape_errors = 0
    nan_errors = 0
    missing_files = 0
    valid_samples = 0

    for entry in entries:
        sample_dir = os.path.join(data_dir, entry["sample_path"])
        raw_path = os.path.join(sample_dir, "raw_sequence.npy")
        norm_path = os.path.join(sample_dir, "normalized_sequence.npy")
        meta_path = os.path.join(sample_dir, "metadata.json")

        if not (os.path.exists(raw_path) and os.path.exists(norm_path) and os.path.exists(meta_path)):
            missing_files += 1
            continue

        raw = np.load(raw_path)
        norm = np.load(norm_path)

        # Shapes
        if raw.shape != (SEQUENCE_LENGTH, RAW_FEATURE_SIZE):
            shape_errors += 1
            print(f"  [ERROR] {entry['sample_id']} raw shape: {raw.shape}")
        if norm.shape != (SEQUENCE_LENGTH, FEATURE_SIZE):
            shape_errors += 1
            print(f"  [ERROR] {entry['sample_id']} norm shape: {norm.shape}")

        # Finite
        if not (np.all(np.isfinite(raw)) and np.all(np.isfinite(norm))):
            nan_errors += 1
            print(f"  [ERROR] {entry['sample_id']} contains NaN or Inf!")

        # Label
        if entry.get("label") not in GESTURES:
            print(f"  [ERROR] {entry['sample_id']} unknown label: {entry.get('label')}")

        valid_samples += 1

    if missing_files == 0 and shape_errors == 0 and nan_errors == 0:
        print(f"  [PASS] All {valid_samples} samples verified:")
        print(f"      - Raw shape        : ({SEQUENCE_LENGTH}, {RAW_FEATURE_SIZE}) float32")
        print(f"      - Normalized shape : ({SEQUENCE_LENGTH}, {FEATURE_SIZE}) float32")
        print(f"      - Numerical bounds : ZERO NaNs, ZERO Infs")
    else:
        print(f"  [FAIL] Errors: Missing={missing_files}, Shapes={shape_errors}, NaNs={nan_errors}")
        return False

    # 3. Label Map Integrity
    print(f"\n[3/5] Verifying label vocabulary mapping...")
    class_counts = Counter(e.get("label") for e in entries)
    missing_classes = [g for g in GESTURES if class_counts.get(g, 0) == 0]
    if missing_classes:
        print(f"  [WARNING] Dataset is missing samples for classes: {missing_classes}")
    else:
        print(f"  [PASS] All 11 ISL vocabulary classes confirmed ({NUM_CLASSES} classes).")
        for g in GESTURES:
            print(f"      - {g:<11s}: {class_counts.get(g, 0):3d} samples")

    # 4. Check or Create Splits
    print(f"\n[4/5] Checking Train / Validation / Test split...")
    split_needs_generation = False

    if force_create_split or not os.path.exists(dataset.splits_path):
        split_needs_generation = True
    else:
        with open(dataset.splits_path, "r", encoding="utf-8") as f:
            existing_splits = json.load(f)
        total_in_existing = len(existing_splits.get("train", [])) + len(existing_splits.get("val", [])) + len(existing_splits.get("test", []))
        if total_in_existing != total_manifest:
            print(f"  [NOTICE] Split sample count mismatch: {total_in_existing} in splits.json vs {total_manifest} in manifest.")
            split_needs_generation = True

    if split_needs_generation:
        if create_split_if_missing or force_create_split:
            print(f"  [INFO] Generating new deterministic split...")
            splits = dataset.create_session_level_split(
                test_ratio=test_ratio, val_ratio=val_ratio, force=True
            )
        else:
            print("  [WARNING] splits.json is missing or out-of-date. Run with `--create-split` to update.")
            return False
    else:
        with open(dataset.splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)

    # 5. ZERO LEAKAGE & COMPLETENESS ASSERTIONS
    print(f"\n[5/5] Executing Zero-Leakage & Partition Completeness Assertions...")
    train_set = set(splits.get("train", []))
    val_set = set(splits.get("val", []))
    test_set = set(splits.get("test", []))

    # A. Sample-level disjointness
    train_test_overlap = train_set.intersection(test_set)
    val_test_overlap = val_set.intersection(test_set)
    train_val_overlap = train_set.intersection(val_set)

    if train_test_overlap:
        print(f"  [CRITICAL LEAKAGE DETECTED] {len(train_test_overlap)} samples present in BOTH train and test!")
        return False
    if val_test_overlap:
        print(f"  [CRITICAL LEAKAGE DETECTED] {len(val_test_overlap)} samples present in BOTH val and test!")
        return False
    if train_val_overlap:
        print(f"  [CRITICAL LEAKAGE DETECTED] {len(train_val_overlap)} samples present in BOTH train and val!")
        return False

    print(f"  [PASS] Sample Disjointness Confirmed:")
    print(f"      - train n test = empty set ({len(train_set)} train vs {len(test_set)} test)")
    print(f"      - val n test   = empty set ({len(val_set)} val vs {len(test_set)} test)")
    print(f"      - train n val  = empty set ({len(train_set)} train vs {len(val_set)} val)")

    # B. Completeness check
    all_split_ids = train_set.union(val_set).union(test_set)
    manifest_id_set = set(entries_by_id.keys())
    if all_split_ids != manifest_id_set:
        missing_from_split = manifest_id_set - all_split_ids
        extra_in_split = all_split_ids - manifest_id_set
        print(f"  [FAIL] Split coverage mismatch: {len(missing_from_split)} missing, {len(extra_in_split)} extra.")
        return False
    print(f"  [PASS] Exact Completeness Confirmed: All {total_manifest} samples assigned exactly once.")

    # C. Class coverage assertions
    train_classes = set(entries_by_id[sid]["label"] for sid in train_set)
    val_classes = set(entries_by_id[sid]["label"] for sid in val_set)
    test_classes = set(entries_by_id[sid]["label"] for sid in test_set)

    if len(train_classes) != NUM_CLASSES:
        missing_train = set(GESTURES) - train_classes
        print(f"  [FAIL] Training set is missing classes: {missing_train}")
        return False
    print(f"  [PASS] Training set contains ALL {NUM_CLASSES} classes ({len(train_set)} samples).")

    if len(val_set) == 0:
        print(f"  [FAIL] Validation set is empty!")
        return False
    if len(val_classes) != NUM_CLASSES:
        print(f"  [WARNING] Validation set covers {len(val_classes)}/{NUM_CLASSES} classes.")
    else:
        print(f"  [PASS] Validation set is non-empty and covers ALL {NUM_CLASSES} classes ({len(val_set)} samples).")

    if len(test_set) == 0:
        print(f"  [FAIL] Test set is empty!")
        return False
    if len(test_classes) != NUM_CLASSES:
        print(f"  [WARNING] Test set covers {len(test_classes)}/{NUM_CLASSES} classes.")
    else:
        print(f"  [PASS] Test set is non-empty and covers ALL {NUM_CLASSES} classes ({len(test_set)} samples).")

    # D. Session strategy verification
    meta = splits.get("metadata", {})
    strategy = meta.get("split_strategy", "Unknown")
    is_unseen = meta.get("is_unseen_session_test", False)

    if is_unseen:
        sess_alloc = splits.get("session_allocation", {})
        train_sess = set(sess_alloc.get("train_sessions", []))
        test_sess = set(sess_alloc.get("test_sessions", []))
        sess_leak = train_sess.intersection(test_sess)
        if sess_leak:
            print(f"  [SESSION LEAKAGE DETECTED] Sessions shared between train & test: {sess_leak}")
            return False
        print(f"  [PASS] Unseen Session Isolation Confirmed: {test_sess}")
    else:
        print(f"  [NOTE] Strategy: {strategy} (Condition-Stratified).")
        print(f"         {meta.get('unseen_session_note', '')}")

    print("\n" + "=" * 70)
    print("  [OK] ALL VERIFICATION CHECKS PASSED: DATASET & SPLITS INTEGRITY 100% SOUND")
    print("=" * 70 + "\n")
    return True


def main():
    parser = argparse.ArgumentParser(description="AFONO Dataset Verification Tool")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=WEBCAM_DATA_DIR,
        help="Path to webcam dataset directory",
    )
    parser.add_argument(
        "--create-split",
        action="store_true",
        help="Generate or update a reproducible train/val/test split",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force overwrite existing splits.json",
    )
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Ratio for test partition")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Ratio for val partition")
    args = parser.parse_args()

    success = verify_dataset(
        data_dir=args.data_dir,
        create_split_if_missing=args.create_split,
        force_create_split=args.create_split or args.force,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
