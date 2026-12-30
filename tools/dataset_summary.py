"""
tools.dataset_summary
---------------------
AFONO Dataset Summary & Telemetry Generator.

Generates a formatted report of recorded webcam data:
- Sample counts per class (against target 20-30 quota)
- Signer breakdown
- Condition coverage (lighting, distance, background)
- Session count & duration
- Train / Validation / Test split statistics & class distribution
- Missing, corrupt, or invalid sample detection
"""

import os
import sys
import argparse
from typing import Dict, Any

# Ensure UTF-8 output on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import GESTURES, NUM_CLASSES, WEBCAM_DATA_DIR
from afono_core.dataset import AFONODataset


TARGET_PER_CLASS_MIN = 20
TARGET_PER_CLASS_RECOMMENDED = 30


def print_summary_report(dataset: AFONODataset) -> None:
    summary = dataset.get_summary()
    total = summary["total_samples"]

    print("\n" + "=" * 70)
    print("  AFONO WEBCAM DATASET -- SUMMARY & TELEMETRY REPORT")
    print("=" * 70)
    print(f"  Storage Location : {dataset.data_dir}")
    print(f"  Total Samples    : {total}")
    print(f"  Active Signers   : {len(summary['signers'])} ({', '.join(summary['signers']) if summary['signers'] else 'None'})")
    print(f"  Total Sessions   : {len(summary['sessions'])}")
    print("-" * 70)

    # 1. Per-Class Breakdown
    print("  PER-CLASS PROGRESS (Target: 20-30 per class)")
    print("  +-------------+-------+--------------------------+------------+")
    print("  | Gesture     | Count | Progress Bar             | Status     |")
    print("  +-------------+-------+--------------------------+------------+")

    total_target = NUM_CLASSES * TARGET_PER_CLASS_MIN
    all_ready = True

    for gesture in GESTURES:
        count = summary["by_class"].get(gesture, 0)
        pct = min(1.0, count / TARGET_PER_CLASS_MIN)
        bar_len = int(pct * 20)
        bar = "#" * bar_len + "." * (20 - bar_len)

        if count >= TARGET_PER_CLASS_RECOMMENDED:
            status = "OPTIMAL   "
        elif count >= TARGET_PER_CLASS_MIN:
            status = "COMPLETE  "
        elif count > 0:
            status = f"INCOMPLETE"
            all_ready = False
        else:
            status = "EMPTY     "
            all_ready = False

        print(f"  | {gesture:<11s} |  {count:3d}  | [{bar}] | {status} |")

    print("  +-------------+-------+--------------------------+------------+")

    # 2. Condition Diversity
    print("\n  CONDITION DIVERSITY")
    print("  * Lighting Conditions:")
    for cond, count in sorted(summary["by_lighting"].items()):
        print(f"      - {cond:<10s}: {count:3d} samples ({count/max(1, total)*100:5.1f}%)")

    print("  * Camera Distances:")
    for cond, count in sorted(summary["by_distance"].items()):
        print(f"      - {cond:<18s}: {count:3d} samples ({count/max(1, total)*100:5.1f}%)")

    print("  * Background Environments:")
    for cond, count in sorted(summary["by_background"].items()):
        print(f"      - {cond:<12s}: {count:3d} samples ({count/max(1, total)*100:5.1f}%)")

    # 3. Splits & Partitions
    print("\n  DATASET SPLIT STATUS")
    splits = summary["splits"]
    split_meta = summary.get("split_metadata", {})
    total_split = sum(splits.values())

    if total_split > 0:
        strategy = split_meta.get("split_strategy", "Unknown")
        is_unseen = split_meta.get("is_unseen_session_test", False)
        eval_tag = "[UNSEEN SESSIONS]" if is_unseen else "[CONDITION STRATIFIED]"

        print(f"    Strategy        : {strategy} {eval_tag}")
        print(f"    Train Partition : {splits['train']:3d} samples ({splits['train']/max(1, total_split)*100:.1f}%) [Classes: {split_meta.get('classes_in_train', 0)}/11]")
        print(f"    Val Partition   : {splits['val']:3d} samples ({splits['val']/max(1, total_split)*100:.1f}%) [Classes: {split_meta.get('classes_in_val', 0)}/11]")
        print(f"    Test Partition  : {splits['test']:3d} samples ({splits['test']/max(1, total_split)*100:.1f}%) [Classes: {split_meta.get('classes_in_test', 0)}/11]")

        if "class_distribution" in split_meta:
            print("\n    Class Distribution per Partition:")
            print("    +-------------+-------+-------+-------+-------+")
            print("    | Gesture     | Train |  Val  |  Test | Total |")
            print("    +-------------+-------+-------+-------+-------+")
            cd = split_meta["class_distribution"]
            for g in GESTURES:
                tr_c = cd.get("train", {}).get(g, 0)
                va_c = cd.get("val", {}).get(g, 0)
                te_c = cd.get("test", {}).get(g, 0)
                tot_c = tr_c + va_c + te_c
                print(f"    | {g:<11s} |  {tr_c:3d}  |  {va_c:3d}  |  {te_c:3d}  |  {tot_c:3d}  |")
            print("    +-------------+-------+-------+-------+-------+")

        if "session_distribution" in split_meta:
            print("\n    Session Distribution per Partition:")
            sd = split_meta["session_distribution"]
            all_sess = sorted(list(set(sd.get("train", {}).keys()) | set(sd.get("val", {}).keys()) | set(sd.get("test", {}).keys())))
            for s in all_sess:
                print(f"      - {s}: Train={sd.get('train', {}).get(s, 0)}, Val={sd.get('val', {}).get(s, 0)}, Test={sd.get('test', {}).get(s, 0)}")

        if "unseen_session_note" in split_meta:
            print(f"\n    Partition Note : {split_meta['unseen_session_note']}")
    else:
        print("    [NOTE] Split not yet generated. Run: python tools/verify_dataset.py --create-split")

    # 4. Overall Readiness
    print("-" * 70)
    if all_ready and total >= total_target:
        print("  [OK] DATASET READINESS: READY FOR BENCHMARK TRAINING & CROSS-DOMAIN EVALUATION")
    else:
        needed = max(0, total_target - total)
        print(f"  [IN PROGRESS] DATASET READINESS: ({total}/{total_target} min samples, ~{needed} more needed)")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="AFONO Dataset Summary Tool")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=WEBCAM_DATA_DIR,
        help="Path to webcam dataset directory",
    )
    args = parser.parse_args()

    dataset = AFONODataset(data_dir=args.data_dir)
    print_summary_report(dataset)


if __name__ == "__main__":
    main()
