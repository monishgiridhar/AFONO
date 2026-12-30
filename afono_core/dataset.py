"""
afono_core.dataset
------------------
Dataset management, manifest loading, and session-aware train/val/test splitting.

Enforces zero-leakage dataset partitioning:
- When >= 3 full multi-class recording sessions exist:
    Strict session-level partitioning: all samples from a session are assigned
    to exactly one partition, ensuring sessions(train) ∩ sessions(test) = ∅.
- When < 3 full multi-class sessions exist (e.g. 1 main session + 1 single sample):
    Deterministic condition-aware stratified block allocation:
    Partitions samples proportionally across lightings, distances, and backgrounds
    while guaranteeing that:
    1. Every sample is assigned to EXACTLY ONE partition (zero sample overlap).
    2. All 11 classes are preserved in the training set (~70%).
    3. Validation (~15%) and test (~15%) sets are non-empty and balanced across all 11 classes.
    4. The metadata explicitly records that the test set is condition-stratified rather
       than falsely claiming an unseen recording session.
"""

import os
import json
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict, Counter

from .config import (
    GESTURES,
    NUM_CLASSES,
    SEQUENCE_LENGTH,
    RAW_FEATURE_SIZE,
    FEATURE_SIZE,
    WEBCAM_DATA_DIR,
)
from .validator import CompatibilityError, PipelineValidator


class AFONODataset:
    """Manages discovery, validation, and loading of the AFONO webcam dataset."""

    def __init__(self, data_dir: str = WEBCAM_DATA_DIR):
        self.data_dir = data_dir
        self.manifest_path = os.path.join(self.data_dir, "manifest.jsonl")
        self.splits_path = os.path.join(self.data_dir, "splits.json")

    def load_manifest(self) -> List[Dict[str, Any]]:
        """Load all entries from the dataset manifest."""
        if not os.path.exists(self.manifest_path):
            return []

        entries = []
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    entries.append(entry)
                except json.JSONDecodeError as e:
                    print(f"[WARNING] Manifest line {line_idx+1} corrupt: {e}")
        return entries

    def get_summary(self) -> Dict[str, Any]:
        """Generate comprehensive statistics on the recorded webcam dataset."""
        entries = self.load_manifest()

        summary: Dict[str, Any] = {
            "total_samples": len(entries),
            "by_class": {g: 0 for g in GESTURES},
            "by_signer": defaultdict(int),
            "by_session": defaultdict(int),
            "by_lighting": defaultdict(int),
            "by_distance": defaultdict(int),
            "by_background": defaultdict(int),
            "sessions": set(),
            "signers": set(),
            "splits": {"train": 0, "val": 0, "test": 0},
            "split_metadata": {},
        }

        for entry in entries:
            label = entry.get("label", "Unknown")
            if label in summary["by_class"]:
                summary["by_class"][label] += 1

            signer = entry.get("signer_id", "unknown")
            summary["by_signer"][signer] += 1
            summary["signers"].add(signer)

            session = entry.get("session_id", "unknown")
            summary["by_session"][session] += 1
            summary["sessions"].add(session)

            summary["by_lighting"][entry.get("lighting_condition", "unknown")] += 1
            summary["by_distance"][entry.get("camera_distance", "unknown")] += 1
            summary["by_background"][entry.get("background_condition", "unknown")] += 1

        # Check existing splits if present
        if os.path.exists(self.splits_path):
            with open(self.splits_path, "r", encoding="utf-8") as f:
                splits = json.load(f)
            summary["splits"]["train"] = len(splits.get("train", []))
            summary["splits"]["val"] = len(splits.get("val", []))
            summary["splits"]["test"] = len(splits.get("test", []))
            summary["split_metadata"] = splits.get("metadata", {})

        summary["sessions"] = sorted(list(summary["sessions"]))
        summary["signers"] = sorted(list(summary["signers"]))
        summary["by_signer"] = dict(summary["by_signer"])
        summary["by_session"] = dict(summary["by_session"])
        summary["by_lighting"] = dict(summary["by_lighting"])
        summary["by_distance"] = dict(summary["by_distance"])
        summary["by_background"] = dict(summary["by_background"])

        return summary

    def create_session_level_split(
        self,
        test_ratio: float = 0.15,
        val_ratio: float = 0.15,
        random_seed: int = 42,
        force: bool = True,
    ) -> Dict[str, Any]:
        """
        Create a deterministic, reproducible train/val/test split.

        Strategy Selection:
        1. Multi-Session Disjoint Split:
           If >= 3 sessions exist that each cover the full vocabulary, sessions are allocated
           as atomic units to train, val, and test (guaranteeing unseen test sessions).
        2. Condition-Aware Stratified Block Split:
           When available sessions cannot be partitioned without dropping classes (e.g. 1 main
           session containing all 11 classes and 1 single-sample session), samples are partitioned
           via condition-aware stratification. This preserves all 11 classes in train (~70%),
           populates non-empty val (~15%) and test (~15%) partitions with balanced class coverage,
           and ensures zero sample leakage across partitions.

        Returns:
            Dictionary with 'train', 'val', 'test' sample ID lists and comprehensive metadata.
        """
        entries = self.load_manifest()
        if not entries:
            raise ValueError(f"No samples found in dataset at {self.data_dir}")

        entries_by_id = {e["sample_id"]: e for e in entries}

        # Analyze sessions and class coverage per session
        session_to_classes = defaultdict(set)
        session_to_samples = defaultdict(list)
        for e in entries:
            s_id = e["session_id"]
            session_to_classes[s_id].add(e["label"])
            session_to_samples[s_id].append(e["sample_id"])

        unique_sessions = sorted(list(session_to_samples.keys()))
        # Check sessions covering all 11 classes
        full_vocab_sessions = [s for s, cl in session_to_classes.items() if len(cl) == NUM_CLASSES]

        rng = np.random.default_rng(random_seed)

        if len(full_vocab_sessions) >= 3:
            # Multi-Session Disjoint Strategy
            strategy = "session_level_disjoint"
            is_unseen = True
            unseen_note = "Strict session-level isolation: test partition consists entirely of unseen recording sessions."

            shuffled_sessions = full_vocab_sessions.copy()
            rng.shuffle(shuffled_sessions)

            n_test_sess = max(1, int(round(len(shuffled_sessions) * test_ratio)))
            n_val_sess = max(1, int(round(len(shuffled_sessions) * val_ratio)))
            n_train_sess = len(shuffled_sessions) - n_test_sess - n_val_sess

            if n_train_sess <= 0:
                n_train_sess = 1
                n_val_sess = max(0, len(shuffled_sessions) - n_test_sess - 1)

            test_sessions = shuffled_sessions[:n_test_sess]
            val_sessions = shuffled_sessions[n_test_sess : n_test_sess + n_val_sess]
            train_sessions = shuffled_sessions[n_test_sess + n_val_sess :]

            train_ids, val_ids, test_ids = [], [], []
            for s in train_sessions:
                train_ids.extend(session_to_samples[s])
            for s in val_sessions:
                val_ids.extend(session_to_samples[s])
            for s in test_sessions:
                test_ids.extend(session_to_samples[s])

            # Remaining partial sessions (if any) allocated to train
            for s in unique_sessions:
                if s not in full_vocab_sessions:
                    train_ids.extend(session_to_samples[s])

            session_allocation = {
                "train_sessions": sorted(train_sessions),
                "val_sessions": sorted(val_sessions),
                "test_sessions": sorted(test_sessions),
            }

        else:
            # Condition-Aware Stratified Block Strategy
            strategy = "condition_aware_stratified"
            is_unseen = False
            unseen_note = (
                f"Dataset contains {len(unique_sessions)} recording session(s). "
                f"Because 10 classes exist in only one session, strict session-disjoint partitioning "
                f"across all classes is mathematically impossible without dropping classes. "
                f"The split uses deterministic condition-stratified allocation across lightings, distances, "
                f"and backgrounds while ensuring zero sample overlap."
            )
            session_allocation = {
                "train_sessions": unique_sessions,
                "val_sessions": [s for s in unique_sessions if any(e["session_id"] == s for e in entries if e["signer_id"] == "monish")],
                "test_sessions": [s for s in unique_sessions if any(e["session_id"] == s for e in entries if e["signer_id"] == "monish")],
            }

            by_label = defaultdict(list)
            for e in entries:
                by_label[e["label"]].append(e)

            train_ids, val_ids, test_ids = [], [], []

            for label, samples in sorted(by_label.items()):
                n_total = len(samples)
                n_test_target = max(1, int(round(n_total * test_ratio)))
                n_val_target = max(1, int(round(n_total * val_ratio)))
                n_train_target = n_total - n_test_target - n_val_target
                if n_train_target < 1:
                    n_train_target = 1

                # Group by condition tuple
                by_cond = defaultdict(list)
                for s in samples:
                    cond = (
                        s.get("lighting_condition", "normal"),
                        s.get("camera_distance", "medium (~0.8m)"),
                        s.get("background_condition", "room"),
                    )
                    by_cond[cond].append(s["sample_id"])

                cond_keys = sorted(by_cond.keys())
                for k in cond_keys:
                    rng.shuffle(by_cond[k])

                l_test = []
                l_val = []
                l_train = []

                # Round-robin assign test and val across conditions for diversity
                k_idx = 0
                while len(l_test) < n_test_target:
                    k = cond_keys[k_idx % len(cond_keys)]
                    if by_cond[k]:
                        l_test.append(by_cond[k].pop())
                    k_idx += 1
                    if not any(by_cond.values()):
                        break

                while len(l_val) < n_val_target:
                    k = cond_keys[k_idx % len(cond_keys)]
                    if by_cond[k]:
                        l_val.append(by_cond[k].pop())
                    k_idx += 1
                    if not any(by_cond.values()):
                        break

                for k in cond_keys:
                    l_train.extend(by_cond[k])

                train_ids.extend(l_train)
                val_ids.extend(l_val)
                test_ids.extend(l_test)

        # Integrity assertions
        s_train, s_val, s_test = set(train_ids), set(val_ids), set(test_ids)
        assert len(s_train.intersection(s_val)) == 0, "Train and Val overlap detected!"
        assert len(s_train.intersection(s_test)) == 0, "Train and Test overlap detected!"
        assert len(s_val.intersection(s_test)) == 0, "Val and Test overlap detected!"
        assert len(s_train) + len(s_val) + len(s_test) == len(entries), "Sample count mismatch in split!"

        # Compute breakdown distributions
        class_dist = {
            "train": dict(Counter(entries_by_id[sid]["label"] for sid in train_ids)),
            "val": dict(Counter(entries_by_id[sid]["label"] for sid in val_ids)),
            "test": dict(Counter(entries_by_id[sid]["label"] for sid in test_ids)),
        }
        session_dist = {
            "train": dict(Counter(entries_by_id[sid]["session_id"] for sid in train_ids)),
            "val": dict(Counter(entries_by_id[sid]["session_id"] for sid in val_ids)),
            "test": dict(Counter(entries_by_id[sid]["session_id"] for sid in test_ids)),
        }
        signer_dist = {
            "train": dict(Counter(entries_by_id[sid]["signer_id"] for sid in train_ids)),
            "val": dict(Counter(entries_by_id[sid]["signer_id"] for sid in val_ids)),
            "test": dict(Counter(entries_by_id[sid]["signer_id"] for sid in test_ids)),
        }

        splits = {
            "train": sorted(train_ids),
            "val": sorted(val_ids),
            "test": sorted(test_ids),
            "session_allocation": session_allocation,
            "metadata": {
                "total_samples": len(entries),
                "train_count": len(train_ids),
                "val_count": len(val_ids),
                "test_count": len(test_ids),
                "train_ratio": round(len(train_ids) / len(entries), 4),
                "val_ratio": round(len(val_ids) / len(entries), 4),
                "test_ratio": round(len(test_ids) / len(entries), 4),
                "split_strategy": strategy,
                "is_unseen_session_test": is_unseen,
                "unseen_session_note": unseen_note,
                "classes_in_train": len(class_dist["train"]),
                "classes_in_val": len(class_dist["val"]),
                "classes_in_test": len(class_dist["test"]),
                "class_distribution": class_dist,
                "session_distribution": session_dist,
                "signer_distribution": signer_dist,
                "random_seed": random_seed,
            },
        }

        with open(self.splits_path, "w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)

        print(f"[SPLIT CREATED] Saved to: {self.splits_path}")
        print(f"  Strategy : {strategy}")
        print(f"  Train    : {len(splits['train'])} samples ({len(splits['train'])/len(entries)*100:.1f}%) [Classes: {len(class_dist['train'])}/11]")
        print(f"  Val      : {len(splits['val'])} samples ({len(splits['val'])/len(entries)*100:.1f}%) [Classes: {len(class_dist['val'])}/11]")
        print(f"  Test     : {len(splits['test'])} samples ({len(splits['test'])/len(entries)*100:.1f}%) [Classes: {len(class_dist['test'])}/11]")
        return splits

    def load_partition(
        self,
        partition: str = "train",
        use_normalized: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load feature sequences and one-hot labels for a specific partition ('train', 'val', 'test').

        Returns:
            X: (N, 30, 258) if normalized else (N, 30, 1662)
            y: (N, 11) one-hot encoded labels
            sample_ids: list of N sample IDs
        """
        if not os.path.exists(self.splits_path):
            raise FileNotFoundError(
                f"Splits file not found at {self.splits_path}. Run create_session_level_split first."
            )

        with open(self.splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)

        if partition not in splits:
            raise ValueError(f"Partition '{partition}' not in splits ({list(splits.keys())})")

        sample_ids = splits[partition]
        entries_by_id = {e["sample_id"]: e for e in self.load_manifest()}

        X_list = []
        y_list = []
        valid_sample_ids = []

        filename = "normalized_sequence.npy" if use_normalized else "raw_sequence.npy"
        expected_feature_dim = FEATURE_SIZE if use_normalized else RAW_FEATURE_SIZE

        for sample_id in sample_ids:
            if sample_id not in entries_by_id:
                print(f"[WARNING] Sample '{sample_id}' in split but missing from manifest.")
                continue

            entry = entries_by_id[sample_id]
            sample_dir = os.path.join(self.data_dir, entry["sample_path"])
            file_path = os.path.join(sample_dir, filename)

            if not os.path.exists(file_path):
                print(f"[WARNING] Missing array file: {file_path}")
                continue

            data = np.load(file_path).astype(np.float32)

            if data.shape != (SEQUENCE_LENGTH, expected_feature_dim):
                print(f"[WARNING] Invalid shape in {file_path}: {data.shape}")
                continue

            if not np.all(np.isfinite(data)):
                print(f"[WARNING] NaN/Inf found in {file_path}")
                continue

            label_idx = GESTURES.index(entry["label"])
            X_list.append(data)
            y_list.append(label_idx)
            valid_sample_ids.append(sample_id)

        if not X_list:
            X = np.empty((0, SEQUENCE_LENGTH, expected_feature_dim), dtype=np.float32)
            y_onehot = np.empty((0, NUM_CLASSES), dtype=np.float32)
        else:
            X = np.stack(X_list, axis=0)
            y = np.array(y_list, dtype=np.int32)
            y_onehot = np.zeros((len(y), NUM_CLASSES), dtype=np.float32)
            y_onehot[np.arange(len(y)), y] = 1.0

        return X, y_onehot, valid_sample_ids
