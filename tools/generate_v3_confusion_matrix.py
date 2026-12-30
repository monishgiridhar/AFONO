"""
generate_v3_confusion_matrix.py
--------------------------------
Generates the publication-quality academic confusion matrix for AFONO V3 LSTM model.
Saves to reports/v3_confusion_matrix.png and prints the matrix to terminal.
"""

import os
import sys
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import GESTURES, NUM_CLASSES
from afono_core.dataset import AFONODataset

# 1. Target Class Order
EXPECTED_CLASS_ORDER = [
    "Accident",
    "Allergy",
    "Doctor",
    "Hello",
    "Help",
    "Love",
    "Money",
    "Pain",
    "Police",
    "Thank_you",
    "Wait",
]
assert GESTURES == EXPECTED_CLASS_ORDER, f"Class order mismatch: {GESTURES} vs {EXPECTED_CLASS_ORDER}"

print("=" * 80)
print("  AFONO V3 CONFUSION MATRIX GENERATOR (HELD-OUT TEST SET)")
print("=" * 80)

# 2. Re-create the exact 44-sample held-out test split
dataset = AFONODataset(data_dir=os.path.join(REPO_ROOT, "data", "webcam_dataset"))
all_entries = dataset.load_manifest()

# Filter out the recent 20261102 session samples so we evaluate on the exact 276-sample split
orig_entries = [
    e for e in all_entries
    if not e["sample_id"].startswith("Allergy_monish_20261102")
    and not e["sample_id"].startswith("Doctor_monish_20261102")
]
print(f"[INFO] Loaded {len(orig_entries)} original baseline samples (25 per class + 1 legacy).")

test_ratio = 0.15
val_ratio = 0.15
random_seed = 42
rng = np.random.default_rng(random_seed)

by_label = defaultdict(list)
for e in orig_entries:
    by_label[e["label"]].append(e)

train_ids, val_ids, test_ids = [], [], []

for label, samples in sorted(by_label.items()):
    n_total = len(samples)
    n_test_target = max(1, int(round(n_total * test_ratio)))
    n_val_target = max(1, int(round(n_total * val_ratio)))
    n_train_target = n_total - n_test_target - n_val_target
    if n_train_target < 1:
        n_train_target = 1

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

print(f"[INFO] Exact held-out partitions: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")
assert len(test_ids) == 44, f"Expected 44 test samples, got {len(test_ids)}"

# 3. Load Normalized Test Sequences
entries_by_id = {e["sample_id"]: e for e in orig_entries}
X_test_list = []
y_test_list = []
for sid in test_ids:
    e = entries_by_id[sid]
    sample_dir = os.path.join(dataset.data_dir, e["sample_path"])
    file_path = os.path.join(sample_dir, "normalized_sequence.npy")
    data = np.load(file_path).astype(np.float32)
    X_test_list.append(data)
    y_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    y_vec[GESTURES.index(e["label"])] = 1.0
    y_test_list.append(y_vec)

X_test = np.array(X_test_list, dtype=np.float32)
y_test = np.array(y_test_list, dtype=np.float32)

# 4. Load Frozen V3 Model & Predict
v3_model_path = os.path.join(REPO_ROOT, "models", "isl_lstm_v3.h5")
print(f"[INFO] Loading frozen V3 model: {v3_model_path}")
model = tf.keras.models.load_model(v3_model_path)

y_prob = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_prob, axis=1)
y_true = np.argmax(y_test, axis=1)

# 5. Compute Confusion Matrix via sklearn
cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

# 6. Verification Checks
total_samples = int(np.sum(cm))
diagonal_sum = int(np.trace(cm))
accuracy_pct = (diagonal_sum / total_samples) * 100.0

print("\n" + "=" * 80)
print("  VERIFICATION CHECKS")
print("=" * 80)
print(f"1. Total matrix sum: {total_samples} (Expected: 44)")
assert total_samples == 44, f"Matrix sum mismatch: {total_samples} != 44"

print(f"2. Diagonal sum (correct): {diagonal_sum} (Expected: 43)")
assert diagonal_sum == 43, f"Diagonal sum mismatch: {diagonal_sum} != 43"

print(f"3. Overall accuracy: {accuracy_pct:.2f}% (Expected: 97.73%)")
assert round(accuracy_pct, 2) == 97.73, f"Accuracy mismatch: {accuracy_pct:.2f}%"

# Verify off-diagonal errors
off_diagonal_errors = []
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        if i != j and cm[i, j] > 0:
            off_diagonal_errors.append((GESTURES[i], GESTURES[j], int(cm[i, j])))

print(f"4. Off-diagonal errors: {off_diagonal_errors}")
assert len(off_diagonal_errors) == 1, f"Expected exactly 1 error, found {len(off_diagonal_errors)}"
assert off_diagonal_errors[0] == ("Money", "Hello", 1), f"Unexpected error: {off_diagonal_errors[0]}"
print("   -> ONLY off-diagonal error is: Money -> Hello (count = 1). Verified!")

# Verify Macro Metrics
report = classification_report(y_true, y_pred, target_names=GESTURES, output_dict=True, digits=4)
macro_p = report["macro avg"]["precision"] * 100
macro_r = report["macro avg"]["recall"] * 100
macro_f1 = report["macro avg"]["f1-score"] * 100
print(f"5. Macro Precision: {macro_p:.2f}% (Expected: 98.18%)")
print(f"6. Macro Recall:    {macro_r:.2f}% (Expected: 97.73%)")
print(f"7. Macro F1-Score:  {macro_f1:.2f}% (Expected: 97.69%)")

# 7. Print Exact 11x11 Matrix in Terminal
print("\n" + "=" * 80)
print("  EXACT 11x11 CONFUSION MATRIX (True Label on rows, Predicted on columns)")
print("=" * 80)

# Format table
col_labels = [g[:5] for g in GESTURES]  # 5-char abbr for column header
header_str = "True \\ Pred   | " + " ".join(f"{g:>6}" for g in GESTURES)
print(header_str)
print("-" * len(header_str))
for i, g in enumerate(GESTURES):
    row_str = f"{g:<13} | " + " ".join(f"{cm[i, j]:>6}" for j in range(NUM_CLASSES))
    print(row_str)
print("-" * len(header_str))

# 8. Create High-Resolution Academic Plot Suitable for PPT
reports_dir = os.path.join(REPO_ROOT, "reports")
os.makedirs(reports_dir, exist_ok=True)
png_path = os.path.join(reports_dir, "v3_confusion_matrix.png")

# Setup Matplotlib styling for high-contrast academic presentation
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.labelweight": "bold",
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

fig, ax = plt.subplots(figsize=(10.5, 9), dpi=300)

# Academic Blues colormap
cmap = plt.cm.Blues
im = ax.imshow(cm, interpolation="nearest", cmap=cmap)

# Colorbar with academic styling
cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.ax.set_ylabel("Sample Count", rotation=-90, va="bottom", fontsize=11, fontweight="bold")
cbar.set_ticks(range(0, int(cm.max()) + 1))

# Ticks & Labels
ax.set_xticks(np.arange(NUM_CLASSES))
ax.set_yticks(np.arange(NUM_CLASSES))
ax.set_xticklabels(GESTURES, rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticklabels(GESTURES)

# Axes Labels & Title
ax.set_xlabel("Predicted Label", fontsize=13, fontweight="bold", labelpad=10)
ax.set_ylabel("True Label", fontsize=13, fontweight="bold", labelpad=10)
ax.set_title(
    "AFONO V3 LSTM -- 11-Class Confusion Matrix\n"
    r"Held-Out Test Partition ($N=44$, Accuracy = $97.73\%$, Macro F1 = $97.69\%$)",
    fontsize=14,
    fontweight="bold",
    pad=15,
)

# Overlay numeric counts in every cell
thresh = cm.max() / 2.0
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        val = cm[i, j]
        is_error = (i != j and val > 0)
        
        # Color coding: text contrast
        if val > thresh:
            text_color = "white"
        elif is_error:
            text_color = "#c0392b"  # Deep red for error highlight
        else:
            text_color = "#1a252f" if val > 0 else "#95a5a6"
            
        weight = "bold" if (val > 0) else "normal"
        fontsize = 13 if val > 0 else 10
        
        ax.text(
            j,
            i,
            f"{val}",
            ha="center",
            va="center",
            color=text_color,
            fontsize=fontsize,
            fontweight=weight,
        )

# Subtle grid lines between cells
ax.set_xticks(np.arange(NUM_CLASSES + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(NUM_CLASSES + 1) - 0.5, minor=True)
ax.grid(which="minor", color="#e2e8f0", linestyle="-", linewidth=1.5)
ax.tick_params(which="minor", bottom=False, left=False)

# Add clean academic footnote / caption
fig.text(
    0.5,
    0.01,
    "Note: 43/44 correct predictions. Single off-diagonal error: 1 sample of 'Money' predicted as 'Hello'.",
    ha="center",
    fontsize=10.5,
    style="italic",
    color="#475569",
)

plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"\n[SUCCESS] Confusion matrix plot successfully saved to: {png_path}")
print(f"File size: {os.path.getsize(png_path):,} bytes")
