"""
tools.train_v3
--------------
AFONO V3 LSTM Training Pipeline.

Trained on the AFONO webcam dataset using upper-body normalized features (30, 258).
Preserves existing V1 and V2 models without modification.

Outputs saved to:
- models/isl_lstm_v3.h5
- models/label_map_v3.json
- models/checkpoints_v3/best_model_v3.h5
- models/evaluation_v3/training_history_v3.png
- models/evaluation_v3/metrics_summary_v3.json
"""

import os
import sys
import json
from typing import Tuple, List, Dict
import numpy as np
import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from afono_core.config import (
    GESTURES,
    NUM_CLASSES,
    SEQUENCE_LENGTH,
    FEATURE_SIZE,
    MODELS_DIR,
    LABEL_MAP,
)
from afono_core.dataset import AFONODataset
from afono_core.validator import PipelineValidator


# ==============================================================================
# CONFIGURATION
# ==============================================================================

V3_MODEL_PATH = os.path.join(MODELS_DIR, "isl_lstm_v3.h5")
V3_LABEL_MAP_PATH = os.path.join(MODELS_DIR, "label_map_v3.json")
CHECKPOINT_DIR = os.path.join(MODELS_DIR, "checkpoints_v3")
EVAL_DIR = os.path.join(MODELS_DIR, "evaluation_v3")

BATCH_SIZE = 16
MAX_EPOCHS = 150
LEARNING_RATE = 0.0005


def augment_training_data(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply realistic data augmentation to training sequences only:
    1. Original sequence
    2. Temporal jitter (roll by -2, -1, +1, +2 frames)
    3. Small Gaussian landmark noise (sigma = 0.002)
    4. Combined jitter + noise
    """
    rng = np.random.default_rng(seed)
    X_aug, y_aug = [], []

    for i in range(len(X)):
        orig = X[i].copy()
        label = y[i].copy()

        # 1. Original
        X_aug.append(orig)
        y_aug.append(label)

        # 2. Temporal shift (-2 to +2 frames)
        shift = int(rng.choice([-2, -1, 1, 2]))
        jittered = np.roll(orig, shift, axis=0)
        X_aug.append(jittered.astype(np.float32))
        y_aug.append(label)

        # 3. Small Gaussian noise on coordinates
        noise = rng.normal(0, 0.002, orig.shape).astype(np.float32)
        noisy = orig + noise
        X_aug.append(noisy)
        y_aug.append(label)

        # 4. Subtle scale perturbation (+/- 3%)
        scale_factor = float(rng.uniform(0.97, 1.03))
        scaled = orig * scale_factor
        X_aug.append(scaled.astype(np.float32))
        y_aug.append(label)

    X_out = np.stack(X_aug, axis=0).astype(np.float32)
    y_out = np.stack(y_aug, axis=0).astype(np.float32)
    return X_out, y_out


def build_v3_model(input_shape=(SEQUENCE_LENGTH, FEATURE_SIZE), num_classes=NUM_CLASSES) -> Sequential:
    """Build standardized 2-layer LSTM architecture with regularization."""
    model = Sequential(
        [
            LSTM(64, return_sequences=True, activation="tanh", input_shape=input_shape),
            Dropout(0.3),
            LSTM(64, return_sequences=False, activation="tanh"),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(num_classes, activation="softmax"),
        ],
        name="AFONO_LSTM_V3",
    )

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", color="#2ecc71", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", color="#3498db", linewidth=2)
    axes[0].set_title("AFONO V3 -- Model Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"], label="Train Loss", color="#e74c3c", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss", color="#e67e22", linewidth=2)
    axes[1].set_title("AFONO V3 -- Categorical Cross-Entropy Loss", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "training_history_v3.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[INFO] Training plots saved to: {plot_path}")


def main():
    print("\n" + "=" * 70)
    print("  AFONO V3 MODEL TRAINING -- WEBCAM UPPER-BODY ADAPTATION")
    print("=" * 70)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    # 1. Load Partitions
    dataset = AFONODataset()
    print("\n[1/5] Loading webcam dataset partitions...")
    X_train_raw, y_train_raw, train_ids = dataset.load_partition("train", use_normalized=True)
    X_val, y_val, val_ids = dataset.load_partition("val", use_normalized=True)
    X_test, y_test, test_ids = dataset.load_partition("test", use_normalized=True)

    print(f"  Base Train : {len(X_train_raw)} sequences {X_train_raw.shape}")
    print(f"  Validation : {len(X_val)} sequences {X_val.shape}")
    print(f"  Test       : {len(X_test)} sequences {X_test.shape}")

    # 2. Augment Training Data Only
    print("\n[2/5] Augmenting training set (temporal jitter, noise, scaling)...")
    X_train, y_train = augment_training_data(X_train_raw, y_train_raw, seed=42)
    print(f"  Augmented Train : {len(X_train)} sequences {X_train.shape}")
    print(f"  Validation      : {len(X_val)} sequences (untouched)")
    print(f"  Test            : {len(X_test)} sequences (untouched)")

    # 3. Build Model
    print("\n[3/5] Building AFONO_LSTM_V3 architecture...")
    model = build_v3_model()
    model.summary()

    # Save Label Map
    with open(V3_LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, indent=2)
    print(f"[INFO] V3 label map saved to: {V3_LABEL_MAP_PATH}")

    # 4. Train with Callbacks
    checkpoint_best = os.path.join(CHECKPOINT_DIR, "best_model_v3.h5")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=checkpoint_best, monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5, verbose=1),
    ]

    print("\n[4/5] Training model with EarlyStopping & ModelCheckpoint...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    # 5. Save Final Model
    model.save(V3_MODEL_PATH)
    print(f"\n[INFO] V3 final model saved to: {V3_MODEL_PATH}")

    # Plot history
    plot_history(history, EVAL_DIR)

    # 6. Evaluate on Test Split
    print("\n[5/5] Evaluating on untouched 44-sample test partition...")
    train_loss, train_acc = model.evaluate(X_train_raw, y_train_raw, verbose=0)
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    print("\n" + "=" * 70)
    print("  AFONO V3 TRAINING SUMMARY")
    print("=" * 70)
    print(f"  Train Accuracy (base) : {train_acc * 100:.2f}%  |  Loss: {train_loss:.4f}")
    print(f"  Val Accuracy          : {val_acc * 100:.2f}%  |  Loss: {val_loss:.4f}")
    print(f"  Test Accuracy         : {test_acc * 100:.2f}%  |  Loss: {test_loss:.4f}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
