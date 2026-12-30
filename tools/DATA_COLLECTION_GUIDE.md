# AFONO Webcam Dataset Collection Guide

This guide explains how to collect high-quality, authentic Indian Sign Language (ISL) sequences using the AFONO interactive webcam recorder for cross-domain model evaluation.

---

## 1. Quick Start

Activate the project environment and run the recorder:

```bash
cd /path/to/AFONO
python tools/record_webcam_dataset.py
```

Optional CLI flags:
```bash
# Specify camera ID and signer name
python tools/record_webcam_dataset.py --camera 0 --signer your_name

# Non-interactive automated pipeline verification test
python tools/record_webcam_dataset.py --verify-sample --gesture Hello
```

---

## 2. Interactive Keyboard Controls

| Key | Action | Description |
| :--- | :--- | :--- |
| **`SPACE`** or **`R`** | **Record** | Starts 3-second countdown, then records 30 frames. |
| **`N`** or **`→`** | **Next Sign** | Advance to the next ISL gesture class. |
| **`P`** or **`←`** | **Previous Sign** | Return to the previous ISL gesture class. |
| **`0` – `9`, `-`** | **Direct Select** | Jump directly to classes 0 through 10. |
| **`L`** | **Cycle Lighting** | Cycle through: `normal` → `bright` → `dim`. |
| **`D`** | **Cycle Distance** | Cycle through: `medium (~0.8m)` → `close (~0.5m)` → `far (~1.2m)`. |
| **`B`** | **Cycle Background** | Cycle through: `room` → `plain` → `cluttered`. |
| **`Q`** or **`ESC`** | **Quit** | Exit and save session summary. |

---

## 3. The 11 Target ISL Gestures

| Index | Gesture | Recommended Execution Notes |
| :---: | :--- | :--- |
| `0` | **Accident** | Both fists moving towards each other and colliding in front of the chest. |
| `1` | **Allergy** | Scratching motion on the back of the opposite hand/forearm. |
| `2` | **Doctor** | Index and middle fingers of one hand checking pulse at the opposite wrist. |
| `3` | **Hello** | Open dominant hand raised to forehead/temple, waving or saluting outward. |
| `4` | **Help** | Closed fist resting on top of the open palm of the opposite hand, lifting upward. |
| `5` | **Love** | Both arms crossed over the chest with fists or flat hands over the heart. |
| `6` | **Money** | Rubbing thumb against index/middle finger tips in front of chest. |
| `7` | **Pain** | Index fingers pointing towards each other, twisting/pulsing near head or joint. |
| `8` | **Police** | Two fingers tapping the opposite shoulder (epaulet / rank badge gesture). |
| `9` | **Thank_you** | Flat hand moving forward and down from the chin/mouth towards the other person. |
| `10` | **Wait** | Open palm facing forward, fingers slightly waving or held steady. |

> [!TIP]
> To learn or verify authentic Indian Sign Language (ISL) gesture execution before recording, refer to official ISL dictionaries such as the RKMVU ISL Portal (`https://cs.rkmvu.ac.in/~isl/`).

---

## 4. Best Practices for Diverse & Robust Data Collection

To ensure the model generalizes well to unseen real-world conditions:

1. **Signer Framing**:
   * Sit comfortably in front of the camera with your head, shoulders, and chest clearly visible.
   * Hands should remain within the camera frame during signing.
2. **Timing & Cadence**:
   * When you press `SPACE`, a **3-second countdown** (`3... 2... 1...`) will appear on screen.
   * Begin the sign naturally as countdown reaches 1.
   * Complete the motion within the 30-frame recording window (~1.0–1.2 seconds).
3. **Variation Protocol**:
   * Collect at least **10 to 15 samples per class** for a solid evaluation partition.
   * For each class, record a mixture of:
     * Normal lighting vs. dimmer lighting (`L` key).
     * Standard distance (~0.8m) vs. slightly closer (~0.5m) (`D` key).
     * Plain background vs. typical room background (`B` key).

---

## 5. Storage Structure

Recorded samples are stored in `data/webcam_dataset/`:

```text
data/webcam_dataset/
├── manifest.jsonl                  # Aggregate log of all recorded samples
└── <GestureName>/
    └── <Sample_ID>/
        ├── raw_sequence.npy        # Shape (30, 1662) float32
        ├── normalized_sequence.npy # Shape (30, 258) float32 (Upper-body normalized)
        └── metadata.json           # Session, signer, lighting, distance, FPS, timestamp
```

Every sample is automatically validated for exact shapes and finite values prior to writing.
