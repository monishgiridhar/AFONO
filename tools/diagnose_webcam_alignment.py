"""
tools.diagnose_webcam_alignment
-------------------------------
Interactive diagnostic tool to visually confirm whether AFONO's MediaPipe
landmark extraction correctly maps left/right hands and shoulders relative
to the *physical* signer — using the same preprocessing convention as the
AFONO training dataset.

PURPOSE
-------
During data collection, the visual preview was mirrored for the user's
convenience (cv2.flip applied to the DISPLAY only), but MediaPipe always
processed the raw, unflipped frame.

This tool reproduces that exact convention so you can physically confirm:
  - Raise your PHYSICAL LEFT hand  → "LEFT HAND" label appears on that hand
  - Raise your PHYSICAL RIGHT hand → "RIGHT HAND" label appears on that hand
  - LEFT SHOULDER (pose #11) is labelled on your left side
  - RIGHT SHOULDER (pose #12) is labelled on your right side

CONTROLS
--------
  M        — Toggle between NATIVE (unflipped) and MIRROR (flipped) display
             Note: MediaPipe ALWAYS processes the native frame regardless of
             toggle — only the on-screen rendering changes.
  Q / ESC  — Quit

EXPECTED BEHAVIOUR
------------------
  NATIVE view : hand labels match your physical sides (no mirror effect)
  MIRROR view : display is flipped (like a selfie camera) but labels still
                correctly track YOUR physical hand because MediaPipe data
                is still from the unflipped frame.

If labels do NOT match physical sides in NATIVE view, there is a
training/inference chirality mismatch to investigate.
"""

import sys
import os
import argparse
import time

# Make afono_core importable when running from project root or tools/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2
import numpy as np

from afono_core.landmark_extractor import LandmarkExtractor


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
COL_LEFT_HAND    = (50,  220, 50)    # bright green
COL_RIGHT_HAND   = (50,  50,  220)   # bright blue
COL_LEFT_SHLD    = (220, 200, 0)     # amber
COL_RIGHT_SHLD   = (0,   200, 220)   # cyan
COL_PANEL_BG     = (20,  20,  20)
COL_WHITE        = (255, 255, 255)
COL_WARN         = (0,   80,  220)   # orange-red (BGR)
COL_OK           = (50,  200, 50)


def _put_label(frame, text, px, py, color, font_scale=0.7, thickness=2):
    """Draw a text label with a dark shadow for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    # shadow
    cv2.putText(frame, text, (px + 2, py + 2),
                font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    # foreground
    cv2.putText(frame, text, (px, py),
                font, font_scale, color, thickness, cv2.LINE_AA)


def _landmark_pixel(lm, w, h):
    """Convert normalised landmark to pixel coords (clamped)."""
    px = int(np.clip(lm.x * w, 0, w - 1))
    py = int(np.clip(lm.y * h, 0, h - 1))
    return px, py


def _draw_labels(frame, results, display_is_mirrored: bool):
    """
    Annotate frame with LEFT/RIGHT HAND and SHOULDER labels.

    MediaPipe landmark coordinates are ALWAYS computed on the native
    (unflipped) frame.  When we show a mirrored display we mirror the
    pixel coordinates too so labels track the correct region visually.
    """
    h, w = frame.shape[:2]

    def mirror_x(px):
        """Flip pixel x when display is mirrored."""
        return (w - 1 - px) if display_is_mirrored else px

    # ── Left Hand ────────────────────────────────────────────────────────
    if results.left_hand_landmarks:
        wrist = results.left_hand_landmarks.landmark[0]
        px, py = _landmark_pixel(wrist, w, h)
        px = mirror_x(px)
        _put_label(frame, "LEFT HAND", px - 50, py - 18, COL_LEFT_HAND)
        cv2.circle(frame, (px, py), 8, COL_LEFT_HAND, -1)

    # ── Right Hand ───────────────────────────────────────────────────────
    if results.right_hand_landmarks:
        wrist = results.right_hand_landmarks.landmark[0]
        px, py = _landmark_pixel(wrist, w, h)
        px = mirror_x(px)
        _put_label(frame, "RIGHT HAND", px - 55, py - 18, COL_RIGHT_HAND)
        cv2.circle(frame, (px, py), 8, COL_RIGHT_HAND, -1)

    # ── Shoulders ────────────────────────────────────────────────────────
    if results.pose_landmarks:
        # Pose landmark 11 = LEFT SHOULDER, 12 = RIGHT SHOULDER
        ls = results.pose_landmarks.landmark[11]
        rs = results.pose_landmarks.landmark[12]

        lsx, lsy = _landmark_pixel(ls, w, h)
        rsx, rsy = _landmark_pixel(rs, w, h)
        lsx = mirror_x(lsx)
        rsx = mirror_x(rsx)

        _put_label(frame, "LEFT SHOULDER", lsx - 65, lsy - 14, COL_LEFT_SHLD, font_scale=0.6)
        cv2.circle(frame, (lsx, lsy), 6, COL_LEFT_SHLD, -1)

        _put_label(frame, "RIGHT SHOULDER", rsx - 70, rsy - 14, COL_RIGHT_SHLD, font_scale=0.6)
        cv2.circle(frame, (rsx, rsy), 6, COL_RIGHT_SHLD, -1)


def _draw_hud(frame, display_is_mirrored: bool, hand_present: bool,
              left_detected: bool, right_detected: bool, fps: float):
    """Draw the status panel at the top of the frame."""
    h, w = frame.shape[:2]
    panel_h = 90

    # Semi-transparent dark panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), COL_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    mode_str = "MIRROR VIEW (M to toggle)" if display_is_mirrored else "NATIVE VIEW (M to toggle)"
    mode_col = COL_WARN if display_is_mirrored else COL_OK

    _put_label(frame, "AFONO — Webcam Alignment Diagnostic", 10, 22, COL_WHITE, font_scale=0.65, thickness=1)
    _put_label(frame, mode_str, 10, 46, mode_col, font_scale=0.58, thickness=1)

    lh_str = "LEFT_HAND: " + ("DETECTED" if left_detected else "—")
    rh_str = "RIGHT_HAND: " + ("DETECTED" if right_detected else "—")
    lh_col = COL_LEFT_HAND if left_detected else (100, 100, 100)
    rh_col = COL_RIGHT_HAND if right_detected else (100, 100, 100)
    _put_label(frame, lh_str, 10, 70, lh_col, font_scale=0.52, thickness=1)
    _put_label(frame, rh_str, 250, 70, rh_col, font_scale=0.52, thickness=1)

    fps_str = f"FPS: {fps:.1f}"
    _put_label(frame, fps_str, w - 100, 22, COL_WHITE, font_scale=0.52, thickness=1)

    # Bottom instruction bar
    instr = "Raise LEFT hand → should show LEFT HAND label   |   Q/ESC = quit   |   M = toggle mirror"
    _put_label(frame, instr, 8, h - 10, (180, 180, 180), font_scale=0.42, thickness=1)


def run_diagnostic(camera_index: int = 0):
    """
    Open webcam and continuously show annotated LEFT/RIGHT labels.

    MediaPipe always processes the NATIVE (unflipped) frame — matching the
    AFONO training dataset convention in record_webcam_dataset.py.
    """
    print("[AFONO Diagnostic] Initialising LandmarkExtractor …")
    extractor = LandmarkExtractor(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1,
    )

    print(f"[AFONO Diagnostic] Opening webcam index {camera_index} …")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {camera_index}.")
        extractor.close()
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    display_mirrored = False   # Start in NATIVE mode (matches training)
    prev_time = time.time()

    print()
    print("=" * 60)
    print("  AFONO Webcam Alignment Diagnostic")
    print("=" * 60)
    print("  • MediaPipe always sees the NATIVE (unflipped) frame.")
    print("  • This matches how the training data was collected.")
    print()
    print("  Instructions:")
    print("  1. Raise your PHYSICAL LEFT hand.")
    print("     → You should see  'LEFT HAND'  label on that hand.")
    print("  2. Raise your PHYSICAL RIGHT hand.")
    print("     → You should see  'RIGHT HAND' label on that hand.")
    print("  3. Press M to switch to MIRROR view and compare.")
    print("     (Labels still track correctly in mirror mode.)")
    print()
    print("  Controls:  M = toggle mirror | Q/ESC = quit")
    print("=" * 60)
    print()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Frame capture failed.")
                break

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time

            # ── MediaPipe always processes the NATIVE unflipped frame ──
            # This matches record_webcam_dataset.py line 273 convention:
            #   _, results = extractor.process_frame(frame)   # original frame
            _, results = extractor.process_frame(frame)

            # ── Build the display frame ────────────────────────────────
            if display_mirrored:
                display = cv2.flip(frame, 1)
            else:
                display = frame.copy()

            # Draw MediaPipe landmark mesh on display
            extractor.draw_telemetry(display, results)

            # Draw LEFT/RIGHT labels (pixel-coordinate aware of mirror mode)
            _draw_labels(display, results, display_is_mirrored=display_mirrored)

            # HUD
            left_detected  = results.left_hand_landmarks  is not None
            right_detected = results.right_hand_landmarks is not None
            _draw_hud(display, display_mirrored, left_detected or right_detected,
                      left_detected, right_detected, fps)

            cv2.imshow("AFONO — Webcam Alignment Diagnostic", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):  # ESC or Q
                print("[INFO] User closed diagnostic.")
                break
            elif key == ord("m"):
                display_mirrored = not display_mirrored
                mode = "MIRROR" if display_mirrored else "NATIVE"
                print(f"[INFO] Display mode switched to: {mode}")

    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()
        print("[INFO] Diagnostic session closed cleanly.")

    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description="AFONO Webcam Alignment Diagnostic — verify left/right chirality"
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Webcam device index (default: 0)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ok = run_diagnostic(camera_index=args.camera)
    sys.exit(0 if ok else 1)
