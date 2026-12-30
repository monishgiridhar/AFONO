"""
tools.app_communication_ui
--------------------------
AFONO Human-Centered Two-Way Communication Interface & Web Application.

A polished, modern communication product connecting Indian Sign Language (ISL)
users and hearing conversation partners.

Architecture:
- Backend: Lightweight Flask HTTP & MJPEG video streaming server.
- Processing Pipeline (FROZEN & REUSED):
    Camera Frame
    -> LandmarkExtractor (MediaPipe Holistic, native frame)
    -> RobustNormalizer (Upper-body centered, hip-invariant)
    -> AFONO V3 LSTM Model (models/isl_lstm_v3.h5 - FROZEN)
    -> RealtimeStabilizer (5-stage lifecycle & Top-3 ranking)
    -> ContinuousRecognizer (Token stream accumulator & dedup)
    -> PhraseGenerator (Deterministic rule-based templates)
    -> TextToSpeech (Offline local speech synthesis via pyttsx3 / Windows SAPI)
    -> Web Speech API (Client-side Speech-to-Text for Hearing User)
    -> Visual Concept Representation (Prototype sign representation)

Design Direction:
- Human, warm, modern, accessible light-surface visual style.
- Conversational chat layout with real-time speech and gesture streaming.
- Collapsible technical details for evaluation defense without dashboard clutter.
"""

import os
import sys
import time
import json
import threading
import argparse
from typing import Optional, Dict, Any, List

import cv2
import numpy as np

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from flask import Flask, Response, jsonify, request, render_template_string

from afono_core.config import (
    GESTURES,
    NUM_CLASSES,
    SEQUENCE_LENGTH,
    MODELS_DIR,
    GestureLifecycle,
)
from afono_core.stabilizer import PredictionResult, Candidate
from afono_core.phrase_generator import PhraseGenerator
from afono_core.continuous_recognizer import (
    ContinuousRecognizer,
    ContinuousRecognitionResult,
)
from afono_core.tts import TextToSpeech, speak as global_speak

from tools.infer_realtime_v3 import AFONORealtimeEngine
from tools.homepage_template import HOMEPAGE_TEMPLATE


# ---------------------------------------------------------------------------
# Presentation & Display Formatting Helpers (Human-Readable UI & Natural Speech)
# ---------------------------------------------------------------------------

def format_display_label(label: Optional[str]) -> str:
    """Format an internal gesture label into human-readable text."""
    if not label:
        return ""
    return str(label).replace("_", " ").strip()


def format_display_phrase(phrase: Optional[str]) -> str:
    """
    Format internal continuous output or token combinations into natural human-readable text.
    Replaces '+' fallback connectors and '_' label separators with natural punctuation.
    E.g. 'Help + Thank_you' -> 'Help, Thank you.'
         'Thank_you' -> 'Thank you'
         'Good_morning' -> 'Good morning'
    """
    if not phrase:
        return ""
    text = str(phrase).strip()
    if not text:
        return ""

    if "+" in text:
        parts = [p.strip().replace("_", " ").rstrip(".?!,") for p in text.split("+") if p.strip()]
        if parts:
            clean = ", ".join(parts)
            if not clean.endswith((".", "!", "?")):
                clean += "."
            return clean

    return text.replace("_", " ")


# ---------------------------------------------------------------------------
# HTML / CSS / JS Template (Warm, Modern Light Surface)
# ---------------------------------------------------------------------------

UI_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AFONO — Communication Beyond Words</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-canvas: #f8fafc;
            --bg-card: #ffffff;
            --bg-card-subtle: #fbfcfe;
            --bg-subtle-hover: #f1f5f9;
            --border-light: #e2e8f0;
            --border-subtle: #f1f5f9;
            --text-heading: #0f172a;
            --text-body: #334155;
            --text-muted: #64748b;
            --text-light: #94a3b8;
            --primary: #4f46e5;
            --primary-hover: #4338ca;
            --primary-light: #eef2ff;
            --primary-border: #c7d2fe;
            --accent-blue: #0284c7;
            --accent-green: #10b981;
            --green-subtle: #ecfdf5;
            --green-border: #a7f3d0;
            --accent-amber: #d97706;
            --amber-subtle: #fffbeb;
            --accent-rose: #e11d48;
            --rose-subtle: #fff1f2;
            --shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.05);
            --shadow-card: 0 4px 20px -2px rgba(15, 23, 42, 0.05), 0 2px 6px -1px rgba(15, 23, 42, 0.02);
            --shadow-floating: 0 12px 32px -4px rgba(15, 23, 42, 0.08);
            --radius-card: 20px;
            --radius-inner: 14px;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: var(--bg-canvas);
            color: var(--text-body);
            min-height: 100vh;
            padding: 24px 28px 48px;
            -webkit-font-smoothing: antialiased;
        }

        .app-container {
            max-width: 1360px;
            margin: 0 auto;
        }

        /* -------------------------------------------------------------
           Header: Clean, Human, Trustworthy
           ------------------------------------------------------------- */
        .app-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 16px 24px;
            background: var(--bg-card);
            border-radius: var(--radius-card);
            border: 1px solid var(--border-light);
            box-shadow: var(--shadow-sm);
            margin-bottom: 24px;
        }

        .brand-group {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .brand-mark {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, var(--primary), #6366f1);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-size: 1.15rem;
            font-weight: 800;
            box-shadow: 0 2px 8px rgba(79, 70, 229, 0.25);
        }

        .brand-name {
            font-size: 1.4rem;
            font-weight: 800;
            color: var(--text-heading);
            letter-spacing: -0.4px;
        }

        .brand-tagline {
            font-size: 0.88rem;
            color: var(--text-muted);
            font-weight: 500;
            margin-left: 8px;
            padding-left: 12px;
            border-left: 1px solid var(--border-light);
        }

        @media (max-width: 640px) {
            .brand-tagline { display: none; }
        }

        .header-meta {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .status-pill-connected {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 12px;
            border-radius: 999px;
            background: var(--green-subtle);
            color: #065f46;
            border: 1px solid var(--green-border);
            font-size: 0.78rem;
            font-weight: 600;
        }

        .dot-pulse {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--accent-green);
            box-shadow: 0 0 6px var(--accent-green);
        }

        .badge-subtle {
            font-size: 0.72rem;
            padding: 4px 10px;
            border-radius: 999px;
            background: var(--bg-subtle-hover);
            color: var(--text-muted);
            font-weight: 600;
            border: 1px solid var(--border-light);
        }

        /* -------------------------------------------------------------
           Main Layout: Two-Column Conversational Experience
           ------------------------------------------------------------- */
        .main-columns {
            display: grid;
            grid-template-columns: 1.08fr 0.92fr;
            gap: 24px;
            align-items: start;
            margin-bottom: 24px;
        }

        @media (max-width: 1040px) {
            .main-columns {
                grid-template-columns: 1fr;
            }
        }

        /* Card Primitive */
        .ui-card {
            background: var(--bg-card);
            border-radius: var(--radius-card);
            border: 1px solid var(--border-light);
            box-shadow: var(--shadow-card);
            padding: 22px;
            margin-bottom: 24px;
        }

        .ui-card:last-child {
            margin-bottom: 0;
        }

        .card-heading-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 16px;
        }

        .card-heading {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-heading);
            letter-spacing: -0.2px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .card-subtitle {
            font-size: 0.8rem;
            color: var(--text-muted);
            font-weight: 500;
        }

        /* -------------------------------------------------------------
           LEFT COLUMN: Camera & Your Signing
           ------------------------------------------------------------- */
        .camera-card {
            padding: 18px;
        }

        .video-box {
            position: relative;
            width: 100%;
            aspect-ratio: 4 / 3;
            border-radius: var(--radius-inner);
            overflow: hidden;
            background: #0f172a;
            box-shadow: inset 0 0 16px rgba(0,0,0,0.4);
            border: 1px solid var(--border-light);
        }

        .video-box img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }

        .camera-status-overlay {
            position: absolute;
            top: 14px;
            left: 14px;
            display: inline-flex;
            align-items: center;
            gap: 7px;
            background: rgba(15, 23, 42, 0.78);
            backdrop-filter: blur(8px);
            padding: 6px 12px;
            border-radius: 999px;
            color: #ffffff;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.2px;
        }

        .status-badge {
            display: inline-block;
        }

        .badge-IDLE { color: #cbd5e1; }
        .badge-DETECTING { color: #38bdf8; }
        .badge-STABLE { color: #34d399; font-weight: 700; }
        .badge-COMMITTED { color: #fbbf24; font-weight: 700; }
        .badge-COOLDOWN { color: #a5b4fc; }

        /* Below Video: Current Gesture & Confidence */
        .signing-telemetry-row {
            margin-top: 16px;
            padding: 14px 18px;
            background: var(--bg-card-subtle);
            border-radius: var(--radius-inner);
            border: 1px solid var(--border-light);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .signing-label-group {
            display: flex;
            flex-direction: column;
            gap: 2px;
        }

        .signing-caption {
            font-size: 0.74rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.6px;
            font-weight: 700;
        }

        .current-sign-name {
            font-size: 1.75rem;
            font-weight: 800;
            color: var(--text-heading);
            letter-spacing: -0.4px;
            line-height: 1.2;
        }

        .confidence-chip {
            padding: 6px 14px;
            border-radius: 999px;
            background: #ffffff;
            border: 1px solid var(--border-light);
            font-size: 0.82rem;
            color: var(--text-body);
            font-weight: 600;
            box-shadow: var(--shadow-sm);
        }

        .confidence-chip strong {
            color: var(--primary);
        }

        .soft-alert {
            display: none;
            margin-top: 12px;
            padding: 10px 14px;
            border-radius: 10px;
            background: var(--amber-subtle);
            border: 1px solid #fde68a;
            color: #92400e;
            font-size: 0.82rem;
            font-weight: 500;
        }

        /* Recognized Signs (Token Stream) */
        .tokens-flow {
            min-height: 64px;
            padding: 14px 16px;
            background: var(--bg-canvas);
            border-radius: var(--radius-inner);
            border: 1px solid var(--border-light);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
        }

        .token-pill {
            background: var(--primary-light);
            color: var(--primary);
            border: 1px solid var(--primary-border);
            padding: 6px 14px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.88rem;
            display: inline-flex;
            align-items: center;
            box-shadow: 0 1px 2px rgba(79, 70, 229, 0.08);
            animation: fadeIn 0.2s ease;
        }

        .token-arrow {
            color: var(--text-light);
            font-weight: 700;
            font-size: 0.95rem;
        }

        .tokens-empty {
            color: var(--text-muted);
            font-size: 0.88rem;
            font-style: italic;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: scale(0.95); }
            to { opacity: 1; transform: scale(1); }
        }

        @keyframes tokenPop {
            0% { transform: scale(0.82); opacity: 0; }
            100% { transform: scale(1); opacity: 1; }
        }

        .token-pill-new {
            animation: tokenPop 0.25s cubic-bezier(0.16, 1, 0.3, 1) forwards !important;
        }

        /* Candidate Selection Buttons & Inputs */
        .btn-candidate-pill {
            background: #ffffff;
            border: 1.5px solid var(--primary);
            color: var(--primary);
            padding: 6px 14px;
            border-radius: 8px;
            font-size: 0.84rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }

        .btn-candidate-pill:hover {
            background: var(--primary);
            color: #ffffff;
            transform: translateY(-1px);
            box-shadow: 0 4px 8px rgba(79, 70, 229, 0.25);
        }

        .btn-candidate-pill:active {
            transform: translateY(0);
        }

        .btn-candidate-pill .cand-pct {
            font-size: 0.74rem;
            font-weight: 500;
            opacity: 0.88;
            background: rgba(79, 70, 229, 0.08);
            padding: 1px 6px;
            border-radius: 6px;
        }

        .btn-candidate-pill:hover .cand-pct {
            background: rgba(255, 255, 255, 0.25);
            color: #ffffff;
        }

        .candidate-rank-item {
            font-size: 0.82rem;
            color: var(--text-body);
            background: #ffffff;
            padding: 4px 10px;
            border-radius: 6px;
            border: 1px solid var(--border-subtle);
        }

        .text-input-field {
            flex: 1;
            padding: 8px 12px;
            border: 1px solid var(--border-light);
            border-radius: 8px;
            font-size: 0.88rem;
            outline: none;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }

        .text-input-field:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.12);
        }

        /* Your Message (Translation & Actions) */
        .message-box {
            padding: 18px 20px;
            background: linear-gradient(135deg, #ffffff 0%, #fcfdfe 100%);
            border-radius: var(--radius-inner);
            border: 1px solid var(--border-light);
            margin-bottom: 16px;
        }

        .translation-text {
            font-size: 1.45rem;
            font-weight: 700;
            color: var(--text-heading);
            line-height: 1.35;
            letter-spacing: -0.2px;
        }

        .translation-text.empty {
            color: var(--text-light);
            font-size: 1.05rem;
            font-weight: 500;
            font-style: italic;
        }

        .message-meta-row {
            margin-top: 10px;
            display: flex;
            align-items: center;
            gap: 12px;
            font-size: 0.78rem;
            color: var(--text-muted);
        }

        .method-badge {
            font-size: 0.72rem;
            padding: 2px 8px;
            border-radius: 6px;
            font-weight: 600;
            background: var(--bg-subtle-hover);
            color: var(--text-muted);
            border: 1px solid var(--border-light);
        }

        .method-template { background: var(--green-subtle); color: #065f46; border-color: var(--green-border); }
        .method-fallback { background: var(--amber-subtle); color: #92400e; border-color: #fde68a; }

        .speaking-pulse-badge {
            display: none;
            color: var(--primary);
            font-weight: 600;
            align-items: center;
            gap: 4px;
        }

        .actions-row {
            display: grid;
            grid-template-columns: 1.4fr 1fr 0.9fr;
            gap: 10px;
        }

        .btn {
            border: none;
            padding: 12px 18px;
            border-radius: 12px;
            font-size: 0.92rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.18s ease;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            text-decoration: none;
        }

        .btn:active { transform: scale(0.98); }

        .btn-primary {
            background: var(--primary);
            color: #ffffff;
            box-shadow: 0 2px 8px rgba(79, 70, 229, 0.25);
        }

        .btn-primary:hover {
            background: var(--primary-hover);
            box-shadow: 0 4px 14px rgba(79, 70, 229, 0.35);
        }

        .btn-secondary {
            background: #ffffff;
            color: var(--text-heading);
            border: 1px solid var(--border-light);
            box-shadow: var(--shadow-sm);
        }

        .btn-secondary:hover {
            background: var(--bg-subtle-hover);
            border-color: #cbd5e1;
        }

        .btn-ghost {
            background: transparent;
            color: var(--text-muted);
            border: 1px solid transparent;
        }

        .btn-ghost:hover {
            background: var(--bg-subtle-hover);
            color: var(--text-body);
        }

        /* -------------------------------------------------------------
           RIGHT COLUMN: Conversation & Hearing User Interaction
           ------------------------------------------------------------- */
        .conversation-card {
            display: flex;
            flex-direction: column;
        }

        .chat-stream-box {
            min-height: 230px;
            max-height: 330px;
            overflow-y: auto;
            padding: 14px 16px;
            background: var(--bg-canvas);
            border-radius: var(--radius-inner);
            border: 1px solid var(--border-light);
            display: flex;
            flex-direction: column;
            gap: 12px;
            margin-bottom: 20px;
        }

        .chat-empty-state {
            margin: auto;
            text-align: center;
            padding: 24px 12px;
            color: var(--text-light);
        }

        .chat-empty-icon {
            font-size: 2rem;
            margin-bottom: 6px;
            display: block;
        }

        .chat-bubble-wrap {
            display: flex;
            flex-direction: column;
            max-width: 86%;
            animation: fadeIn 0.2s ease;
        }

        .chat-left {
            align-self: flex-start;
        }

        .chat-right {
            align-self: flex-end;
        }

        .chat-sender-info {
            font-size: 0.72rem;
            color: var(--text-muted);
            font-weight: 600;
            margin-bottom: 4px;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .chat-bubble {
            padding: 11px 16px;
            border-radius: 14px;
            font-size: 0.95rem;
            line-height: 1.4;
            font-weight: 500;
        }

        .bubble-isl {
            background: #ffffff;
            color: var(--text-heading);
            border: 1px solid var(--border-light);
            border-top-right-radius: 4px;
            box-shadow: var(--shadow-sm);
        }

        .bubble-hearing {
            background: var(--primary-light);
            color: #1e1b4b;
            border: 1px solid var(--primary-border);
            border-top-left-radius: 4px;
        }

        /* Speak to Them (Microphone Card) */
        .speak-to-them-box {
            padding: 18px 20px;
            background: #ffffff;
            border-radius: var(--radius-inner);
            border: 1px solid var(--border-light);
            margin-bottom: 20px;
        }

        .mic-control-row {
            display: flex;
            align-items: center;
            gap: 16px;
        }

        .btn-mic-card {
            border: none;
            background: var(--primary);
            color: #ffffff;
            padding: 14px 22px;
            border-radius: 14px;
            font-size: 0.95rem;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 10px;
            transition: all 0.2s ease;
            box-shadow: 0 4px 14px rgba(79, 70, 229, 0.28);
        }

        .btn-mic-card:hover {
            background: var(--primary-hover);
        }

        .btn-mic-card.listening {
            background: var(--accent-rose);
            box-shadow: 0 0 18px rgba(225, 29, 72, 0.45);
            animation: gentlePulse 1.4s infinite;
        }

        @keyframes gentlePulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.02); }
            100% { transform: scale(1); }
        }

        .mic-status-group {
            display: flex;
            flex-direction: column;
            gap: 2px;
        }

        .mic-status-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--text-heading);
        }

        .mic-status-hint {
            font-size: 0.78rem;
            color: var(--text-muted);
        }

        .live-interim-box {
            margin-top: 10px;
            font-size: 0.92rem;
            font-style: italic;
            color: var(--primary);
            min-height: 20px;
            display: none;
        }

        .stt-error-banner {
            display: none;
            margin-top: 10px;
            padding: 8px 12px;
            border-radius: 8px;
            background: var(--rose-subtle);
            border: 1px solid #fecdd3;
            color: #9f1239;
            font-size: 0.8rem;
            font-weight: 500;
        }

        /* Visual Concept Representation Card */
        .concept-card {
            padding: 18px 20px;
            background: linear-gradient(135deg, #fdfbf7 0%, var(--bg-card) 100%);
            border-radius: var(--radius-inner);
            border: 1px solid #fed7aa;
            display: flex;
            align-items: center;
            gap: 18px;
        }

        .concept-icon-circle {
            width: 54px;
            height: 54px;
            border-radius: 14px;
            background: #ffffff;
            border: 1px solid #ffedd5;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2rem;
            box-shadow: var(--shadow-sm);
            flex-shrink: 0;
        }

        .concept-details {
            flex: 1;
        }

        .concept-caption-row {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-bottom: 2px;
        }

        .concept-tag {
            font-size: 0.7rem;
            padding: 2px 7px;
            border-radius: 4px;
            background: #ffedd5;
            color: #c2410c;
            font-weight: 700;
            text-transform: uppercase;
        }

        .concept-title {
            font-size: 1.15rem;
            font-weight: 800;
            color: var(--text-heading);
        }

        .concept-desc {
            font-size: 0.82rem;
            color: var(--text-muted);
            line-height: 1.35;
            margin-top: 2px;
        }

        /* -------------------------------------------------------------
           Collapsible Technical Details & Telemetry (Bottom)
           ------------------------------------------------------------- */
        .tech-accordion {
            background: var(--bg-card);
            border-radius: var(--radius-card);
            border: 1px solid var(--border-light);
            box-shadow: var(--shadow-sm);
            overflow: hidden;
            transition: all 0.2s ease;
        }

        .tech-summary {
            padding: 16px 22px;
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--text-muted);
            cursor: pointer;
            list-style: none;
            display: flex;
            justify-content: space-between;
            align-items: center;
            user-select: none;
        }

        .tech-summary:hover {
            color: var(--text-heading);
            background: var(--bg-card-subtle);
        }

        .tech-summary::-webkit-details-marker {
            display: none;
        }

        .tech-inner {
            padding: 0 22px 22px;
            border-top: 1px solid var(--border-subtle);
        }

        .tech-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 14px;
            margin-top: 16px;
            margin-bottom: 18px;
        }

        @media (max-width: 900px) {
            .tech-grid { grid-template-columns: repeat(2, 1fr); }
        }

        .tech-spec-box {
            padding: 10px 14px;
            background: var(--bg-canvas);
            border-radius: 10px;
            border: 1px solid var(--border-light);
        }

        .tech-spec-label {
            font-size: 0.7rem;
            color: var(--text-muted);
            text-transform: uppercase;
            font-weight: 700;
            margin-bottom: 2px;
        }

        .tech-spec-val {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-heading);
        }

        /* Top-3 Candidates Bars */
        .candidates-panel {
            padding: 14px 18px;
            background: var(--bg-canvas);
            border-radius: var(--radius-inner);
            border: 1px solid var(--border-light);
            margin-bottom: 14px;
        }

        .cand-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
            font-size: 0.84rem;
        }

        .cand-row:last-child { margin-bottom: 0; }

        .cand-name {
            width: 100px;
            font-weight: 600;
            color: var(--text-heading);
        }

        .cand-bar-bg {
            flex: 1;
            height: 7px;
            background: #e2e8f0;
            border-radius: 4px;
            margin: 0 12px;
            overflow: hidden;
        }

        .cand-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--primary), var(--accent-blue));
            border-radius: 4px;
            transition: width 0.15s ease;
        }

        .cand-val {
            width: 48px;
            text-align: right;
            font-weight: 700;
            color: var(--primary);
            font-size: 0.8rem;
        }

        .keyboard-shortcuts-row {
            display: flex;
            justify-content: space-between;
            padding: 8px 12px;
            font-size: 0.76rem;
            color: var(--text-muted);
            border-radius: 8px;
            background: var(--bg-card-subtle);
        }

        kbd {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            box-shadow: 0 1px 1px rgba(0,0,0,0.06);
            padding: 2px 6px;
            border-radius: 4px;
            font-family: inherit;
            color: var(--text-heading);
            font-weight: 600;
        }
    </style>
</head>
<body>
    <div class="app-container">
        <!-- Minimal Human-Centered Header -->
        <header class="app-header">
            <a href="/" style="text-decoration: none; color: inherit; display: flex; align-items: center; gap: 12px;" title="Back to Homepage">
                <div class="brand-mark">🤟</div>
                <div>
                    <span class="brand-name">AFONO</span>
                    <span class="brand-tagline">Communication Beyond Words</span>
                </div>
            </a>
            <div class="header-meta">
                <span class="status-pill-connected">
                    <span class="dot-pulse"></span> Connected
                </span>
                <span class="badge-subtle">Two-Way Demo</span>
            </div>
        </header>

        <!-- Conversational Two-Column Layout -->
        <div class="main-columns">
            <!-- LEFT COLUMN: Camera, Recognized Signs & Your Message -->
            <div class="left-col">
                <!-- Large Webcam Card -->
                <div class="ui-card camera-card">
                    <div class="card-heading-row" style="margin-bottom: 12px;">
                        <div>
                            <h2 class="card-heading">Live Webcam Feed</h2>
                            <p class="card-subtitle">Position yourself comfortably in view</p>
                        </div>
                        <span id="badge-lifecycle" class="status-badge badge-IDLE">IDLE</span>
                    </div>

                    <div class="video-box">
                        <img src="/video_feed" alt="AFONO Live Video Stream" onerror="this.src=''; this.alt='Camera feed connecting...';">
                        <div class="camera-status-overlay">
                            <span class="dot-pulse"></span>
                            <span id="camera-status-label">Ready</span>
                        </div>
                    </div>

                    <!-- Under-Camera Active Sign Summary -->
                    <div class="signing-telemetry-row">
                        <div class="signing-label-group">
                            <span class="signing-caption">You're signing</span>
                            <div class="current-sign-name" id="val-gesture">—</div>
                        </div>
                        <div class="confidence-chip" id="confidence-container">
                            <span id="val-confidence">0%</span> match
                        </div>
                        <!-- Hidden hook for state compatibility -->
                        <span id="val-status" style="display: none;">IDLE</span>
                    </div>

                    <!-- What did you sign? Candidates Panel -->
                    <div class="candidates-choice-box" id="candidates-choice-box" style="margin-top: 12px; padding: 12px 14px; background: var(--bg-canvas); border-radius: 10px; border: 1px solid var(--border-light);">
                        <div class="card-heading-row" style="margin-bottom: 8px;">
                            <span style="font-size: 0.74rem; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em;">What did you sign?</span>
                            <span id="ambig-badge" style="display: none; font-size: 0.72rem; padding: 2px 8px; border-radius: 4px; background: #fef3c7; color: #b45309; font-weight: 600;">Not completely sure</span>
                        </div>
                        <div id="candidates-list" style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center;">
                            <span style="font-size: 0.8rem; color: var(--text-muted);">1. — &bull; 2. — &bull; 3. —</span>
                        </div>
                    </div>

                    <!-- Ambiguity Alert Banner (compatibility) -->
                    <div id="ambig-alert" class="soft-alert" style="display:none;">
                        ⚠️ Multiple gestures detected with close confidence. Select a candidate above or hold steady.
                    </div>
                </div>

                <!-- Recognized Signs Flow -->
                <div class="ui-card">
                    <div class="card-heading-row">
                        <div>
                            <h3 class="card-heading">Recognized Signs</h3>
                            <p class="card-subtitle">Tokens accumulated in sequence</p>
                        </div>
                        <span id="tokens-count-badge" class="badge-subtle">0 tokens</span>
                    </div>
                    <div class="tokens-flow" id="tokens-flow-container">
                        <span class="tokens-empty">Perform signs in front of the camera to assemble your message...</span>
                    </div>
                </div>

                <!-- Your Message (ISL -> Speech) -->
                <div class="ui-card">
                    <div class="card-heading-row">
                        <div>
                            <h3 class="card-heading">Your message</h3>
                            <p class="card-subtitle">Communication Translation</p>
                        </div>
                        <span id="method-badge" class="method-badge">Direct</span>
                    </div>

                    <div class="message-box">
                        <div class="translation-text empty" id="translation-text">(Waiting for recognized signs...)</div>
                        <div class="message-meta-row">
                            <span id="tts-audio-status" class="speaking-pulse-badge">🔊 Speaking aloud...</span>
                            <span style="display:none;" id="meta-utt-count">0</span>
                            <span style="display:none;" id="meta-token-count">0</span>
                        </div>
                    </div>

                    <div class="actions-row">
                        <button class="btn btn-primary" id="btn-speak" onclick="triggerSpeak()">
                            <span>🔊 Speak</span>
                        </button>
                        <button class="btn btn-secondary" id="btn-finalize" onclick="triggerFinalize()">
                            <span>✓ Finalize</span>
                        </button>
                        <button class="btn btn-ghost" id="btn-clear" onclick="triggerClear()">
                            <span>✕ Clear</span>
                        </button>
                    </div>
                </div>
            </div>

            <!-- RIGHT COLUMN: Real Conversation & Hearing User Interaction -->
            <div class="right-col">
                <!-- Conversation Chat Area -->
                <div class="ui-card conversation-card">
                    <div class="card-heading-row">
                        <div>
                            <h3 class="card-heading">Conversation</h3>
                            <p class="card-subtitle">Two-way message exchange</p>
                        </div>
                        <button class="btn btn-ghost" style="padding: 4px 8px; font-size: 0.78rem;" onclick="triggerReset()">Reset</button>
                    </div>

                    <div class="chat-stream-box" id="conversation-stream">
                        <div class="chat-empty-state" id="chat-empty-state">
                            <span class="chat-empty-icon">💬</span>
                            <p>Start signing or speak into the microphone to begin communicating.</p>
                        </div>
                    </div>

                    <!-- Speak to Them (Hearing User Input) -->
                    <div class="speak-to-them-box">
                        <div class="card-heading-row" style="margin-bottom: 12px;">
                            <span class="card-heading" style="font-size: 0.95rem;">Speak to them</span>
                            <span class="card-subtitle">Speech-to-Text</span>
                        </div>

                        <div class="mic-control-row">
                            <button class="btn-mic-card" id="btn-toggle-mic" onclick="toggleMicrophone()">
                                <span id="btn-mic-icon">🎤</span>
                                <span id="btn-mic-label">Start Listening</span>
                            </button>
                            <div class="mic-status-group">
                                <span class="mic-status-title" id="mic-status-text">Microphone Ready</span>
                                <span class="mic-status-hint">Click and speak naturally</span>
                            </div>
                        </div>

                        <!-- Live interim transcript -->
                        <div class="live-interim-text" id="stt-interim"></div>

                        <!-- Or type a message (Text Input for Hearing User) -->
                        <div class="hearing-type-row" style="margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border-subtle);">
                            <div style="font-size: 0.74rem; font-weight: 700; color: var(--text-muted); text-transform: uppercase; margin-bottom: 6px;">Or type a message</div>
                            <div style="display: flex; gap: 8px;">
                                <input type="text" id="hearing-text-input" class="text-input-field" placeholder="Type a message to the signer..." onkeydown="if(event.key==='Enter') sendHearingText()">
                                <button class="btn btn-primary" style="padding: 7px 16px; font-size: 0.85rem;" onclick="sendHearingText()">Send</button>
                            </div>
                        </div>

                        <!-- Permission or support notice -->
                        <div class="stt-error-banner" id="stt-error-banner"></div>

                        <!-- Hidden contract hooks for tests -->
                        <div id="stt-transcript-container" style="display:none;"><div id="stt-empty-hint"></div></div>
                        <div id="mic-dot" style="display:none;"></div>
                        <div id="audio-wave" style="display:none;"></div>
                    </div>

                    <!-- Their Reply & Visual Concept Representation -->
                    <div class="concept-card" id="avatar-box">
                        <div class="concept-icon-circle" id="avatar-icon">🤝</div>
                        <div class="concept-details">
                            <div class="concept-caption-row">
                                <span class="concept-tag">Concept visualization</span>
                                <span style="font-size: 0.74rem; color: var(--text-muted);">Visual Sign Representation — Prototype</span>
                            </div>
                            <div class="concept-title" id="avatar-title">AFONO Ready</div>
                            <div class="concept-desc" id="avatar-desc">Waiting for words or signs to visualize.</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- COLLAPSIBLE TECHNICAL DETAILS (Bottom Accordion) -->
        <details class="tech-accordion">
            <summary class="tech-summary">
                <span>Technical details & live telemetry</span>
                <span>▾</span>
            </summary>
            <div class="tech-inner">
                <div class="tech-grid">
                    <div class="tech-spec-box">
                        <div class="tech-spec-label">ML Model & Weights</div>
                        <div class="tech-spec-val">models/isl_lstm_v3.h5</div>
                    </div>
                    <div class="tech-spec-box">
                        <div class="tech-spec-label">Architecture</div>
                        <div class="tech-spec-val">2-layer LSTM 64 + 64, Dense 64</div>
                    </div>
                    <div class="tech-spec-box">
                        <div class="tech-spec-label">Model Parameters</div>
                        <div class="tech-spec-val">120,587 parameters</div>
                    </div>
                    <div class="tech-spec-box">
                        <div class="tech-spec-label">Sequence Length & Input</div>
                        <div class="tech-spec-val">30 frames &bull; Input shape: (1, 30, 258)</div>
                    </div>
                    <div class="tech-spec-box">
                        <div class="tech-spec-label">Landmark Features (258 Total)</div>
                        <div class="tech-spec-val">Pose: 132 &bull; Left hand: 63 &bull; Right hand: 63</div>
                    </div>
                    <div class="tech-spec-box">
                        <div class="tech-spec-label">Sign Vocabulary</div>
                        <div class="tech-spec-val">11 ISL classes</div>
                    </div>
                    <div class="tech-spec-box">
                        <div class="tech-spec-label">Normalization</div>
                        <div class="tech-spec-val">Upper-body normalization</div>
                    </div>
                    <div class="tech-spec-box">
                        <div class="tech-spec-label">System Flow</div>
                        <div class="tech-spec-val">TWO-WAY Real-Time: ISL User ↔ Hearing User</div>
                    </div>
                </div>

                <!-- Live Top-3 Candidates -->
                <div class="candidates-panel">
                    <div style="font-size: 0.78rem; font-weight: 700; color: var(--text-muted); text-transform: uppercase; margin-bottom: 10px;">Top-3 Confidence Candidates</div>
                    <div class="cand-row">
                        <span class="cand-name" id="cand-label-1">1. —</span>
                        <div class="cand-bar-bg"><div id="cand-bar-1" class="cand-bar-fill" style="width: 0%;"></div></div>
                        <span class="cand-val" id="cand-conf-1">0%</span>
                    </div>
                    <div class="cand-row">
                        <span class="cand-name" id="cand-label-2">2. —</span>
                        <div class="cand-bar-bg"><div id="cand-bar-2" class="cand-bar-fill" style="width: 0%;"></div></div>
                        <span class="cand-val" id="cand-conf-2">0%</span>
                    </div>
                    <div class="cand-row">
                        <span class="cand-name" id="cand-label-3">3. —</span>
                        <div class="cand-bar-bg"><div id="cand-bar-3" class="cand-bar-fill" style="width: 0%;"></div></div>
                        <span class="cand-val" id="cand-conf-3">0%</span>
                    </div>
                </div>

                <!-- Shortcuts Legend -->
                <div class="keyboard-shortcuts-row">
                    <span><kbd>SPACE</kbd> Finalize message</span>
                    <span><kbd>S</kbd> Speak aloud (TTS)</span>
                    <span><kbd>C</kbd> Clear signs</span>
                    <span><kbd>R</kbd> Full reset</span>
                </div>
            </div>
        </details>
    </div>

    <!-- Live Telemetry, Web Speech STT, and Avatar Controller -->
    <script>
        let currentPhrase = "";
        let recognition = null;
        let isListening = false;
        let speechSupported = false;
        let chatMessages = [];
        let lastFinalizedSpeech = "";
        let persistentCandidates = null;
        let persistentAmbiguous = false;
        let persistentTokens = [];
        let persistentPhrase = "";
        let persistentMethod = "empty";
        let lastLoggedHistoryCount = 0;

        // Presentation-layer formatting helpers
        function formatDisplayLabel(label) {
            if (!label) return "";
            return String(label).replace(/_/g, " ").trim();
        }

        function formatDisplayPhrase(phrase) {
            if (!phrase) return "";
            let str = String(phrase).trim();
            if (!str) return "";

            if (str.includes("+")) {
                const parts = str.split("+")
                    .map(p => p.trim().replace(/_/g, " ").replace(/[.?!,]+$/, ""))
                    .filter(p => p.length > 0);
                if (parts.length > 0) {
                    let clean = parts.join(", ");
                    if (!/[.!?]$/.test(clean)) {
                        clean += ".";
                    }
                    return clean;
                }
            }

            return str.replace(/_/g, " ");
        }

        // Concept map for the 11 ISL gestures
        const AVATAR_CONCEPTS = {
            "doctor": { icon: "🩺", title: "Doctor", desc: "Pulse check: index and middle fingers tap the inner wrist." },
            "help": { icon: "🤝", title: "Help", desc: "Support: closed fist resting on and lifted by flat palm." },
            "hello": { icon: "👋", title: "Hello", desc: "Greeting: open dominant hand waving outward from temple." },
            "allergy": { icon: "🩹", title: "Allergy", desc: "Scratching motion: fingers rubbing back of opposite forearm." },
            "pain": { icon: "⚡", title: "Pain", desc: "Index fingers pointing towards each other, twisting gently." },
            "love": { icon: "❤️", title: "Love", desc: "Affection: both arms crossed flat over the heart." },
            "thank_you": { icon: "🙏", title: "Thank you", desc: "Gratitude: flat hand moving forward and down from chin." },
            "money": { icon: "💵", title: "Money", desc: "Rubbing thumb against index & middle fingertips." },
            "police": { icon: "👮", title: "Police", desc: "Epaulet gesture: two fingers tapping opposite shoulder." },
            "wait": { icon: "✋", title: "Wait", desc: "Hold posture: open palm facing forward, fingers held steady." },
            "accident": { icon: "💥", title: "Accident", desc: "Impact: both fists moving inward and colliding." }
        };

        // Friendly lifecycle map
        const HUMAN_LIFECYCLE = {
            "IDLE": "Ready",
            "DETECTING": "Looking for sign",
            "STABLE": "Sign identified",
            "COMMITTED": "Message captured",
            "COOLDOWN": "Pause"
        };

        // Append to chat stream
        function addChatMessage(sender, text) {
            if (!text || !text.trim()) return;
            const cleanText = formatDisplayPhrase(text);
            if (chatMessages.length > 0) {
                const last = chatMessages[chatMessages.length - 1];
                if (last.sender === sender && last.text === cleanText) {
                    return; // Prevent duplicate consecutive utterance
                }
            }
            const now = new Date();
            const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
            chatMessages.push({ sender, text: cleanText, time: timeStr });
            renderChatStream();
        }

        function renderChatStream() {
            const stream = document.getElementById('conversation-stream');
            const empty = document.getElementById('chat-empty-state');
            if (chatMessages.length === 0) {
                if (empty) empty.style.display = 'block';
                return;
            }
            if (empty) empty.style.display = 'none';

            let html = '';
            chatMessages.forEach(msg => {
                const isISL = (msg.sender === 'isl');
                html += `
                    <div class="chat-bubble-wrap ${isISL ? 'chat-right' : 'chat-left'}">
                        <div class="chat-sender-info">
                            <span>${isISL ? '🤟 ISL User' : '👤 Hearing User'}</span>
                            <span>•</span>
                            <span>${msg.time}</span>
                        </div>
                        <div class="chat-bubble ${isISL ? 'bubble-isl' : 'bubble-hearing'}">
                            ${escapeHtml(msg.text)}
                        </div>
                    </div>
                `;
            });
            stream.innerHTML = html;
            stream.scrollTop = stream.scrollHeight;
        }

        function escapeHtml(str) {
            const div = document.createElement('div');
            div.textContent = str;
            return div.innerHTML;
        }

        // Initialize Speech-to-Text
        function initSTT() {
            const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!SpeechRec) {
                console.warn("Web Speech API not supported.");
                const banner = document.getElementById('stt-error-banner');
                banner.textContent = "Web Speech recognition is not supported in this browser. Please use Google Chrome or Microsoft Edge.";
                banner.style.display = 'block';
                document.getElementById('btn-toggle-mic').disabled = true;
                document.getElementById('mic-status-text').textContent = "STT Unsupported";
                return;
            }

            speechSupported = true;
            recognition = new SpeechRec();
            recognition.continuous = true;
            recognition.interimResults = true;
            recognition.lang = 'en-US';

            recognition.onstart = () => {
                isListening = true;
                updateMicUI(true, "Listening to speech...");
            };

            recognition.onresult = (event) => {
                let interim = "";
                let finalized = "";

                for (let i = event.resultIndex; i < event.results.length; ++i) {
                    const text = event.results[i][0].transcript;
                    if (event.results[i].isFinal) {
                        finalized += text;
                    } else {
                        interim += text;
                    }
                }

                const interimEl = document.getElementById('stt-interim');
                if (interim) {
                    interimEl.textContent = `"${interim}"`;
                    interimEl.style.display = 'block';
                    updateAvatarFromText(interim);
                } else {
                    interimEl.style.display = 'none';
                }

                if (finalized.trim() && finalized.trim() !== lastFinalizedSpeech) {
                    lastFinalizedSpeech = finalized.trim();
                    addChatMessage('hearing', finalized.trim());
                    updateAvatarFromText(finalized);
                    syncHearingTranscript(finalized.trim());
                }
            };

            recognition.onerror = (event) => {
                console.warn("Speech error:", event.error);
                let msg = "Microphone error: " + event.error;
                if (event.error === 'not-allowed') {
                    msg = "Microphone access denied. Please allow microphone permission in your browser settings.";
                } else if (event.error === 'no-speech') {
                    return;
                }
                const banner = document.getElementById('stt-error-banner');
                banner.textContent = msg;
                banner.style.display = 'block';
            };

            recognition.onend = () => {
                if (isListening) {
                    try { recognition.start(); } catch(e) {}
                } else {
                    updateMicUI(false, "Microphone Ready");
                }
            };
        }

        function toggleMicrophone() {
            if (!speechSupported || !recognition) {
                initSTT();
                if (!speechSupported) return;
            }

            const banner = document.getElementById('stt-error-banner');
            banner.style.display = 'none';

            if (!isListening) {
                try {
                    recognition.start();
                    isListening = true;
                    updateMicUI(true, "Listening...");
                } catch (e) {
                    console.error("Mic start err:", e);
                }
            } else {
                isListening = false;
                try { recognition.stop(); } catch(e) {}
                updateMicUI(false, "Microphone Ready");
            }
        }

        function updateMicUI(listening, statusText) {
            const btn = document.getElementById('btn-toggle-mic');
            const icon = document.getElementById('btn-mic-icon');
            const label = document.getElementById('btn-mic-label');
            const title = document.getElementById('mic-status-text');

            if (listening) {
                btn.className = "btn-mic-card listening";
                icon.textContent = "⏹";
                label.textContent = "Stop Listening";
                title.textContent = statusText || "Listening...";
            } else {
                btn.className = "btn-mic-card";
                icon.textContent = "🎤";
                label.textContent = "Start Listening";
                title.textContent = statusText || "Microphone Ready";
            }
        }

        async function syncHearingTranscript(text) {
            try {
                await fetch('/api/hearing_transcript', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({text: text})
                });
            } catch(e) {}
        }

        function updateAvatarFromText(text) {
            if (!text) return;
            const lower = formatDisplayLabel(text).toLowerCase();
            for (const [key, val] of Object.entries(AVATAR_CONCEPTS)) {
                const searchWord = key.replace(/_/g, ' ').toLowerCase();
                if (lower.includes(searchWord) || text.toLowerCase().includes(key.toLowerCase())) {
                    document.getElementById('avatar-icon').textContent = val.icon;
                    document.getElementById('avatar-title').textContent = formatDisplayLabel(val.title);
                    document.getElementById('avatar-desc').textContent = val.desc;
                    return;
                }
            }
        }

        function resetAvatar() {
            document.getElementById('avatar-icon').textContent = "🤝";
            document.getElementById('avatar-title').textContent = "AFONO Ready";
            document.getElementById('avatar-desc').textContent = "Waiting for words or signs to visualize.";
        }

        // Poll /api/state every 100ms
        async function fetchState() {
            try {
                const res = await fetch('/api/state');
                if (!res.ok) return;
                const data = await res.json();
                updateUI(data);
            } catch (err) {
                console.error("State poll error:", err);
            }
        }
        setInterval(fetchState, 100);

        function updateUI(data) {
            // 1. Gesture & Lifecycle
            const rawGesture = data.current_gesture;
            const gestureDisplay = rawGesture ? formatDisplayLabel(rawGesture) : "—";
            const confidencePct = (data.confidence * 100).toFixed(0);
            const lifecycle = data.lifecycle || "IDLE";
            const humanStatus = HUMAN_LIFECYCLE[lifecycle] || lifecycle;

            document.getElementById('val-gesture').textContent = gestureDisplay;
            document.getElementById('val-confidence').textContent = confidencePct + "%";
            document.getElementById('val-status').textContent = lifecycle;
            document.getElementById('camera-status-label').textContent = humanStatus;

            const badge = document.getElementById('badge-lifecycle');
            badge.textContent = humanStatus;
            badge.className = 'status-badge badge-' + lifecycle;

            // 2. What did you sign? Candidates Panel & Ambiguity Handling
            const cList = document.getElementById('candidates-list');
            const ambigBadge = document.getElementById('ambig-badge');
            const alertBox = document.getElementById('ambig-alert');

            // Snapshot/persist candidates whenever backend reports ambiguity with valid candidates
            if (data.is_ambiguous && Array.isArray(data.candidates) && data.candidates.length > 0) {
                persistentCandidates = data.candidates.slice(0, 3);
                persistentAmbiguous = true;
            } else if (data.lifecycle === "COMMITTED" && Array.isArray(data.recognized_tokens) && data.recognized_tokens.length > 0 && !data.is_ambiguous) {
                // Ambiguity resolved by a real non-ambiguous committed gesture
                persistentCandidates = null;
                persistentAmbiguous = false;
            }

            // Determine active candidates to display
            let activeCandidates = null;
            let isAmbiguous = false;

            if (persistentAmbiguous && persistentCandidates && persistentCandidates.length > 0) {
                // Persist ambiguous candidates and "Not completely sure" across idle pauses until resolved/cleared
                activeCandidates = persistentCandidates;
                isAmbiguous = true;
            } else if (data.candidates && data.candidates.length > 0 && data.lifecycle !== "IDLE") {
                activeCandidates = data.candidates.slice(0, 3);
                isAmbiguous = Boolean(data.is_ambiguous);
            }

            if (activeCandidates && activeCandidates.length > 0) {
                if (isAmbiguous) {
                    if (ambigBadge) ambigBadge.style.display = "inline-block";
                    if (alertBox) alertBox.style.display = "block";
                } else {
                    if (ambigBadge) ambigBadge.style.display = "none";
                    if (alertBox) alertBox.style.display = "none";
                }

                let candHtml = "";
                activeCandidates.forEach(c => {
                    const cleanLbl = formatDisplayLabel(c.label);
                    const pct = Math.round(c.confidence * 100);
                    candHtml += `<button type="button" class="btn btn-candidate-pill" onclick="commitCandidate('${escapeHtml(c.label)}')">${escapeHtml(cleanLbl)} <span class="cand-pct">${pct}%</span></button>`;
                });

                // Stable DOM update: only rewrite if rendered content key changed
                const candKey = activeCandidates.map(c => `${c.label}:${Math.round(c.confidence * 100)}`).join('|') + `|${isAmbiguous}`;
                if (cList.dataset.renderedKey !== candKey) {
                    cList.dataset.renderedKey = candKey;
                    cList.innerHTML = candHtml;
                }
            } else {
                if (ambigBadge) ambigBadge.style.display = "none";
                if (alertBox) alertBox.style.display = "none";
                if (cList.dataset.renderedKey !== "empty") {
                    cList.dataset.renderedKey = "empty";
                    cList.innerHTML = '<span style="font-size: 0.8rem; color: var(--text-muted);">1. — &bull; 2. — &bull; 3. —</span>';
                }
            }

            // 3. Top-3 Candidates (Inside Technical Details)
            if (data.candidates && data.candidates.length > 0) {
                for (let i = 0; i < 3; i++) {
                    const c = data.candidates[i];
                    if (c) {
                        const pct = (c.confidence * 100).toFixed(1);
                        const cleanLabel = formatDisplayLabel(c.label);
                        document.getElementById(`cand-label-${i+1}`).textContent = `${i+1}. ${cleanLabel}`;
                        document.getElementById(`cand-bar-${i+1}`).style.width = pct + "%";
                        document.getElementById(`cand-conf-${i+1}`).textContent = pct + "%";
                    } else {
                        document.getElementById(`cand-label-${i+1}`).textContent = `${i+1}. —`;
                        document.getElementById(`cand-bar-${i+1}`).style.width = "0%";
                        document.getElementById(`cand-conf-${i+1}`).textContent = "0%";
                    }
                }
            }

            // 4. Update Persistent Recognized Tokens and Message State
            // Only strictly committed tokens are accepted into persistentTokens
            const incomingTokens = data.recognized_tokens || [];
            if (incomingTokens.length > 0) {
                persistentTokens = incomingTokens.slice();
                if (persistentTokens.length === 1) {
                    // Single sign: show clean sign name (e.g. "Hello")
                    persistentPhrase = formatDisplayLabel(persistentTokens[0]);
                } else {
                    persistentPhrase = formatDisplayPhrase(data.generated_phrase || "");
                }
                persistentMethod = data.generation_method || (persistentTokens.length === 1 ? 'direct' : 'template');
                // Any pending ambiguity is resolved by non-ambiguous committed tokens
                if (!data.is_ambiguous) {
                    persistentCandidates = null;
                    persistentAmbiguous = false;
                }
            } else if (persistentTokens.length === 0 && data.finalized_utterance && data.finalized_utterance.length > 0) {
                // If initial page load has finalized utterance
                persistentTokens = data.finalized_utterance.slice();
                if (persistentTokens.length === 1) {
                    persistentPhrase = formatDisplayLabel(persistentTokens[0]);
                } else {
                    persistentPhrase = formatDisplayPhrase(data.generated_phrase || "");
                }
                persistentMethod = data.generation_method || 'template';
            }

            // Render Recognized Tokens Flow
            const flowContainer = document.getElementById('tokens-flow-container');
            const tokenCountBadge = document.getElementById('tokens-count-badge');
            if (tokenCountBadge) {
                tokenCountBadge.textContent = persistentTokens.length + " tokens";
            }

            if (persistentTokens.length === 0) {
                if (flowContainer.dataset.tokensKey !== "") {
                    flowContainer.innerHTML = '<span class="tokens-empty">Perform signs in front of the camera to assemble your message...</span>';
                    flowContainer.dataset.tokenCount = "0";
                    flowContainer.dataset.tokensKey = "";
                    if (!isListening) {
                        resetAvatar();
                    }
                }
            } else {
                const tokensKey = persistentTokens.join("|");
                if (flowContainer.dataset.tokensKey !== tokensKey) {
                    const prevCount = parseInt(flowContainer.dataset.tokenCount || "0", 10);
                    let html = "";
                    persistentTokens.forEach((tok, idx) => {
                        const cleanName = formatDisplayLabel(tok);
                        const isNew = idx >= prevCount;
                        const animClass = isNew ? " token-pill-new" : "";
                        html += `<span class="token-pill${animClass}">${escapeHtml(cleanName)}</span>`;
                        if (idx < persistentTokens.length - 1) {
                            html += `<span class="token-arrow">→</span>`;
                        }
                    });
                    flowContainer.innerHTML = html;
                    flowContainer.dataset.tokenCount = String(persistentTokens.length);
                    flowContainer.dataset.tokensKey = tokensKey;

                    // Sync avatar with latest token when not listening to speech
                    if (!isListening) {
                        updateAvatarFromText(persistentTokens[persistentTokens.length - 1]);
                    }
                }
            }

            // 5. Message Translation Display (Persists across idle webcam pauses)
            const transText = document.getElementById('translation-text');
            currentPhrase = persistentPhrase;

            if (persistentPhrase && persistentPhrase.trim() !== '') {
                transText.textContent = `"${persistentPhrase}"`;
                transText.className = "translation-text";
            } else if (persistentAmbiguous && persistentCandidates && persistentCandidates.length > 0) {
                // Ambiguous state without committed tokens yet: keep prompting without clearing
                transText.textContent = "Select a suggested sign above or re-sign clearly...";
                transText.className = "translation-text empty";
            } else {
                // Only write waiting text when there is genuinely no active message and no active ambiguity
                transText.textContent = "(Waiting for recognized signs...)";
                transText.className = "translation-text empty";
            }

            // Method badge
            const methodBadge = document.getElementById('method-badge');
            const method = persistentMethod || "empty";
            methodBadge.textContent = method === 'template' ? 'Template' : (method === 'fallback' ? 'Concatenated' : 'Direct');
            methodBadge.className = `method-badge method-${method}`;

            // TTS Audio status
            const audioStatus = document.getElementById('tts-audio-status');
            if (data.is_speaking) {
                audioStatus.style.display = 'inline-flex';
            } else {
                audioStatus.style.display = 'none';
            }

            // Sync hearing transcripts if chatMessages empty on page load
            if (chatMessages.length === 0 && data.hearing_transcripts && data.hearing_transcripts.length > 0) {
                data.hearing_transcripts.forEach(ht => {
                    chatMessages.push({ sender: 'hearing', text: formatDisplayPhrase(ht.text), time: ht.timestamp || 'Speech' });
                });
                renderChatStream();
            }
        }

        // Candidate manual confirmation
        async function commitCandidate(label) {
            if (!label) return;
            persistentCandidates = null;
            persistentAmbiguous = false;
            const cList = document.getElementById('candidates-list');
            if (cList) cList.dataset.renderedKey = "";
            try {
                const res = await fetch('/api/commit_candidate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({label: label})
                });
                if (res.ok) {
                    const data = await res.json();
                    if (data.state) {
                        updateUI(data.state);
                    }
                }
            } catch (err) {
                console.error("Candidate commit error:", err);
            }
        }

        // Typed message sending for hearing user
        async function sendHearingText() {
            const input = document.getElementById('hearing-text-input');
            const text = (input.value || "").trim();
            if (!text) return;
            addChatMessage('hearing', text);
            updateAvatarFromText(text);
            syncHearingTranscript(text);
            input.value = "";
        }

        // Controls
        async function triggerSpeak() {
            if (!currentPhrase) {
                console.log("No phrase to speak.");
                return;
            }

            const cleanText = formatDisplayPhrase(currentPhrase);

            // Add to conversation log if not already there
            addChatMessage('isl', cleanText);

            // 1. Trigger backend pyttsx3 offline TTS
            fetch('/api/speak', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({text: cleanText})
            });

            // 2. Client-side browser Web Speech API dual fallback
            if ('speechSynthesis' in window) {
                window.speechSynthesis.cancel();
                const utter = new SpeechSynthesisUtterance(cleanText);
                utter.rate = 0.95;
                window.speechSynthesis.speak(utter);
            }
        }

        async function triggerFinalize() {
            if (currentPhrase) {
                addChatMessage('isl', formatDisplayPhrase(currentPhrase));
            }
            // Explicit user finalize: reset active translation buffer
            persistentTokens = [];
            persistentPhrase = "";
            persistentMethod = "empty";
            persistentCandidates = null;
            persistentAmbiguous = false;
            currentPhrase = "";

            const transText = document.getElementById('translation-text');
            if (transText) {
                transText.textContent = "(Waiting for recognized signs...)";
                transText.className = "translation-text empty";
            }
            const flowContainer = document.getElementById('tokens-flow-container');
            if (flowContainer) {
                flowContainer.innerHTML = '<span class="tokens-empty">Perform signs in front of the camera to assemble your message...</span>';
                flowContainer.dataset.tokenCount = "0";
                flowContainer.dataset.tokensKey = "";
            }
            const tokenCountBadge = document.getElementById('tokens-count-badge');
            if (tokenCountBadge) tokenCountBadge.textContent = "0 tokens";
            resetAvatar();

            await fetch('/api/finalize', { method: 'POST' });
        }

        async function triggerClear() {
            persistentCandidates = null;
            persistentAmbiguous = false;
            persistentTokens = [];
            persistentPhrase = "";
            persistentMethod = "empty";
            currentPhrase = "";

            const transText = document.getElementById('translation-text');
            if (transText) {
                transText.textContent = "(Waiting for recognized signs...)";
                transText.className = "translation-text empty";
            }
            const flowContainer = document.getElementById('tokens-flow-container');
            if (flowContainer) {
                flowContainer.innerHTML = '<span class="tokens-empty">Perform signs in front of the camera to assemble your message...</span>';
                flowContainer.dataset.tokenCount = "0";
                flowContainer.dataset.tokensKey = "";
            }
            const tokenCountBadge = document.getElementById('tokens-count-badge');
            if (tokenCountBadge) tokenCountBadge.textContent = "0 tokens";

            const cList = document.getElementById('candidates-list');
            if (cList) {
                cList.dataset.renderedKey = "empty";
                cList.innerHTML = '<span style="font-size: 0.8rem; color: var(--text-muted);">1. — &bull; 2. — &bull; 3. —</span>';
            }
            const ambigBadge = document.getElementById('ambig-badge');
            if (ambigBadge) ambigBadge.style.display = "none";
            const alertBox = document.getElementById('ambig-alert');
            if (alertBox) alertBox.style.display = "none";

            await fetch('/api/clear', { method: 'POST' });
            resetAvatar();
        }

        async function triggerReset() {
            persistentCandidates = null;
            persistentAmbiguous = false;
            persistentTokens = [];
            persistentPhrase = "";
            persistentMethod = "empty";
            currentPhrase = "";
            lastLoggedHistoryCount = 0;

            const transText = document.getElementById('translation-text');
            if (transText) {
                transText.textContent = "(Waiting for recognized signs...)";
                transText.className = "translation-text empty";
            }
            const flowContainer = document.getElementById('tokens-flow-container');
            if (flowContainer) {
                flowContainer.innerHTML = '<span class="tokens-empty">Perform signs in front of the camera to assemble your message...</span>';
                flowContainer.dataset.tokenCount = "0";
                flowContainer.dataset.tokensKey = "";
            }
            const tokenCountBadge = document.getElementById('tokens-count-badge');
            if (tokenCountBadge) tokenCountBadge.textContent = "0 tokens";

            const cList = document.getElementById('candidates-list');
            if (cList) {
                cList.dataset.renderedKey = "empty";
                cList.innerHTML = '<span style="font-size: 0.8rem; color: var(--text-muted);">1. — &bull; 2. — &bull; 3. —</span>';
            }
            const ambigBadge = document.getElementById('ambig-badge');
            if (ambigBadge) ambigBadge.style.display = "none";
            const alertBox = document.getElementById('ambig-alert');
            if (alertBox) alertBox.style.display = "none";

            await fetch('/api/reset', { method: 'POST' });
            chatMessages = [];
            renderChatStream();
            resetAvatar();
        }

        // Keyboard Shortcuts
        document.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

            if (e.code === 'Space') {
                e.preventDefault();
                triggerFinalize();
            } else if (e.key === 's' || e.key === 'S') {
                e.preventDefault();
                triggerSpeak();
            } else if (e.key === 'c' || e.key === 'C') {
                e.preventDefault();
                triggerClear();
            } else if (e.key === 'r' || e.key === 'R') {
                e.preventDefault();
                triggerReset();
            }
        });

        // Initialize STT on page load
        window.addEventListener('DOMContentLoaded', () => {
            initSTT();
        });
    </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Video Streamer & State Manager (FROZEN & PRESERVED)
# ---------------------------------------------------------------------------

class VideoCameraManager:
    """
    Manages live camera capture, real-time ML inference, and frame encoding.
    """

    def __init__(self, camera_index: int = 0, mock_mode: bool = False):
        self.camera_index = camera_index
        self.mock_mode = mock_mode
        self.engine = AFONORealtimeEngine(idle_timeout_seconds=None)
        # Disable passive 3-second auto-finalization ONLY for the interactive communication UI
        self.engine.continuous_recognizer.idle_timeout_seconds = None
        self.tts = TextToSpeech()

        self.cap = None
        self.is_running = False
        self.current_frame_jpeg: Optional[bytes] = None
        self.lock = threading.Lock()
        self.hearing_transcripts: List[Dict[str, str]] = []
        self.latest_state: Dict[str, Any] = self._empty_state()

        if not self.mock_mode:
            self._start_camera()

    def _empty_state(self) -> Dict[str, Any]:
        return {
            "current_gesture": None,
            "confidence": 0.0,
            "percentage": 0.0,
            "lifecycle": "IDLE",
            "is_ambiguous": False,
            "candidates": [],
            "recognized_tokens": [],
            "current_utterance": "",
            "finalized_utterance": [],
            "generated_phrase": "",
            "generation_method": "empty",
            "token_count": 0,
            "history_count": 0,
            "is_speaking": False,
            "hearing_transcripts": [],
            "latest_hearing_text": "",
        }

    def _start_camera(self):
        """Open physical webcam device."""
        print(f"[INFO] Opening webcam index {self.camera_index}...")
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"[WARN] Camera {self.camera_index} not accessible. Falling back to mock mode.")
            self.mock_mode = True
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
        self.is_running = True
        self.worker_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.worker_thread.start()

    def _capture_loop(self):
        """Continuous camera capture and inference processing loop."""
        prev_time = time.time()
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-5)
            prev_time = curr_time

            # 1. Native frame processed by MediaPipe & LSTM pipeline
            pred_result, telemetry = self.engine.process_frame(frame, timestamp=curr_time)

            # 2. Display frame mirrored for user preview
            display_frame = cv2.flip(frame, 1)

            # 3. Clean, human-centered camera presentation rendered (no old technical HUD)
            clean_frame = self.engine.draw_clean_view(display_frame, pred_result, is_mirrored=True)

            # 4. Encode frame to JPEG
            ret_encode, buffer = cv2.imencode(".jpg", clean_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret_encode:
                with self.lock:
                    self.current_frame_jpeg = buffer.tobytes()

            # 5. Extract state snapshot for web client
            self._update_state(pred_result, telemetry)

            time.sleep(0.01)

    def _update_state(self, pred_result: PredictionResult, telemetry: Dict[str, Any]):
        """Synchronize telemetry into UI state dictionary."""
        cont_res: Optional[ContinuousRecognitionResult] = telemetry.get("continuous")

        cands = [
            {"label": c.label, "confidence": float(c.confidence)}
            for c in (pred_result.candidates or [])[:3]
        ]

        active_tokens = cont_res.recognized_tokens if cont_res else []
        phrase = cont_res.generated_phrase if cont_res else ""
        method = cont_res.generation_method if cont_res else "empty"

        with self.lock:
            self.latest_state = {
                "current_gesture": pred_result.label,
                "confidence": float(pred_result.confidence),
                "percentage": float(pred_result.percentage),
                "lifecycle": pred_result.lifecycle.value,
                "is_ambiguous": bool(pred_result.is_ambiguous),
                "candidates": cands,
                "recognized_tokens": active_tokens,
                "current_utterance": " → ".join(active_tokens) if active_tokens else "",
                "finalized_utterance": cont_res.finalized_utterance if cont_res else [],
                "generated_phrase": phrase,
                "generation_method": method,
                "token_count": len(active_tokens),
                "history_count": len(self.engine.continuous_recognizer.utterance_history),
                "is_speaking": self.tts.is_speaking(),
                "hearing_transcripts": list(self.hearing_transcripts),
                "latest_hearing_text": self.hearing_transcripts[-1]["text"] if self.hearing_transcripts else "",
            }

    def get_frame(self) -> bytes:
        """Retrieve latest encoded JPEG frame."""
        with self.lock:
            if self.current_frame_jpeg is not None:
                return self.current_frame_jpeg

        # Mock frame placeholder if camera is inactive
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(dummy, "AFONO Stream Standby / Mock Mode", (80, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (79, 70, 229), 2)
        _, buf = cv2.imencode(".jpg", dummy)
        return buf.tobytes()

    def get_state(self) -> Dict[str, Any]:
        """Retrieve thread-safe copy of latest recognition state."""
        with self.lock:
            return dict(self.latest_state)

    def speak(self, text: Optional[str] = None) -> bool:
        """Vocalize current phrase aloud using TextToSpeech."""
        if not text:
            with self.lock:
                tokens = self.latest_state.get("recognized_tokens") or []
                fin = self.latest_state.get("finalized_utterance") or []
                all_toks = tokens or fin
                if len(all_toks) == 1:
                    text = format_display_label(all_toks[0])
                else:
                    text = self.latest_state.get("generated_phrase", "")
        if not text:
            return False
        clean_text = format_display_phrase(text)
        if not clean_text:
            return False
        return self.tts.speak(clean_text, block=False)

    def commit_candidate(self, label: str) -> Dict[str, Any]:
        """Manually commit a selected candidate token (resolving ambiguity or manual candidate pick)."""
        if not label:
            return dict(self.latest_state)
        pred = PredictionResult(
            label=label,
            confidence=0.95,
            candidates=[Candidate(label=label, confidence=0.95)],
            lifecycle=GestureLifecycle.COMMITTED,
            is_stable=True,
            is_detecting=True,
            is_ambiguous=False,
            is_committed=True,
            telemetry={"manual_selection": True},
        )
        cont_res = self.engine.continuous_recognizer.process(pred)
        # Reset inference buffer and stabilizer for next gesture
        self.engine.raw_buffer.clear()
        self.engine.stabilizer.reset()
        self._update_state(pred, {"continuous": cont_res})
        return dict(self.latest_state)

    def finalize(self) -> Dict[str, Any]:
        """Manually finalize active utterance."""
        fin_res = self.engine.continuous_recognizer.finalize()
        with self.lock:
            self.latest_state["recognized_tokens"] = []
            self.latest_state["finalized_utterance"] = fin_res.finalized_utterance
            self.latest_state["generated_phrase"] = fin_res.generated_phrase
            self.latest_state["generation_method"] = fin_res.generation_method
            self.latest_state["token_count"] = 0
            self.latest_state["history_count"] = len(self.engine.continuous_recognizer.utterance_history)
        return dict(self.latest_state)

    def clear(self) -> Dict[str, Any]:
        """Clear active token buffer."""
        self.engine.continuous_recognizer.clear()
        self.engine.stabilizer.reset()
        self.engine.raw_buffer.clear()
        with self.lock:
            self.latest_state["recognized_tokens"] = []
            self.latest_state["current_utterance"] = ""
            self.latest_state["token_count"] = 0
        return dict(self.latest_state)

    def reset_all(self) -> Dict[str, Any]:
        """Wipe active tokens, history, and hearing transcripts."""
        self.engine.continuous_recognizer.reset_all()
        self.engine.stabilizer.reset()
        self.engine.raw_buffer.clear()
        with self.lock:
            self.hearing_transcripts.clear()
            self.latest_state = self._empty_state()
        return dict(self.latest_state)

    def add_hearing_transcript(self, text: str) -> Dict[str, Any]:
        """Append transcript from hearing user speech."""
        with self.lock:
            entry = {
                "text": text,
                "timestamp": time.strftime("%H:%M"),
            }
            self.hearing_transcripts.append(entry)
            self.latest_state["hearing_transcripts"] = list(self.hearing_transcripts)
            self.latest_state["latest_hearing_text"] = text
            return entry

    def clear_hearing_transcripts(self):
        """Wipe hearing transcript list."""
        with self.lock:
            self.hearing_transcripts.clear()
            self.latest_state["hearing_transcripts"] = []
            self.latest_state["latest_hearing_text"] = ""

    def close(self):
        """Release camera and inference resources."""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
        self.engine.close()
        self.tts.stop()


# ---------------------------------------------------------------------------
# Flask Application Factory
# ---------------------------------------------------------------------------

def create_app(camera_manager: Optional[VideoCameraManager] = None) -> Flask:
    """Create configured Flask web application."""
    app = Flask(__name__)
    cm = camera_manager if camera_manager is not None else VideoCameraManager(mock_mode=True)
    app.config["CAMERA_MANAGER"] = cm

    @app.route("/")
    def index():
        return render_template_string(HOMEPAGE_TEMPLATE)

    @app.route("/app")
    @app.route("/communication")
    @app.route("/demo")
    def app_communication():
        return render_template_string(UI_HTML_TEMPLATE)

    @app.route("/video_feed")
    def video_feed():
        def gen():
            while True:
                frame_bytes = cm.get_frame()
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                time.sleep(0.033)  # ~30 FPS

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/state")
    def api_state():
        return jsonify(cm.get_state())

    @app.route("/api/speak", methods=["POST"])
    def api_speak():
        data = request.get_json(silent=True) or {}
        text = data.get("text")
        success = cm.speak(text)
        return jsonify({"status": "ok" if success else "empty", "spoken": bool(success)})

    @app.route("/api/finalize", methods=["POST"])
    def api_finalize():
        state = cm.finalize()
        return jsonify({"status": "ok", "state": state})

    @app.route("/api/clear", methods=["POST"])
    def api_clear():
        state = cm.clear()
        return jsonify({"status": "ok", "state": state})

    @app.route("/api/reset", methods=["POST"])
    def api_reset():
        state = cm.reset_all()
        return jsonify({"status": "ok", "state": state})

    @app.route("/api/hearing_transcript", methods=["GET", "POST"])
    def api_hearing_transcript():
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            text = (data.get("text") or "").strip()
            if text:
                entry = cm.add_hearing_transcript(text)
                return jsonify({"status": "ok", "entry": entry})
            return jsonify({"status": "empty", "entry": None})
        else:
            return jsonify({
                "status": "ok",
                "transcripts": cm.get_state().get("hearing_transcripts", [])
            })

    @app.route("/api/commit_candidate", methods=["POST"])
    def api_commit_candidate():
        data = request.get_json(silent=True) or {}
        label = data.get("label") or data.get("token")
        state = cm.commit_candidate(label)
        return jsonify({"status": "ok", "state": state})

    @app.route("/api/clear_hearing", methods=["POST"])
    def api_clear_hearing():
        cm.clear_hearing_transcripts()
        return jsonify({"status": "ok"})

    return app


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="AFONO Communication UI Web Server")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--port", type=int, default=5000, help="Web server port (default: 5000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--mock", action="store_true", help="Run without physical webcam")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("\n" + "=" * 70)
    print("  AFONO HUMAN-CENTERED TWO-WAY COMMUNICATION APPLICATION")
    print("=" * 70)
    print(f"  Camera Index  : {args.camera} (mock: {args.mock})")
    print(f"  Local URL     : http://{args.host}:{args.port}")
    print("  Two-Way Flow  : ISL User (Camera -> Speech) ↔ Hearing User (Mic -> Text)")
    print("  Controls      : SPACE (Finalize) | S (Speak) | C (Clear) | R (Reset)")
    print("=" * 70 + "\n")

    camera_manager = VideoCameraManager(camera_index=args.camera, mock_mode=args.mock)
    app = create_app(camera_manager=camera_manager)

    try:
        app.run(host=args.host, port=args.port, debug=False, threaded=True)
    finally:
        camera_manager.close()
