"""
afono_core.tts
--------------
Isolated Offline Text-to-Speech (TTS) Engine for AFONO.

Features:
- 100% offline and local (zero cloud dependencies, zero external network APIs).
- Uses pyttsx3 (SAPI5 on Windows) with an automatic PowerShell SAPI fallback.
- Thread-safe background execution so speech synthesis never stalls the real-time
  video/inference loop.
- Safe empty/whitespace phrase handling.
- Configurable rate and volume.
- Easily swappable or replaceable for future TTS upgrades.
"""

import sys
import threading
import queue
import subprocess
from typing import Optional


def sanitize_for_tts(text: str) -> str:
    """
    Sanitize text before speech synthesis so internal model formatting
    symbols ('+', '_') are never pronounced as 'plus' or 'underscore'.
    E.g. 'Help + Thank_you' -> 'Help, Thank you.'
         'Thank_you' -> 'Thank you'
         'Good_morning' -> 'Good morning'
    """
    if not text:
        return ""
    s = str(text).strip()
    if not s:
        return ""

    if "+" in s:
        # Split tokens/segments joined by '+'
        parts = [p.strip().replace("_", " ").rstrip(".?!,") for p in s.split("+") if p.strip()]
        if parts:
            clean = ", ".join(parts)
            if not clean.endswith((".", "!", "?")):
                clean += "."
            return clean

    return s.replace("_", " ")


class TextToSpeech:
    """
    Thread-safe, non-blocking offline Text-to-Speech synthesizer.
    """

    def __init__(self, rate: int = 165, volume: float = 1.0):
        self.rate = rate
        self.volume = volume
        self._is_speaking = False
        self._speech_queue = queue.Queue()
        self._worker_thread = None
        self._stop_event = threading.Event()
        self._init_worker()

    def _init_worker(self):
        """Start daemon worker thread for non-blocking speech playback."""
        self._worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._worker_thread.start()

    def _speech_worker(self):
        """Dedicated worker thread handling speech synthesis requests."""
        while not self._stop_event.is_set():
            try:
                item = self._speech_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            text, done_event = item
            self._is_speaking = True
            try:
                self._synthesize(text)
            except Exception as e:
                print(f"[TTS ERROR] Speech synthesis failed: {e}", file=sys.stderr)
            finally:
                self._is_speaking = False
                if done_event is not None:
                    done_event.set()
                self._speech_queue.task_done()

    def _synthesize(self, text: str):
        """Synthesize text using pyttsx3 or fallback to Windows SAPI."""
        # 1. Try pyttsx3 first
        try:
            import pyttsx3
            # Initialize engine inside worker thread for COM apartment safety
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            del engine
            return
        except Exception as pyttsx3_err:
            # 2. Fallback to Windows SAPI via PowerShell subprocess
            if sys.platform == "win32":
                clean_text = text.replace("'", "''").replace('"', '`"')
                cmd = [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(New-Object -ComObject SAPI.SpVoice).Speak('{clean_text}')",
                ]
                subprocess.run(cmd, capture_output=True, timeout=10)
            else:
                raise pyttsx3_err

    def speak(self, text: str, block: bool = False) -> bool:
        """
        Speak the provided text aloud.

        Args:
            text: Phrase or sentence to speak.
            block: If True, waits until speech completes before returning.
                   If False, returns immediately and speaks in background.

        Returns:
            True if text was queued/spoken, False if text was empty or invalid.
        """
        if not text or not str(text).strip():
            return False

        clean_text = sanitize_for_tts(text)
        if not clean_text:
            return False

        done_event = threading.Event() if block else None
        self._speech_queue.put((clean_text, done_event))

        if block and done_event is not None:
            done_event.wait(timeout=15.0)

        return True

    def is_speaking(self) -> bool:
        """Return True if TTS is currently vocalizing."""
        return self._is_speaking or not self._speech_queue.empty()

    def stop(self):
        """Clear queue and terminate background worker."""
        self._stop_event.set()
        while not self._speech_queue.empty():
            try:
                self._speech_queue.get_nowait()
                self._speech_queue.task_done()
            except queue.Empty:
                break


# Singleton default instance
_default_tts = TextToSpeech()


def speak(text: str, block: bool = False) -> bool:
    """Convenience module-level speech function."""
    return _default_tts.speak(text, block=block)
