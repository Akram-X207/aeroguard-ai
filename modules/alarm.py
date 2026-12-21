"""
COCKPIT GUARD - AUDIBLE ALARM CONTROLLER
Synthesizes clean aviation-style warning tones (zero extra dependencies),
enforces per-level cooldowns with instant escalation bypass, and exposes a
short audio-suppression window so speaker output does not trigger a microphone
feedback loop in YAMNet / Vosk.
"""

from __future__ import annotations

import base64
import io
import math
import struct
import threading
import time
import wave
from typing import Callable, Dict, Optional, Tuple

try:
    import winsound
except ImportError:
    winsound = None

try:
    import sounddevice as _sd
except ImportError:
    _sd = None


ALARM_LEVEL_RANK: Dict[str, int] = {
    "NORMAL": 0,
    "CONFIRM": 1,
    "ADVISORY": 2,
    "CRITICAL": 3,
}

DEFAULT_COOLDOWNS: Dict[str, float] = {
    "CONFIRM": 6.0,
    "ADVISORY": 4.0,
    "CRITICAL": 3.0,
}

SAMPLE_RATE = 22050
# (frequency_hz, duration_seconds); frequency <= 0 emits silence.
_TONE_PATTERNS: Dict[str, Tuple[Tuple[float, float], ...]] = {
    # Single clean attention chime (~0.24 s)
    "CONFIRM": (
        (880.0, 0.24),
    ),
    # Double hi-lo Master Caution chime (~0.44 s)
    "ADVISORY": (
        (988.0, 0.16),
        (0.0, 0.06),
        (740.0, 0.22),
    ),
    # Triple alternating Master Warning tone (~0.78 s)
    "CRITICAL": (
        (1320.0, 0.13),
        (880.0, 0.13),
        (1320.0, 0.13),
        (880.0, 0.13),
        (1320.0, 0.13),
        (880.0, 0.13),
    ),
}


def build_alarm_wav(level: str, volume: float = 0.55) -> Tuple[bytes, float]:
    """Build an in-memory mono 16-bit PCM WAV for the requested alert level."""
    pattern = _TONE_PATTERNS.get(level, _TONE_PATTERNS["CONFIRM"])
    vol = max(0.05, min(1.0, float(volume)))
    pcm = bytearray()
    total_samples = 0

    for freq, dur in pattern:
        n_samples = max(1, int(SAMPLE_RATE * dur))
        fade_samples = min(int(SAMPLE_RATE * 0.012), max(1, n_samples // 4))
        total_samples += n_samples

        if freq <= 0.0:
            pcm.extend(b"\x00\x00" * n_samples)
            continue

        two_pi_f = 2.0 * math.pi * freq / SAMPLE_RATE
        for i in range(n_samples):
            if i < fade_samples:
                env = i / fade_samples
            elif i >= n_samples - fade_samples:
                env = (n_samples - 1 - i) / fade_samples
            else:
                env = 1.0
            # Blend a soft second harmonic so tones sound crisp on laptop speakers.
            sample = (0.82 * math.sin(two_pi_f * i) + 0.18 * math.sin(2.0 * two_pi_f * i))
            val = int(max(-32767, min(32767, round(sample * env * vol * 32767.0))))
            pcm.extend(struct.pack("<h", val))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(bytes(pcm))

    return buf.getvalue(), total_samples / SAMPLE_RATE


_WAV_CACHE: Dict[str, Tuple[bytes, float]] = {}


def get_alarm_wav(level: str) -> Tuple[bytes, float]:
    normalized = level if level in _TONE_PATTERNS else "CONFIRM"
    cached = _WAV_CACHE.get(normalized)
    if cached is None:
        cached = build_alarm_wav(normalized)
        _WAV_CACHE[normalized] = cached
    return cached


def get_alarm_wav_base64(level: str) -> str:
    """Return base64-encoded WAV suitable for HTML5 browser audio alerts."""
    wav_bytes, _ = get_alarm_wav(level)
    return base64.b64encode(wav_bytes).decode("ascii")


def default_play_sound(level: str) -> None:
    """Play synthesized WAV synchronously (intended to run on a daemon thread).

    Cross-platform: uses winsound on Windows, sounddevice on Linux/macOS (or as
    fallback), and gracefully prints to stdout when no audio output exists.
    """
    wav_bytes, _ = get_alarm_wav(level)
    if winsound is not None:
        try:
            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
            return
        except Exception:
            pass
        try:
            for freq, dur in _TONE_PATTERNS.get(level, _TONE_PATTERNS["CONFIRM"]):
                if freq <= 0.0:
                    time.sleep(dur)
                else:
                    winsound.Beep(int(freq), max(40, int(dur * 1000)))
            return
        except Exception as err:
            print("Alarm sound error:", err)
    if _sd is not None:
        try:
            import numpy as _np
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
                sr = wf.getframerate()
            samples = _np.frombuffer(raw, dtype=_np.int16).astype(_np.float32) / 32768.0
            _sd.play(samples, samplerate=sr, blocking=True)
            return
        except Exception as err:
            print("Alarm audio fallback error:", err)
    print(f"COCKPIT ALARM [{level}]")


class CockpitAlarm:
    """Thread-safe alarm dispatcher with cooldown, escalation bypass, and mic guard."""

    def __init__(
        self,
        enabled: bool = True,
        min_level: str = "CONFIRM",
        cooldowns: Optional[Dict[str, float]] = None,
        feedback_guard_seconds: float = 0.45,
        play_fn: Optional[Callable[[str], None]] = None,
        async_play: bool = True,
        clock: Optional[Callable[[], float]] = None,
    ):
        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._min_level = (
            min_level if min_level in ALARM_LEVEL_RANK and min_level != "NORMAL" else "CONFIRM"
        )
        self._cooldowns = dict(DEFAULT_COOLDOWNS)
        if cooldowns:
            self._cooldowns.update({k: float(v) for k, v in cooldowns.items()})
        self._feedback_guard_seconds = max(0.0, float(feedback_guard_seconds))
        self._play_fn = play_fn or default_play_sound
        self._async_play = bool(async_play)
        self._clock = clock or time.monotonic

        self._playing = False
        self._suppress_audio_until = 0.0
        self._last_alarm_time = -1e9
        self._last_level = "NORMAL"
        self._last_reason = ""

    def set_config(self, enabled: Optional[bool] = None, min_level: Optional[str] = None) -> None:
        with self._lock:
            if enabled is not None:
                self._enabled = bool(enabled)
            if min_level in ALARM_LEVEL_RANK and min_level != "NORMAL":
                self._min_level = str(min_level)

    def should_suppress_audio(self, now: Optional[float] = None) -> bool:
        ts = self._clock() if now is None else float(now)
        with self._lock:
            return self._playing or ts < self._suppress_audio_until

    def reset_level(self, now: Optional[float] = None, quiet_seconds: float = 2.0) -> None:
        """Reset tracked escalation level after conditions stay NORMAL briefly."""
        ts = self._clock() if now is None else float(now)
        with self._lock:
            if self._last_level != "NORMAL" and (ts - self._last_alarm_time) >= quiet_seconds:
                self._last_level = "NORMAL"
                self._last_reason = ""

    def trigger(
        self,
        level: str,
        reason: str = "",
        force: bool = False,
        now: Optional[float] = None,
    ) -> bool:
        normalized = str(level or "NORMAL").upper()
        rank = ALARM_LEVEL_RANK.get(normalized, 0)
        if rank <= 0:
            return False

        ts = self._clock() if now is None else float(now)
        with self._lock:
            if not force:
                if not self._enabled:
                    return False
                min_rank = ALARM_LEVEL_RANK.get(self._min_level, 1)
                if rank < min_rank:
                    return False

            if self._playing:
                return False

            prev_rank = ALARM_LEVEL_RANK.get(self._last_level, 0)
            escalated = rank > prev_rank and prev_rank > 0
            cooldown = self._cooldowns.get(normalized, 4.0)
            if not force and not escalated and (ts - self._last_alarm_time) < cooldown:
                return False

            _, est_dur = get_alarm_wav(normalized)
            self._playing = True
            self._last_alarm_time = ts
            self._last_level = normalized
            self._last_reason = str(reason or normalized)
            self._suppress_audio_until = ts + est_dur + self._feedback_guard_seconds

        def _runner() -> None:
            try:
                self._play_fn(normalized)
            finally:
                end_ts = self._clock() if now is None else ts + est_dur
                with self._lock:
                    self._suppress_audio_until = max(
                        self._suppress_audio_until,
                        end_ts + self._feedback_guard_seconds,
                    )
                    self._playing = False

        if self._async_play:
            threading.Thread(target=_runner, daemon=True).start()
        else:
            _runner()
        return True

    def status_snapshot(self) -> Dict[str, object]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "min_level": self._min_level,
                "playing": self._playing,
                "last_level": self._last_level,
                "last_reason": self._last_reason,
                "last_time": self._last_alarm_time,
                "suppress_audio_until": self._suppress_audio_until,
            }
