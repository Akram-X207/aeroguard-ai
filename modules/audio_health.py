"""
AeroGuard AI - Audio / Microphone Health Monitor.

Mirrors CameraHealthMonitor for the microphone channel. Classifies incoming
16 kHz audio chunks into one of five conditions:

    NORMAL            microphone healthy and capturing ambient/speech audio
    HIGH_NOISE_FLOOR  sustained loud cabin/background noise impairing AI
    CLIPPING          severe amplitude saturation / distortion
    SILENT_OR_DEAD    suspicious digital zero / dead-mic signal
    DISCONNECTED      stream error or stalled audio callback

All alerts are debounced with per-condition timers and recovery hysteresis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import config
except ImportError:
    config = None

NORMAL = "NORMAL"
HIGH_NOISE_FLOOR = "HIGH_NOISE_FLOOR"
CLIPPING = "CLIPPING"
SILENT_OR_DEAD = "SILENT_OR_DEAD"
DISCONNECTED = "DISCONNECTED"

BAD_STATES = (HIGH_NOISE_FLOOR, CLIPPING, SILENT_OR_DEAD, DISCONNECTED)
PRIORITY = {
    NORMAL: 0,
    HIGH_NOISE_FLOOR: 1,
    CLIPPING: 2,
    SILENT_OR_DEAD: 3,
    DISCONNECTED: 4,
}
LABEL = {
    HIGH_NOISE_FLOOR: "High background noise floor",
    CLIPPING: "Microphone signal clipping",
    SILENT_OR_DEAD: "Microphone appears silent/dead",
    DISCONNECTED: "Microphone disconnected",
}
ACTION = {
    HIGH_NOISE_FLOOR: "Reduce background noise or adjust mic gain.",
    CLIPPING: "Lower microphone input gain to prevent distortion.",
    SILENT_OR_DEAD: "Check microphone mute switch and OS input permissions.",
    DISCONNECTED: "Reconnect or reselect an active microphone device.",
}


def _cfg(name: str, default):
    return getattr(config, name, default) if config is not None else default


@dataclass
class AudioHealthConfig:
    dead_rms_threshold: float = 1e-5
    clip_abs_threshold: float = 0.98
    clip_ratio_threshold: float = 0.02
    high_noise_rms_threshold: float = 0.22
    confirm_checks: int = 3
    recovery_seconds: float = 8.0
    alert_seconds: Dict[str, float] = field(default_factory=lambda: {
        HIGH_NOISE_FLOOR: 12.0,
        CLIPPING: 5.0,
        SILENT_OR_DEAD: 10.0,
        DISCONNECTED: 4.0,
    })

    @classmethod
    def from_config(cls) -> "AudioHealthConfig":
        c = cls()
        c.dead_rms_threshold = float(_cfg("AUDIO_DEAD_RMS_THRESHOLD", c.dead_rms_threshold))
        c.clip_abs_threshold = float(_cfg("AUDIO_CLIP_ABS_THRESHOLD", c.clip_abs_threshold))
        c.clip_ratio_threshold = float(_cfg("AUDIO_CLIP_RATIO_THRESHOLD", c.clip_ratio_threshold))
        c.high_noise_rms_threshold = float(_cfg("AUDIO_HIGH_NOISE_RMS", c.high_noise_rms_threshold))
        c.confirm_checks = int(_cfg("AUDIO_HEALTH_CONFIRM_CHECKS", c.confirm_checks))
        c.recovery_seconds = float(_cfg("AUDIO_HEALTH_RECOVERY_TIME", c.recovery_seconds))
        return c


@dataclass
class AudioHealth:
    condition: str = "NOT CHECKED"
    raw: str = "NOT CHECKED"
    problem_seconds: int = 0
    seconds_to_alert: int = 0
    alert_active: bool = False
    alert_level: str = "NORMAL"
    message: str = ""
    recovering: bool = False
    recovery_remaining: int = 0
    status_text: str = "AUDIO NOT CHECKED"
    severity: str = "ok"
    metrics: Dict[str, float] = field(default_factory=dict)
    events: List[Tuple[str, str]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "condition": self.condition,
            "raw": self.raw,
            "problem_seconds": self.problem_seconds,
            "seconds_to_alert": self.seconds_to_alert,
            "alert_active": self.alert_active,
            "alert_level": self.alert_level,
            "message": self.message,
            "recovering": self.recovering,
            "recovery_remaining": self.recovery_remaining,
            "status_text": self.status_text,
            "severity": self.severity,
            "metrics": dict(self.metrics),
        }


def compute_audio_metrics(audio: Optional[np.ndarray]) -> Dict[str, float]:
    if audio is None:
        return {"rms": 0.0, "dbfs": -100.0, "peak": 0.0, "clip_ratio": 0.0, "dc_offset": 0.0}
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return {"rms": 0.0, "dbfs": -100.0, "peak": 0.0, "clip_ratio": 0.0, "dc_offset": 0.0}
    rms = float(np.sqrt(np.mean(np.square(arr))))
    peak = float(np.max(np.abs(arr)))
    dbfs = float(20.0 * np.log10(rms + 1e-8))
    clip_ratio = float(np.mean(np.abs(arr) >= 0.98))
    dc_offset = float(np.mean(arr))
    return {
        "rms": round(rms, 6),
        "dbfs": round(dbfs, 2),
        "peak": round(peak, 4),
        "clip_ratio": round(clip_ratio, 4),
        "dc_offset": round(dc_offset, 5),
    }


class AudioHealthMonitor:
    """Stateful debounced microphone health monitor."""

    def __init__(self, cfg: Optional[AudioHealthConfig] = None):
        self.cfg = cfg or AudioHealthConfig.from_config()
        self.reset()

    def reset(self) -> None:
        self.confirmed = NORMAL
        self._cand = NORMAL
        self._cand_n = 0
        self._accum = {s: 0.0 for s in BAD_STATES}
        self._raised = set()
        self._clear_start: Optional[float] = None
        self._last_t: Optional[float] = None
        self._last_bad: Optional[str] = None

    def _classify(self, m: Dict[str, float]) -> str:
        if m["rms"] < self.cfg.dead_rms_threshold:
            return SILENT_OR_DEAD
        if m["clip_ratio"] >= self.cfg.clip_ratio_threshold or m["peak"] >= 0.999:
            return CLIPPING
        if m["rms"] >= self.cfg.high_noise_rms_threshold:
            return HIGH_NOISE_FLOOR
        return NORMAL

    def update(self, audio: Optional[np.ndarray], now: float) -> AudioHealth:
        metrics = compute_audio_metrics(audio)
        raw = self._classify(metrics)
        return self._step(raw, metrics, now)

    def update_disconnected(self, now: float) -> AudioHealth:
        self._cand, self._cand_n = DISCONNECTED, self.cfg.confirm_checks
        return self._step(DISCONNECTED, compute_audio_metrics(None), now)

    def _step(self, raw: str, metrics: Dict[str, float], now: float) -> AudioHealth:
        cfg = self.cfg
        events: List[Tuple[str, str]] = []
        dt = 0.0 if self._last_t is None else min(max(now - self._last_t, 0.0), 5.0)
        self._last_t = now

        if raw == self._cand:
            self._cand_n += 1
        else:
            self._cand, self._cand_n = raw, 1

        if self._cand != self.confirmed and self._cand_n >= cfg.confirm_checks:
            old, self.confirmed = self.confirmed, self._cand
            if self.confirmed in BAD_STATES:
                self._last_bad = self.confirmed
                self._clear_start = None
                if self.confirmed not in self._raised and old == NORMAL:
                    events.append((f"Audio: {LABEL[self.confirmed]} detected", "WARNING"))

        st = self.confirmed
        if st in BAD_STATES:
            self._accum[st] += dt
            self._last_bad = st
            wait = cfg.alert_seconds.get(st, 8.0)
            if st not in self._raised and self._accum[st] >= wait:
                self._raised.add(st)
                lvl = "ERROR" if st in (DISCONNECTED, SILENT_OR_DEAD) else "WARNING"
                events.append((f"AUDIO ALERT: {LABEL[st]}. {ACTION[st]}", lvl))

        recovering, remaining = False, 0
        if st == NORMAL and (self._raised or any(v > 0 for v in self._accum.values())):
            if self._clear_start is None:
                self._clear_start = now
            waited = now - self._clear_start
            if waited >= cfg.recovery_seconds:
                events.append(("AUDIO HEALTH RESTORED - alert cleared", "INFO"))
                self._accum = {s: 0.0 for s in BAD_STATES}
                self._raised.clear()
                self._clear_start = None
                self._last_bad = None
            else:
                recovering = True
                remaining = int(cfg.recovery_seconds - waited + 0.999)
        elif st != NORMAL:
            self._clear_start = None

        alert_state = max(self._raised, key=PRIORITY.get) if self._raised else ""
        focus = st if st in BAD_STATES else self._last_bad
        problem_s = int(self._accum[focus]) if focus else 0
        sec_to_alert = (
            max(0, int(cfg.alert_seconds.get(st, 8.0) - self._accum[st] + 0.999))
            if (st in BAD_STATES and st not in self._raised)
            else 0
        )

        if alert_state:
            alert_level = "CRITICAL" if alert_state == DISCONNECTED else "ADVISORY"
            status_text = f"ALERT: {LABEL[alert_state].upper()}"
            severity = "alert"
            msg = f"{LABEL[alert_state]}. {ACTION[alert_state]}"
        elif st in BAD_STATES:
            alert_level = "NORMAL"
            status_text = f"{LABEL[st].upper()} ({sec_to_alert}s)"
            severity = "warn"
            msg = ""
        elif recovering:
            alert_level = "NORMAL"
            status_text = f"AUDIO RECOVERING ({remaining}s)"
            severity = "warn"
            msg = ""
        else:
            alert_level = "NORMAL"
            status_text = "MICROPHONE HEALTHY"
            severity = "ok"
            msg = ""

        return AudioHealth(
            condition=st,
            raw=raw,
            problem_seconds=problem_s,
            seconds_to_alert=sec_to_alert,
            alert_active=bool(alert_state),
            alert_level=alert_level,
            message=msg,
            recovering=recovering,
            recovery_remaining=remaining,
            status_text=status_text,
            severity=severity,
            metrics=metrics,
            events=events,
        )

