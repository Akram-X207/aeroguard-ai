"""
AeroGuard AI - camera health.

Turns raw camera frames into one of six conditions and into recipient-specific
dashboard alerts:

    NORMAL        no warning
    BLURRED       alert for the PILOT          ("check camera focus and visibility")
    OBSTRUCTED    alert for PILOT + CO-PILOT   ("remove lens obstruction")
    BLACK         alert for PILOT + CO-PILOT   ("restore the camera feed")
    FROZEN        alert for PILOT + CO-PILOT   ("restart or check camera feed")
    DISCONNECTED  alert for PILOT + CO-PILOT   ("reconnect the camera")

Rules
- A condition must be seen in several checks in a row before it is believed
  (so one glitch frame never flips the state). Flickering across multiple bad
  states still confirms the highest-priority bad state rather than stalling.
- Each condition has its own timer. Critical visibility loss (OBSTRUCTED,
  BLACK, FROZEN, DISCONNECTED) alerts faster than BLURRED.
- When the camera is normal again, the alert stays on screen until the camera
  has been normal for the whole recovery period. A problem that comes back
  during recovery continues the same episode.

This file has no Streamlit code, so it can be tested without a camera
(see test_camera_health.py). "Recipients" are labels shown on the dashboard only;
real notifications need a separate, authorised communication channel.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

try:
    import config
except ImportError:          # lets the module be used on its own
    config = None

NORMAL = "NORMAL"
BLURRED = "BLURRED"
FROZEN = "FROZEN"
OBSTRUCTED = "OBSTRUCTED"
BLACK = "BLACK"
DISCONNECTED = "DISCONNECTED"

BAD_STATES = (BLURRED, FROZEN, OBSTRUCTED, BLACK, DISCONNECTED)
PRIORITY = {
    NORMAL: 0,
    BLURRED: 1,
    FROZEN: 2,
    OBSTRUCTED: 3,
    BLACK: 4,
    DISCONNECTED: 5,
}

LABEL = {
    BLURRED: "Camera image is BLURRED",
    FROZEN: "Camera feed is FROZEN",
    OBSTRUCTED: "Camera lens is OBSTRUCTED",
    BLACK: "Camera feed is BLACK",
    DISCONNECTED: "Camera is DISCONNECTED",
}
ACTION = {
    BLURRED: "Please check camera focus and visibility.",
    FROZEN: "Camera image is static. Restart or inspect the camera feed.",
    OBSTRUCTED: "Lens appears covered or blocked. Restore visibility immediately.",
    BLACK: "Restore the camera feed immediately.",
    DISCONNECTED: "Reconnect the camera.",
}


def _cfg(name, default):
    return getattr(config, name, default) if config is not None else default


@dataclass
class HealthConfig:
    # --- image thresholds ---
    black_p99: float = 40.0           # 99% of pixels darker than this -> BLACK
    black_mean: float = 8.0           # or whole image this dark -> BLACK
    obstructed_std: float = 14.0      # flat/uniform frame (hand/paper/tape over lens)
    obstructed_edge: float = 0.015    #   with near-zero edges
    obstructed_d_sharp: float = 5.0   #   and low denoised sharpness -> OBSTRUCTED
    blur_d_sharp: float = 5.0         # denoised Laplacian variance below this -> BLURRED
    blur_sharpness: float = 40.0      # retained for backward compatibility/reporting
    frozen_diff: float = 0.15         # mean pixel diff below this -> FROZEN (<=0 disables)
    # --- timing ---
    confirm_checks: int = 3           # checks in a row before confirming state
    recovery_seconds: float = 15.0
    alert_seconds: dict = field(default_factory=lambda: {
        BLURRED: 30.0,
        FROZEN: 10.0,
        OBSTRUCTED: 10.0,
        BLACK: 10.0,
        DISCONNECTED: 5.0,
    })
    # --- who is told, and how urgent ---
    recipients: dict = field(default_factory=lambda: {
        BLURRED: ["Pilot"],
        FROZEN: ["Pilot", "Co-Pilot"],
        OBSTRUCTED: ["Pilot", "Co-Pilot"],
        BLACK: ["Pilot", "Co-Pilot"],
        DISCONNECTED: ["Pilot", "Co-Pilot"],
    })
    levels: dict = field(default_factory=lambda: {
        BLURRED: "ADVISORY",
        FROZEN: "CRITICAL",
        OBSTRUCTED: "CRITICAL",
        BLACK: "CRITICAL",
        DISCONNECTED: "CRITICAL",
    })

    @classmethod
    def from_config(cls):
        c = cls()
        c.black_p99 = _cfg("BLACK_P99", c.black_p99)
        c.black_mean = _cfg("BLACK_MEAN", c.black_mean)
        c.obstructed_std = _cfg("OBSTRUCTED_STD", _cfg("UNIFORM_STD", c.obstructed_std))
        c.obstructed_edge = _cfg("OBSTRUCTED_EDGE", _cfg("UNIFORM_EDGE", c.obstructed_edge))
        c.obstructed_d_sharp = _cfg("OBSTRUCTED_D_SHARP", c.obstructed_d_sharp)
        c.blur_d_sharp = _cfg("BLUR_D_SHARP", c.blur_d_sharp)
        c.blur_sharpness = _cfg("BLUR_SHARPNESS", c.blur_sharpness)
        c.frozen_diff = _cfg("FROZEN_FRAME_DIFF", c.frozen_diff)
        c.confirm_checks = _cfg("CAMERA_CONFIRM_CHECKS", c.confirm_checks)
        c.recovery_seconds = _cfg("CAMERA_RECOVERY_TIME", c.recovery_seconds)
        c.alert_seconds = {
            BLURRED: _cfg("BLUR_ALERT_SECONDS", _cfg("OBSTRUCTION_TIME", 30.0)),
            FROZEN: _cfg("FROZEN_ALERT_SECONDS", 10.0),
            OBSTRUCTED: _cfg("OBSTRUCTED_ALERT_SECONDS", 10.0),
            BLACK: _cfg("BLACK_ALERT_SECONDS", 10.0),
            DISCONNECTED: _cfg("DISCONNECT_ALERT_SECONDS", 5.0),
        }
        c.recipients = {**c.recipients, **_cfg("CAMERA_ALERT_RECIPIENTS", {})}
        c.levels = {**c.levels, **_cfg("CAMERA_ALERT_LEVELS", {})}
        return c


# ----------------------------------------------------------------------------
# Single-frame analysis
# ----------------------------------------------------------------------------

def _prepare_gray(frame):
    small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small


def _metrics_from_gray(gray):
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    return {
        "mean": float(gray.mean()),                         # overall brightness
        "p99": float(np.percentile(gray, 99)),              # brightest 1% of pixels
        "std": float(gray.std()),                           # global contrast
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "d_sharp": float(cv2.Laplacian(denoised, cv2.CV_64F).var()),
        "edge": float(np.mean(cv2.Canny(gray, 50, 150) > 0)),
    }


def frame_metrics(frame):
    """Numbers that describe one frame (computed on a 320x240 copy: fast, less noise)."""
    return _metrics_from_gray(_prepare_gray(frame))


def classify_metrics(m, cfg):
    """Order: BLACK -> OBSTRUCTED -> BLURRED -> NORMAL."""
    if m["p99"] < cfg.black_p99 or m["mean"] < cfg.black_mean:
        return BLACK
    if (
        m["std"] < cfg.obstructed_std
        and m["edge"] < cfg.obstructed_edge
        and m["d_sharp"] < cfg.obstructed_d_sharp
    ):
        return OBSTRUCTED
    if m["d_sharp"] < cfg.blur_d_sharp:
        return BLURRED
    return NORMAL


def classify_frame(frame, cfg=None):
    cfg = cfg or HealthConfig.from_config()
    m = frame_metrics(frame)
    return classify_metrics(m, cfg), m


# ----------------------------------------------------------------------------
# Result object
# ----------------------------------------------------------------------------

@dataclass
class CameraHealth:
    condition: str = "NOT CHECKED"     # confirmed: NORMAL / BLURRED / FROZEN / OBSTRUCTED / BLACK / DISCONNECTED
    raw: str = "NOT CHECKED"           # result of the latest single check
    problem_seconds: int = 0
    seconds_to_alert: int = 0
    alert_active: bool = False
    alert_state: str = ""
    alert_level: str = "NORMAL"
    recipients: list = field(default_factory=list)
    message: str = ""
    recovering: bool = False
    recovery_remaining: int = 0
    status_text: str = "CAMERA NOT CHECKED"
    severity: str = "ok"               # ok / warn / alert  (for colours)
    metrics: dict = field(default_factory=dict)
    events: list = field(default_factory=list)       # [(message, level)] new this update
    raised_now: list = field(default_factory=list)   # conditions whose alert just started

    def as_dict(self):
        return {k: getattr(self, k) for k in (
            "condition", "raw", "problem_seconds", "seconds_to_alert", "alert_active",
            "alert_state", "alert_level", "recipients", "message", "recovering",
            "recovery_remaining", "status_text", "severity", "metrics")}


# ----------------------------------------------------------------------------
# Timers, alerts and recovery
# ----------------------------------------------------------------------------

class CameraHealthMonitor:
    def __init__(self, cfg=None):
        self.cfg = cfg or HealthConfig.from_config()
        self.reset()

    def reset(self):
        self.confirmed = NORMAL
        self._cand, self._cand_n = NORMAL, 0
        self._bad_streak = 0
        self._bad_recent = []
        self._accum = {s: 0.0 for s in BAD_STATES}   # seconds spent in each bad state
        self._raised = set()                         # conditions whose alert is on
        self._clear_start = None
        self._last_t = None
        self._last_bad = None
        self._prev_gray = None

    # -- inputs ---------------------------------------------------------------
    def update(self, frame, now):
        gray = _prepare_gray(frame)
        metrics = _metrics_from_gray(gray)
        raw = classify_metrics(metrics, self.cfg)

        if self._prev_gray is not None:
            diff = float(np.mean(np.abs(
                gray.astype(np.float32) - self._prev_gray.astype(np.float32)
            )))
        else:
            diff = -1.0
        self._prev_gray = gray
        metrics["frame_diff"] = diff

        if (
            self.cfg.frozen_diff > 0
            and diff >= 0.0
            and diff < self.cfg.frozen_diff
            and raw not in (BLACK, OBSTRUCTED)
        ):
            raw = FROZEN

        return self._step(raw, metrics, now)

    def update_disconnected(self, now):
        """The camera stopped delivering frames: no debouncing, act immediately."""
        self._prev_gray = None
        self._cand, self._cand_n = DISCONNECTED, self.cfg.confirm_checks
        self._bad_streak = self.cfg.confirm_checks
        self._bad_recent = [DISCONNECTED] * self.cfg.confirm_checks
        return self._step(DISCONNECTED, {}, now)

    # -- core -----------------------------------------------------------------
    def _step(self, raw, metrics, now):
        cfg, events, raised_now = self.cfg, [], []
        dt = 0.0 if self._last_t is None else min(max(now - self._last_t, 0.0), 2.0)
        self._last_t = now

        # 1) believe a new condition only after it repeats (debounce)
        if raw == self._cand:
            self._cand_n += 1
        else:
            self._cand, self._cand_n = raw, 1

        if raw in BAD_STATES:
            self._bad_streak += 1
            self._bad_recent.append(raw)
            if len(self._bad_recent) > cfg.confirm_checks:
                self._bad_recent.pop(0)
        else:
            self._bad_streak = 0
            self._bad_recent.clear()

        target = None
        if self._cand != self.confirmed and self._cand_n >= cfg.confirm_checks:
            target = self._cand
        elif (
            raw in BAD_STATES
            and self._bad_streak >= cfg.confirm_checks
            and (
                self.confirmed == NORMAL
                or all(PRIORITY[s] > PRIORITY[self.confirmed] for s in self._bad_recent)
            )
        ):
            target = max(self._bad_recent, key=PRIORITY.get)

        if target is not None and target != self.confirmed:
            old, self.confirmed = self.confirmed, target
            if self.confirmed in BAD_STATES:
                self._last_bad = self.confirmed
                wait = cfg.alert_seconds[self.confirmed]
                if self.confirmed in self._raised:
                    pass
                elif old == NORMAL and self._episode_idle():
                    events.append((f"{LABEL[self.confirmed]} - alert to "
                                   f"{self._who(self.confirmed)} if it lasts {wait:.0f} s",
                                   "WARNING"))
                else:
                    events.append((f"{LABEL[self.confirmed]} (problem continues)", "WARNING"))
                self._clear_start = None

        # 2) time spent in the confirmed bad state
        if self.confirmed in BAD_STATES:
            self._accum[self.confirmed] += dt
            # OBSTRUCTED and BLACK are both complete lens-visibility loss; share elapsed time
            if self.confirmed == OBSTRUCTED:
                self._accum[BLACK] += dt
            elif self.confirmed == BLACK:
                self._accum[OBSTRUCTED] += dt
            self._last_bad = self.confirmed

        # 3) raise the alert once the condition has lasted long enough
        st = self.confirmed
        if (st in BAD_STATES and st not in self._raised
                and self._accum[st] >= cfg.alert_seconds[st]):
            self._raised.add(st)
            raised_now.append(st)
            level = "ERROR" if cfg.levels[st] == "CRITICAL" else "WARNING"
            events.append((f"CAMERA ALERT -> {self._who(st)}: {LABEL[st]} for "
                           f"{self._accum[st]:.0f} s. {ACTION[st]}", level))

        # 4) recovery: the alert clears only after a full period of NORMAL
        recovering, remaining = False, 0
        if st == NORMAL and not self._episode_idle():
            if self._clear_start is None:
                self._clear_start = now
                events.append((f"Camera looks normal again - alert clears after "
                               f"{cfg.recovery_seconds:.0f} s of stable video", "INFO"))
            waited = now - self._clear_start
            if waited >= cfg.recovery_seconds:
                events.append(("CAMERA VISIBILITY RESTORED - alert cleared", "INFO"))
                self._accum = {s: 0.0 for s in BAD_STATES}
                self._raised.clear()
                self._clear_start = None
                self._last_bad = None
            else:
                recovering, remaining = True, int(cfg.recovery_seconds - waited + 0.999)
        elif st != NORMAL:
            self._clear_start = None

        return self._result(raw, metrics, recovering, remaining, events, raised_now)

    # -- helpers --------------------------------------------------------------
    def _episode_idle(self):
        return not self._raised and not any(v > 0 for v in self._accum.values())

    def _who(self, state):
        return " + ".join(self.cfg.recipients[state])

    def _result(self, raw, metrics, recovering, remaining, events, raised_now):
        cfg, st = self.cfg, self.confirmed
        focus = st if st in BAD_STATES else self._last_bad
        alert_state = max(self._raised, key=PRIORITY.get) if self._raised else ""
        r = CameraHealth(condition=st, raw=raw, metrics=metrics, events=events,
                         raised_now=raised_now, recovering=recovering,
                         recovery_remaining=remaining)
        if focus:
            r.problem_seconds = int(self._accum[focus])
        if st in BAD_STATES and st not in self._raised:
            r.seconds_to_alert = max(0, int(cfg.alert_seconds[st] - self._accum[st] + 0.999))
        if alert_state:
            r.alert_active, r.alert_state = True, alert_state
            r.alert_level = cfg.levels[alert_state]
            r.recipients = list(cfg.recipients[alert_state])
            r.message = f"{LABEL[alert_state]}. {ACTION[alert_state]}"

        if r.alert_active and recovering:
            r.status_text = f"ALERT CLEARING IN {remaining}s (camera normal)"
            r.severity = "warn"
        elif r.alert_active:
            r.status_text = f"ALERT: {LABEL[alert_state].upper()} - {' + '.join(r.recipients).upper()}"
            r.severity = "alert"
        elif st in BAD_STATES:
            r.status_text = f"{LABEL[st].upper()} - ALERT IN {r.seconds_to_alert}s"
            r.severity = "warn"
        elif recovering:
            r.status_text = f"CAMERA RECOVERING ({remaining}s)"
            r.severity = "warn"
        else:
            r.status_text = "CAMERA MONITORING ACTIVE"
            r.severity = "ok"
        return r
