"""
AeroGuard AI - Experimental Sharp-Object Detection Baseline.

Uses YOLO (default: yolo11n.pt) restricted to COCO sharp-object classes
(knife=43, scissors=76) with geometry filtering, CPU throttling, optional
person-ID association, and temporal persistence to reduce single-frame
look-alike false positives (pens, rulers, phones, reflections).

Scope & limitations:
- Experimental visual cue only, not a certified threat/weapon detector.
- Emits cautious advisory events ("POTENTIAL_SHARP_OBJECT") for human review
  and multi-sensor fusion.
"""
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Optional

import cv2
import numpy as np

try:
    import config
except ImportError:
    config = None

EVENT_NONE = "NONE"
EVENT_SHARP_OBJECT = "POTENTIAL_SHARP_OBJECT"

DEFAULT_TARGET_CLASSES = {
    43: "knife",
    76: "scissors",
}


def _cfg(name: str, default: Any) -> Any:
    return getattr(config, name, default) if config is not None else default


@dataclass
class SharpObjectConfig:
    model_path: str = "yolo11n.pt"
    device: str = "cpu"
    imgsz: int = 640                    # 640 keeps small handheld objects detectable
    min_confidence: float = 0.35        # per-box confidence floor
    iou_threshold: float = 0.45
    target_classes: dict = field(default_factory=lambda: dict(DEFAULT_TARGET_CLASSES))

    # --- geometry sanity bounds (suppress tiny specks & huge background mistakes) ---
    min_area_ratio: float = 0.0005      # >= 0.05% of frame area
    max_area_ratio: float = 0.35        # <= 35% of frame area

    # --- CPU throttling ---
    check_interval: float = 0.25        # run inference at most 4 Hz

    # --- temporal persistence & flicker tolerance ---
    window_seconds: float = 2.0         # rolling evaluation window
    confirm_seconds: float = 1.2        # minimum episode span before confirming
    min_confirm_hits: int = 3           # minimum positive checks in window
    min_hit_ratio: float = 0.50         # positive ratio required in window
    max_gap_seconds: float = 1.0        # resets unconfirmed episode if gap exceeds this
    clear_seconds: float = 3.0          # clears confirmed alert after no hits for this long

    # --- person association margin (fraction of person box size) ---
    person_margin_ratio: float = 0.25

    @classmethod
    def from_config(cls) -> "SharpObjectConfig":
        c = cls()
        base_dir = getattr(config, "BASE_DIR", Path(".")) if config is not None else Path(".")
        default_weights = str(Path(base_dir) / "yolo11n.pt")
        c.model_path = str(_cfg("SHARP_OBJECT_MODEL_PATH", default_weights))
        c.device = str(_cfg("SHARP_OBJECT_DEVICE", c.device))
        c.imgsz = int(_cfg("SHARP_OBJECT_IMGSZ", c.imgsz))
        c.min_confidence = float(_cfg("SHARP_OBJECT_CONF", c.min_confidence))
        c.iou_threshold = float(_cfg("SHARP_OBJECT_IOU", c.iou_threshold))
        c.min_area_ratio = float(_cfg("SHARP_OBJECT_MIN_AREA_RATIO", c.min_area_ratio))
        c.max_area_ratio = float(_cfg("SHARP_OBJECT_MAX_AREA_RATIO", c.max_area_ratio))
        c.check_interval = float(_cfg("SHARP_OBJECT_CHECK_INTERVAL", c.check_interval))
        c.window_seconds = float(_cfg("SHARP_OBJECT_WINDOW_SECONDS", c.window_seconds))
        c.confirm_seconds = float(_cfg("SHARP_OBJECT_CONFIRM_SECONDS", c.confirm_seconds))
        c.min_confirm_hits = int(_cfg("SHARP_OBJECT_MIN_HITS", c.min_confirm_hits))
        c.min_hit_ratio = float(_cfg("SHARP_OBJECT_MIN_HIT_RATIO", c.min_hit_ratio))
        c.max_gap_seconds = float(_cfg("SHARP_OBJECT_MAX_GAP_SECONDS", c.max_gap_seconds))
        c.clear_seconds = float(_cfg("SHARP_OBJECT_CLEAR_SECONDS", c.clear_seconds))
        return c


@dataclass
class ObjectDetection:
    class_id: int
    label: str
    confidence: float
    bbox: tuple                         # (x1, y1, x2, y2) ints
    area_ratio: float
    person_id: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": round(float(self.confidence), 3),
            "bbox": list(self.bbox),
            "area_ratio": round(float(self.area_ratio), 5),
            "person_id": self.person_id,
        }


@dataclass
class SharpObjectResult:
    detected: bool = False              # temporally confirmed
    raw_detected: bool = False          # seen on latest inference tick
    event: str = EVENT_NONE
    label: str = ""
    confidence: float = 0.0
    duration_seconds: float = 0.0
    person_id: Optional[str] = None
    detections: list = field(default_factory=list)
    hit_count: int = 0
    hit_ratio: float = 0.0
    sensor_healthy: bool = True
    status_text: str = "NO SHARP OBJECT DETECTED"
    evidence_summary: str = "No persistent sharp-object cue."
    inference_ms: float = 0.0
    skipped: bool = False               # True when throttled (cached result)

    def as_dict(self) -> dict:
        return {
            "detected": self.detected,
            "raw_detected": self.raw_detected,
            "event": self.event,
            "label": self.label,
            "confidence": round(float(self.confidence), 3),
            "duration_seconds": round(float(self.duration_seconds), 2),
            "person_id": self.person_id,
            "detections": [d.as_dict() for d in self.detections],
            "hit_count": self.hit_count,
            "hit_ratio": round(float(self.hit_ratio), 3),
            "sensor_healthy": self.sensor_healthy,
            "status_text": self.status_text,
            "evidence_summary": self.evidence_summary,
            "inference_ms": round(float(self.inference_ms), 1),
        }

    def to_fusion_results(self) -> list:
        """Return FusionEngine-compatible object_results list when confirmed."""
        if not self.detected or not self.label:
            return []
        return [{
            "label": self.label,
            "confidence": round(float(self.confidence), 3),
            "person_id": self.person_id,
            "temporal_confirmation": True,
            "duration_seconds": round(float(self.duration_seconds), 2),
            "event": self.event,
            "evidence_summary": self.evidence_summary,
        }]

    def to_observation(self, iso_timestamp: Optional[str] = None) -> Optional[dict]:
        """Return a standardized FusionEngine observation when confirmed, else None."""
        if not self.detected:
            return None
        ts = iso_timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
        return {
            "timestamp": ts,
            "source": "object_detection",
            "event": self.event,
            "confidence": round(float(self.confidence), 3),
            "person_id": self.person_id,
            "duration_seconds": round(float(self.duration_seconds), 2),
            "sensor_healthy": bool(self.sensor_healthy),
            "evidence_summary": self.evidence_summary,
        }


# ----------------------------------------------------------------------------
# Geometry & person association helpers
# ----------------------------------------------------------------------------

def _extract_person(person: Any) -> tuple:
    """Accept dict or object from PersonTracker; return (person_id_str, (x1, y1, x2, y2))."""
    if isinstance(person, dict):
        pid = person.get("person_id", person.get("track_id", person.get("id")))
        bbox = person.get("bbox", person.get("box", person.get("xyxy")))
    else:
        pid = getattr(person, "person_id", getattr(person, "track_id", getattr(person, "id", None)))
        bbox = getattr(person, "bbox", getattr(person, "box", getattr(person, "xyxy", None)))

    if pid is None or bbox is None or len(bbox) != 4:
        return None, None
    pid_str = f"Person_{pid}" if isinstance(pid, (int, np.integer)) else str(pid)
    return pid_str, tuple(float(v) for v in bbox)


def _match_person(obj_bbox: tuple, people: Optional[Iterable[Any]], margin_ratio: float) -> Optional[str]:
    if not people:
        return None
    ox1, oy1, ox2, oy2 = obj_bbox
    ocx, ocy = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)

    best_pid = None
    best_dist = float("inf")
    for p in people:
        pid, pbox = _extract_person(p)
        if pid is None:
            continue
        px1, py1, px2, py2 = pbox
        pw, ph = max(px2 - px1, 1.0), max(py2 - py1, 1.0)
        mx, my = pw * margin_ratio, ph * margin_ratio
        if (px1 - mx) <= ocx <= (px2 + mx) and (py1 - my) <= ocy <= (py2 + my):
            pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
            dist = ((ocx - pcx) ** 2 + (ocy - pcy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_pid = pid
    return best_pid


# ----------------------------------------------------------------------------
# Main detector with temporal persistence
# ----------------------------------------------------------------------------

class SharpObjectDetector:
    """
    Detect potential sharp objects (knife/scissors) with temporal persistence.

    Parameters
    ----------
    cfg : SharpObjectConfig, optional
    model : ultralytics.YOLO, optional
        Pass an already-loaded yolo11n.pt instance to avoid loading weights twice.
    predict_fn : callable, optional
        Test hook: predict_fn(frame) -> list of (class_id, confidence, (x1, y1, x2, y2)).
    """

    def __init__(
        self,
        cfg: Optional[SharpObjectConfig] = None,
        model: Any = None,
        predict_fn: Optional[Callable[[np.ndarray], list]] = None,
    ):
        self.cfg = cfg or SharpObjectConfig.from_config()
        self._model = model
        self._predict_fn = predict_fn
        self.reset()

    def reset(self) -> None:
        self._history: deque = deque()     # (ts, detected, conf, label, person_id)
        self._confirmed: bool = False
        self._episode_start: Optional[float] = None
        self._last_positive_time: Optional[float] = None
        self._last_infer_time: Optional[float] = None
        self._last_result: SharpObjectResult = SharpObjectResult()

    def _ensure_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            weights = Path(self.cfg.model_path)
            if not weights.exists():
                weights = Path("yolo11n.pt")
            self._model = YOLO(str(weights))
        return self._model

    def _run_raw_inference(self, frame: np.ndarray) -> list:
        if self._predict_fn is not None:
            return list(self._predict_fn(frame))

        model = self._ensure_model()
        results = model.predict(
            source=frame,
            classes=list(self.cfg.target_classes.keys()),
            conf=self.cfg.min_confidence,
            iou=self.cfg.iou_threshold,
            imgsz=self.cfg.imgsz,
            device=self.cfg.device,
            verbose=False,
        )
        raw = []
        if not results:
            return raw
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return raw

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for box, conf, cls_id in zip(xyxy, confs, clss):
            raw.append((int(cls_id), float(conf), tuple(float(v) for v in box)))
        return raw

    def _filter_detections(
        self,
        raw_boxes: list,
        frame_shape: tuple,
        people: Optional[Iterable[Any]] = None,
    ) -> list:
        h, w = frame_shape[:2]
        frame_area = float(max(h * w, 1))
        filtered = []

        for cls_id, conf, box in raw_boxes:
            if cls_id not in self.cfg.target_classes:
                continue
            if conf < self.cfg.min_confidence:
                continue

            x1 = max(0, min(w - 1, int(round(box[0]))))
            y1 = max(0, min(h - 1, int(round(box[1]))))
            x2 = max(0, min(w, int(round(box[2]))))
            y2 = max(0, min(h, int(round(box[3]))))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                continue

            area_ratio = (bw * bh) / frame_area
            if not (self.cfg.min_area_ratio <= area_ratio <= self.cfg.max_area_ratio):
                continue

            pid = _match_person((x1, y1, x2, y2), people, self.cfg.person_margin_ratio)
            filtered.append(
                ObjectDetection(
                    class_id=cls_id,
                    label=self.cfg.target_classes[cls_id],
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    area_ratio=area_ratio,
                    person_id=pid,
                )
            )

        filtered.sort(key=lambda d: d.confidence, reverse=True)
        return filtered

    def update(
        self,
        frame: Optional[np.ndarray],
        now: Optional[float] = None,
        people: Optional[Iterable[Any]] = None,
        sensor_healthy: bool = True,
    ) -> SharpObjectResult:
        now = time.monotonic() if now is None else float(now)

        # Do not emit or hold visual object alerts when camera visibility is lost
        if not sensor_healthy or frame is None or frame.size == 0:
            self.reset()
            res = SharpObjectResult(
                detected=False,
                raw_detected=False,
                event=EVENT_NONE,
                sensor_healthy=False,
                status_text="SHARP-OBJECT CHECK PAUSED (CAMERA UNHEALTHY)",
                evidence_summary="Camera feed unavailable or obstructed; sharp-object cue suppressed.",
            )
            self._last_result = res
            return res

        # CPU throttle: return cached result between inference ticks
        if (
            self._last_infer_time is not None
            and (now - self._last_infer_time) < self.cfg.check_interval
        ):
            cached = SharpObjectResult(**{
                k: getattr(self._last_result, k)
                for k in self._last_result.__dataclass_fields__
            })
            cached.inference_ms = 0.0
            cached.skipped = True
            return cached

        t0 = time.perf_counter()
        raw_boxes = self._run_raw_inference(frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        self._last_infer_time = now

        detections = self._filter_detections(raw_boxes, frame.shape, people)
        has_hit = len(detections) > 0
        top = detections[0] if has_hit else None

        # Prune stale history outside rolling window
        cutoff = now - self.cfg.window_seconds
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

        # Manage episode gap & clear timers
        if self._last_positive_time is not None:
            gap = now - self._last_positive_time
            if not self._confirmed and gap > self.cfg.max_gap_seconds:
                self._episode_start = None
            elif self._confirmed and gap >= self.cfg.clear_seconds:
                self._confirmed = False
                self._episode_start = None
                self._last_positive_time = None
                self._history.clear()

        if has_hit:
            if self._episode_start is None:
                self._episode_start = now
            self._last_positive_time = now
            self._history.append((now, True, top.confidence, top.label, top.person_id))
        else:
            self._history.append((now, False, 0.0, "", None))

        total_checks = len(self._history)
        pos_entries = [h for h in self._history if h[1]]
        hit_count = len(pos_entries)
        hit_ratio = (hit_count / total_checks) if total_checks > 0 else 0.0
        duration = (
            max(0.0, now - self._episode_start)
            if self._episode_start is not None
            else 0.0
        )

        # Confirm only when persistent across checks and time
        if (
            not self._confirmed
            and has_hit
            and hit_count >= self.cfg.min_confirm_hits
            and hit_ratio >= self.cfg.min_hit_ratio
            and duration >= self.cfg.confirm_seconds
        ):
            self._confirmed = True

        # Aggregate active label / confidence / person_id from recent positive hits
        if pos_entries:
            active_conf = float(np.mean([p[2] for p in pos_entries]))
            active_label = top.label if top is not None else pos_entries[-1][3]
            active_pid = (
                top.person_id
                if (top is not None and top.person_id is not None)
                else next((p[4] for p in reversed(pos_entries) if p[4] is not None), None)
            )
        else:
            active_conf, active_label, active_pid = 0.0, "", None

        if self._confirmed:
            who = f" near {active_pid}" if active_pid else ""
            lbl = active_label or "sharp object"
            status_text = f"POTENTIAL SHARP OBJECT ({lbl.upper()}){who.upper()} - REVIEW ADVISED"
            summary = (
                f"Potential sharp object ({lbl}) persisted for {duration:.1f}s "
                f"({hit_count}/{total_checks} checks, avg conf {active_conf:.2f}){who}. "
                "Advisory only; verify visually."
            )
            event = EVENT_SHARP_OBJECT
        elif has_hit:
            status_text = (
                f"OBSERVING POTENTIAL {top.label.upper()} "
                f"({duration:.1f}s / {self.cfg.confirm_seconds:.1f}s)"
            )
            summary = (
                f"Unconfirmed {top.label} cue (conf {top.confidence:.2f}); "
                "awaiting temporal persistence."
            )
            event = EVENT_NONE
        else:
            status_text = "NO SHARP OBJECT DETECTED"
            summary = "No persistent sharp-object cue."
            event = EVENT_NONE

        result = SharpObjectResult(
            detected=self._confirmed,
            raw_detected=has_hit,
            event=event,
            label=active_label,
            confidence=active_conf,
            duration_seconds=duration if (self._confirmed or has_hit) else 0.0,
            person_id=active_pid,
            detections=detections,
            hit_count=hit_count,
            hit_ratio=hit_ratio,
            sensor_healthy=True,
            status_text=status_text,
            evidence_summary=summary,
            inference_ms=infer_ms,
            skipped=False,
        )
        self._last_result = result
        return result


def draw_sharp_object_overlay(frame: np.ndarray, result: SharpObjectResult, show_banner: bool = True) -> np.ndarray:
    """Draw bounding boxes and cautious advisory status banner on a frame copy."""
    out = frame.copy()
    for det in result.detections:
        x1, y1, x2, y2 = det.bbox
        color = (0, 0, 255) if result.detected else (0, 180, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        tag = f"potential {det.label} {det.confidence:.2f}"
        if det.person_id:
            tag += f" ({det.person_id})"
        cv2.putText(
            out,
            tag,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if show_banner and result.detected:
        cv2.rectangle(out, (0, 0), (out.shape[1], 36), (0, 0, 180), -1)
        cv2.putText(
            out,
            result.status_text,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out
