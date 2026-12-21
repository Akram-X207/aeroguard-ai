"""Thread-safe shared monitor state for AeroGuard AI."""
from __future__ import annotations

from datetime import datetime
import queue
import threading
from typing import Any, Dict, List, Optional

import config
from modules.alarm import CockpitAlarm
from modules.audio_health import AudioHealth
from modules.camera_health import CameraHealth
from modules.incident_recorder import IncidentRecorder


MAX_EVENT_HISTORY = getattr(config, "MAX_EVENT_HISTORY", 100)
AUDIO_QUEUE_SIZE = getattr(config, "AUDIO_QUEUE_SIZE", 20)


class MonitorState:
    """Central thread-safe state shared by workers and the Streamlit UI."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.audio_queue: queue.Queue = queue.Queue(maxsize=AUDIO_QUEUE_SIZE)
        # Dedicated lossless queue for Vosk speech keywords so CPU spikes don't cut words.
        self.speech_queue: queue.Queue = queue.Queue(maxsize=120)

        self.stop_event = threading.Event()
        self.worker: Optional[threading.Thread] = None

        self.running = False
        self.camera_status = "NOT STARTED"
        self.audio_status = "NOT STARTED"
        self.ai_status = "NOT STARTED"
        self.alert_level = "NORMAL"

        self.latest_frame: Optional[bytes] = None
        self.frames_published = 0
        self.video_fps = 0.0
        self.capture_fps = 0.0
        self.ai_ms = 0
        self.audio_level = -100.0
        self.audio_level_history: List[float] = []
        self.risk_history: List[Dict[str, Any]] = []

        self.detected_people_count = 0
        self.detected_people: List[dict] = []
        self.sharp_object_status = "NO SHARP OBJECT DETECTED"
        self.sharp_object_detected = False

        self.audio_result: Optional[dict] = None
        self.fusion_result: Dict[str, Any] = {
            "system_level": "NORMAL",
            "assessments": [],
            "alerts": [],
        }
        self.fusion_engine = None  # attached by worker for operator acknowledgement

        self.camera_condition = "NOT CHECKED"
        self.obstruction_seconds = 0
        self.camera_health = CameraHealth().as_dict()
        self.audio_health = AudioHealth().as_dict()

        self.events: List[dict] = []

        # Cached heavy models reused across Stop -> Start cycles
        self.cached_tracker = None
        self.cached_face_recognizer = None
        self.cached_audio_detector = None

        self.alarm = CockpitAlarm(
            enabled=getattr(config, "ALARM_SOUND_ENABLED", True),
            min_level=getattr(config, "ALARM_MIN_LEVEL", "CONFIRM"),
            cooldowns=getattr(config, "ALARM_COOLDOWNS", None),
            feedback_guard_seconds=getattr(config, "ALARM_FEEDBACK_GUARD_SECONDS", 0.45),
        )
        self.recorder = IncidentRecorder()

    def add_event(
        self,
        message: str,
        level: str = "INFO",
        source: str = "system",
        person_id: Any = None,
        risk_score: Optional[float] = None,
        signals: Optional[List[str]] = None,
        persist: bool = True,
        save_snapshot: bool = False,
    ) -> None:
        norm_level = str(level or "INFO").upper()
        event = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "level": norm_level,
            "source": source,
            "message": message,
        }
        with self.lock:
            self.events.insert(0, event)
            self.events = self.events[:MAX_EVENT_HISTORY]

        if persist and norm_level in ("CONFIRM", "ADVISORY", "CRITICAL", "WARNING", "ERROR"):
            try:
                self.recorder.record_event(
                    level=norm_level,
                    message=message,
                    source=source,
                    person_id=person_id,
                    risk_score=risk_score,
                    signals=signals,
                    save_snapshot=save_snapshot,
                )
            except Exception:
                pass

    def push_audio_level(self, dbfs: float, max_points: int = 80) -> None:
        with self.lock:
            self.audio_level = dbfs
            self.audio_level_history.append(round(float(dbfs), 1))
            if len(self.audio_level_history) > max_points:
                self.audio_level_history = self.audio_level_history[-max_points:]

    def push_risk_sample(self, score: float, level: str, max_points: int = 80) -> None:
        with self.lock:
            self.risk_history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "score": round(float(score), 2),
                "level": str(level),
            })
            if len(self.risk_history) > max_points:
                self.risk_history = self.risk_history[-max_points:]

    def acknowledge_active(self, person_id: str = "SYSTEM", level: str = "CRITICAL") -> None:
        with self.lock:
            fe = self.fusion_engine
        if fe is not None and hasattr(fe, "acknowledge_alert"):
            fe.acknowledge_alert(person_id=person_id, level=level, duration_seconds=20.0)
        self.add_event(
            f"Operator acknowledged {level} alert ({person_id})",
            level="INFO",
            source="operator",
            persist=False,
        )

    def set_values(self, **kwargs: Any) -> None:
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def get_camera_condition(self) -> str:
        with self.lock:
            return self.camera_condition

    def get_audio_result(self) -> Optional[dict]:
        with self.lock:
            return dict(self.audio_result) if self.audio_result is not None else None

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "running": self.running,
                "camera_status": self.camera_status,
                "audio_status": self.audio_status,
                "ai_status": self.ai_status,
                "alert_level": self.alert_level,
                "latest_frame": self.latest_frame,
                "frames_published": self.frames_published,
                "video_fps": self.video_fps,
                "capture_fps": self.capture_fps,
                "ai_ms": self.ai_ms,
                "audio_level": self.audio_level,
                "audio_level_history": list(self.audio_level_history),
                "risk_history": list(self.risk_history),
                "detected_people_count": self.detected_people_count,
                "detected_people": list(self.detected_people),
                "sharp_object_status": self.sharp_object_status,
                "sharp_object_detected": self.sharp_object_detected,
                "audio_result": dict(self.audio_result) if self.audio_result is not None else None,
                "fusion_result": {
                    "system_level": self.fusion_result.get("system_level", "NORMAL"),
                    "assessments": list(self.fusion_result.get("assessments", [])),
                    "alerts": list(self.fusion_result.get("alerts", [])),
                },
                "camera_condition": self.camera_condition,
                "obstruction_seconds": self.obstruction_seconds,
                "camera_health": dict(self.camera_health),
                "audio_health": dict(self.audio_health),
                "alarm_status": self.alarm.status_snapshot(),
                "events": list(self.events),
            }

