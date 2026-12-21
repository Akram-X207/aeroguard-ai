"""
AeroGuard AI - Persistent Incident Recorder ("Mini Black Box").

Stores structured incident events, fusion alerts, acknowledgements, and
optional JPEG snapshots / short rolling-buffer frames to SQLite (`logs/incidents.db`)
and exports JSON/CSV reports.
"""
from __future__ import annotations

from collections import deque
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import config
except ImportError:
    config = None


def _default_db_path() -> Path:
    if config is not None and hasattr(config, "LOGS_DIR"):
        return Path(config.LOGS_DIR) / "incidents.db"
    return Path("logs") / "incidents.db"


def _default_recordings_dir() -> Path:
    if config is not None and hasattr(config, "RECORDINGS_DIR"):
        return Path(config.RECORDINGS_DIR)
    return Path("recordings")


class IncidentRecorder:
    """Thread-safe SQLite incident log + rolling snapshot buffer."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        recordings_dir: Optional[Path] = None,
        ring_buffer_frames: int = 30,
    ):
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        self.recordings_dir = (
            Path(recordings_dir) if recordings_dir is not None else _default_recordings_dir()
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._frame_ring: Deque[Tuple[str, bytes]] = deque(maxlen=max(1, int(ring_buffer_frames)))
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    level TEXT NOT NULL,
                    source TEXT NOT NULL,
                    person_id TEXT,
                    risk_score REAL,
                    signals_json TEXT,
                    message TEXT NOT NULL,
                    snapshot_path TEXT,
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    ack_note TEXT,
                    ack_time_utc TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_ts ON incidents (timestamp_utc DESC)"
            )
            conn.commit()

    def push_frame(self, frame_or_jpeg: Any, timestamp_utc: Optional[str] = None) -> None:
        """Keep a small rolling ring buffer of recent JPEG frames for incident snapshots."""
        if frame_or_jpeg is None:
            return
        if isinstance(frame_or_jpeg, (bytes, bytearray)):
            jpeg = bytes(frame_or_jpeg)
        elif isinstance(frame_or_jpeg, np.ndarray) and frame_or_jpeg.size > 0:
            ok, buf = cv2.imencode(".jpg", frame_or_jpeg, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ok:
                return
            jpeg = buf.tobytes()
        else:
            return
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self._frame_ring.append((ts, jpeg))

    def _save_snapshot(self, incident_tag: str, level: str) -> Optional[str]:
        with self._lock:
            if not self._frame_ring:
                return None
            _, latest_jpeg = self._frame_ring[-1]
        safe_ts = incident_tag.replace(":", "").replace("-", "").replace("+", "_")
        filename = f"incident_{safe_ts}_{level.lower()}.jpg"
        out_path = self.recordings_dir / filename
        try:
            out_path.write_bytes(latest_jpeg)
            return str(out_path)
        except OSError:
            return None

    def record_event(
        self,
        level: str,
        message: str,
        source: str = "system",
        person_id: Optional[Any] = None,
        risk_score: Optional[float] = None,
        signals: Optional[List[str]] = None,
        save_snapshot: bool = False,
        timestamp_utc: Optional[str] = None,
    ) -> int:
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat(timespec="seconds")
        norm_level = str(level or "INFO").upper()
        snapshot_path = (
            self._save_snapshot(ts, norm_level)
            if save_snapshot and norm_level in ("ADVISORY", "CRITICAL", "ERROR")
            else None
        )
        signals_json = json.dumps(list(signals) if signals else [])
        pid_str = None if person_id is None else str(person_id)

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO incidents
                (timestamp_utc, level, source, person_id, risk_score, signals_json, message, snapshot_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, norm_level, str(source), pid_str, risk_score, signals_json, str(message), snapshot_path),
            )
            conn.commit()
            return int(cur.lastrowid)

    def acknowledge(self, incident_id: int, note: str = "Acknowledged by operator") -> bool:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE incidents
                SET acknowledged = 1, ack_note = ?, ack_time_utc = ?
                WHERE id = ?
                """,
                (str(note), ts, int(incident_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def list_incidents(
        self,
        limit: int = 200,
        levels: Optional[List[str]] = None,
        unacknowledged_only: bool = False,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM incidents"
        clauses = []
        params: List[Any] = []
        if levels:
            placeholders = ",".join("?" for _ in levels)
            clauses.append(f"level IN ({placeholders})")
            params.extend([str(l).upper() for l in levels])
        if unacknowledged_only:
            clauses.append("acknowledged = 0")
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        results = []
        for row in rows:
            item = dict(row)
            try:
                item["signals"] = json.loads(item.get("signals_json") or "[]")
            except json.JSONDecodeError:
                item["signals"] = []
            item["acknowledged"] = bool(item.get("acknowledged", 0))
            results.append(item)
        return results

    def summary_counts(self) -> Dict[str, int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT level, COUNT(*) AS cnt FROM incidents GROUP BY level"
            ).fetchall()
            unack = conn.execute(
                "SELECT COUNT(*) FROM incidents WHERE acknowledged = 0 AND level IN ('CONFIRM','ADVISORY','CRITICAL','ERROR','WARNING')"
            ).fetchone()[0]
        counts = {row["level"]: int(row["cnt"]) for row in rows}
        counts["UNACKNOWLEDGED"] = int(unack)
        counts["TOTAL"] = sum(int(row["cnt"]) for row in rows)
        return counts

    def export_csv(self, limit: int = 1000) -> str:
        items = self.list_incidents(limit=limit)
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=[
                "id", "timestamp_utc", "level", "source", "person_id",
                "risk_score", "signals", "message", "snapshot_path",
                "acknowledged", "ack_note", "ack_time_utc",
            ],
        )
        writer.writeheader()
        for item in items:
            row = {k: item.get(k, "") for k in writer.fieldnames}
            row["signals"] = "; ".join(item.get("signals", []))
            writer.writerow(row)
        return buf.getvalue()

    def export_json(self, limit: int = 1000) -> str:
        return json.dumps(self.list_incidents(limit=limit), indent=2)

    def clear_all(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM incidents")
            conn.commit()

