"""
AeroGuard AI - Crew & Authorized Personnel Face Recognition (YuNet + SFace).

Uses OpenCV FaceDetectorYN (YuNet) + FaceRecognizerSF (SFace) to verify
enrolled flight/cabin crew against dataset/<role>/<person_name>/ images
and emit FusionEngine-compatible identity observations.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import config
except ImportError:
    config = None

STATUS_KNOWN = "known"
STATUS_UNKNOWN = "unknown"
STATUS_PENDING_UNKNOWN = "verifying"
STATUS_NO_FACE = "no_face"
STATUS_UNCONFIGURED = "unconfigured"
STATUS_UNAVAILABLE = "unavailable"

EVENT_NONE = "NONE"
EVENT_UNKNOWN_PERSON = "UNKNOWN_PERSON_DETECTED"
EVENT_CREW_VERIFIED = "AUTHORIZED_CREW_VERIFIED"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _cfg(name: str, default: Any) -> Any:
    return getattr(config, name, default) if config is not None else default


@dataclass
class FaceRecognitionConfig:
    detector_model_path: str = "models/face_detection_yunet_2023mar.onnx"
    recognizer_model_path: str = "models/face_recognition_sface_2021dec.onnx"
    dataset_dir: str = "dataset"
    cache_path: str = "models/face_gallery_cache.npz"

    det_score_threshold: float = 0.70
    nms_threshold: float = 0.30
    top_k: int = 5000
    cosine_threshold: float = 0.42

    check_interval: float = 0.40
    unknown_confirm_hits: int = 2
    unknown_confirm_seconds: float = 0.60
    identity_hold_seconds: float = 3.0

    @classmethod
    def from_config(cls) -> "FaceRecognitionConfig":
        c = cls()
        base_dir = Path(getattr(config, "BASE_DIR", ".")) if config is not None else Path(".")
        models_dir = Path(getattr(config, "MODELS_DIR", base_dir / "models")) if config is not None else Path("models")
        c.detector_model_path = str(_cfg("FACE_DETECTOR_MODEL_PATH", models_dir / "face_detection_yunet_2023mar.onnx"))
        c.recognizer_model_path = str(_cfg("FACE_RECOGNIZER_MODEL_PATH", models_dir / "face_recognition_sface_2021dec.onnx"))
        c.dataset_dir = str(_cfg("FACE_DATASET_DIR", base_dir / "dataset"))
        c.cache_path = str(_cfg("FACE_GALLERY_CACHE_PATH", models_dir / "face_gallery_cache.npz"))
        c.det_score_threshold = float(_cfg("FACE_DET_SCORE_THRESHOLD", c.det_score_threshold))
        c.nms_threshold = float(_cfg("FACE_NMS_THRESHOLD", c.nms_threshold))
        c.cosine_threshold = float(_cfg("FACE_COSINE_THRESHOLD", c.cosine_threshold))
        c.check_interval = float(_cfg("FACE_CHECK_INTERVAL", c.check_interval))
        c.unknown_confirm_hits = int(_cfg("FACE_UNKNOWN_CONFIRM_HITS", c.unknown_confirm_hits))
        c.unknown_confirm_seconds = float(_cfg("FACE_UNKNOWN_CONFIRM_SECONDS", c.unknown_confirm_seconds))
        c.identity_hold_seconds = float(_cfg("FACE_IDENTITY_HOLD_SECONDS", c.identity_hold_seconds))
        return c


@dataclass
class FaceMatch:
    person_id: Optional[Any] = None
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    det_score: float = 0.0
    is_known: Optional[bool] = None
    status: str = STATUS_NO_FACE
    identity: str = "UNVERIFIED"
    role: str = "unverified"
    similarity: float = 0.0
    confidence: float = 0.0
    confirmed: bool = False

    def as_dict(self) -> dict:
        return {
            "person_id": self.person_id,
            "bbox": list(self.bbox),
            "det_score": round(float(self.det_score), 3),
            "is_known": self.is_known,
            "status": self.status,
            "identity": self.identity,
            "role": self.role,
            "similarity": round(float(self.similarity), 3),
            "confidence": round(float(self.confidence), 3),
            "confirmed": bool(self.confirmed),
        }

    def to_fusion_dict(self) -> Optional[dict]:
        if self.status not in (STATUS_KNOWN, STATUS_UNKNOWN):
            return None
        return {
            "person_id": self.person_id,
            "is_known": bool(self.is_known),
            "status": self.status,
            "identity": self.identity,
            "role": self.role,
            "similarity": round(float(self.similarity), 3),
            "confidence": round(float(self.confidence), 3),
        }


@dataclass
class FaceRecognitionResult:
    matches: List[FaceMatch] = field(default_factory=list)
    known_count: int = 0
    unknown_count: int = 0
    enrolled_people_count: int = 0
    inference_ms: float = 0.0
    skipped: bool = False
    sensor_healthy: bool = True
    status_text: str = "CREW VERIFICATION ACTIVE"
    evidence_summary: str = "No faces evaluated."
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "matches": [m.as_dict() for m in self.matches],
            "known_count": int(self.known_count),
            "unknown_count": int(self.unknown_count),
            "enrolled_people_count": int(self.enrolled_people_count),
            "inference_ms": round(float(self.inference_ms), 1),
            "skipped": bool(self.skipped),
            "sensor_healthy": bool(self.sensor_healthy),
            "status_text": self.status_text,
            "evidence_summary": self.evidence_summary,
            "timestamp": self.timestamp,
        }

    def to_fusion_results(self) -> List[dict]:
        out = []
        for m in self.matches:
            item = m.to_fusion_dict()
            if item is not None:
                out.append(item)
        return out

    def to_observations(self, iso_timestamp: Optional[str] = None) -> List[dict]:
        ts = iso_timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
        obs = []
        for m in self.matches:
            if m.status == STATUS_UNKNOWN:
                obs.append({
                    "timestamp": ts,
                    "source": "face_recognition",
                    "event": EVENT_UNKNOWN_PERSON,
                    "confidence": round(float(m.confidence), 3),
                    "person_id": m.person_id,
                    "duration_seconds": 0.0,
                    "sensor_healthy": bool(self.sensor_healthy),
                    "evidence_summary": (
                        f"Unrecognized face detected for Person {m.person_id} "
                        f"(max similarity {m.similarity:.2f} < threshold). Advisory only."
                    ),
                })
        return obs


def _parse_bbox(raw_bbox: Any) -> Optional[Tuple[int, int, int, int]]:
    if raw_bbox is None:
        return None
    if isinstance(raw_bbox, dict):
        if all(k in raw_bbox for k in ("x1", "y1", "x2", "y2")):
            return (
                int(raw_bbox["x1"]),
                int(raw_bbox["y1"]),
                int(raw_bbox["x2"]),
                int(raw_bbox["y2"]),
            )
        if all(k in raw_bbox for k in ("x", "y", "w", "h")):
            x, y = int(raw_bbox["x"]), int(raw_bbox["y"])
            return (x, y, x + int(raw_bbox["w"]), y + int(raw_bbox["h"]))
        return None
    if isinstance(raw_bbox, (list, tuple, np.ndarray)) and len(raw_bbox) >= 4:
        return (int(raw_bbox[0]), int(raw_bbox[1]), int(raw_bbox[2]), int(raw_bbox[3]))
    return None


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm > 1e-12:
        v = v / norm
    return v


def associate_face_to_person(
    face_bbox: Tuple[int, int, int, int],
    people: Optional[Sequence[dict]],
) -> Optional[Any]:
    """Match a detected face box (x1,y1,x2,y2) to the best tracked person_id."""
    if not people:
        return None

    fx1, fy1, fx2, fy2 = face_bbox
    fcx = 0.5 * (fx1 + fx2)
    fcy = 0.5 * (fy1 + fy2)
    f_area = max((fx2 - fx1) * (fy2 - fy1), 1)

    best_id = None
    best_score = 0.0

    for person in people:
        if not isinstance(person, dict):
            continue
        pid = person.get("id", person.get("person_id"))
        if pid is None:
            continue
        pb = _parse_bbox(person.get("bbox"))
        if pb is None:
            continue
        px1, py1, px2, py2 = pb
        pw = max(px2 - px1, 1)
        ph = max(py2 - py1, 1)

        ix1, iy1 = max(fx1, px1), max(fy1, py1)
        ix2, iy2 = min(fx2, px2), min(fy2, py2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        iof = inter / float(f_area)

        center_inside = (px1 <= fcx <= px2) and (py1 <= fcy <= py2)
        if not center_inside and iof < 0.35:
            continue

        rel_y = (fcy - py1) / float(ph)
        head_bonus = 0.25 if 0.0 <= rel_y <= 0.55 else 0.0
        size_prior = 1.0 / (1.0 + (pw * ph) / 1e6)
        score = iof + head_bonus + 0.05 * size_prior

        if score > best_score:
            best_score = score
            best_id = pid

    return best_id


class FaceRecognizer:
    """Offline YuNet + SFace crew identity verifier."""

    def __init__(
        self,
        cfg: Optional[FaceRecognitionConfig] = None,
        detector: Any = None,
        recognizer: Any = None,
        auto_load_gallery: bool = True,
    ):
        self.cfg = cfg or FaceRecognitionConfig.from_config()
        self._detector = detector
        self._recognizer = recognizer
        self._det_input_size: Optional[Tuple[int, int]] = None

        self.gallery: List[Dict[str, Any]] = []
        self._person_state: Dict[str, Dict[str, Any]] = {}
        self._last_check_t: float = -1e9
        self._last_result: FaceRecognitionResult = FaceRecognitionResult()

        if auto_load_gallery:
            dataset_root = Path(self.cfg.dataset_dir)
            if dataset_root.exists():
                self.load_or_build_gallery(dataset_root)

    def reset(self) -> None:
        self._person_state.clear()
        self._last_check_t = -1e9
        self._last_result = FaceRecognitionResult(
            enrolled_people_count=len(self.gallery)
        )

    def _ensure_models(self) -> Tuple[Any, Any]:
        if self._detector is None:
            det_path = Path(self.cfg.detector_model_path)
            if not det_path.exists():
                raise FileNotFoundError(
                    f"YuNet model not found: {det_path}. "
                    "Set FACE_DETECTOR_MODEL_PATH in config.py."
                )
            self._detector = cv2.FaceDetectorYN.create(
                str(det_path),
                "",
                (320, 320),
                self.cfg.det_score_threshold,
                self.cfg.nms_threshold,
                self.cfg.top_k,
            )

        if self._recognizer is None:
            rec_path = Path(self.cfg.recognizer_model_path)
            if not rec_path.exists():
                raise FileNotFoundError(
                    f"SFace model not found: {rec_path}. "
                    "Set FACE_RECOGNIZER_MODEL_PATH in config.py."
                )
            self._recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")

        return self._detector, self._recognizer

    def extract_faces_and_features(
        self, frame: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], float, np.ndarray]]:
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        det, rec = self._ensure_models()
        h, w = frame.shape[:2]
        if self._det_input_size != (w, h):
            det.setInputSize((w, h))
            self._det_input_size = (w, h)

        _, raw_faces = det.detect(frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        extracted = []
        for row in raw_faces:
            score = float(row[14]) if len(row) > 14 else 1.0
            if score < self.cfg.det_score_threshold:
                continue
            x, y, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + max(1, bw))
            y2 = min(h, y + max(1, bh))
            aligned = rec.alignCrop(frame, row)
            feat = rec.feature(aligned)
            extracted.append(((x1, y1, x2, y2), score, _l2_normalize(feat)))

        return extracted

    def enroll_embedding(self, name: str, role: str, embedding: np.ndarray) -> None:
        vec = _l2_normalize(embedding)
        key = f"{role.strip().lower()}:{name.strip().lower()}"
        for entry in self.gallery:
            if entry["key"] == key:
                stacked = np.vstack([entry["embeddings"], vec[None, :]])
                entry["embeddings"] = stacked
                entry["centroid"] = _l2_normalize(stacked.mean(axis=0))
                return

        self.gallery.append({
            "key": key,
            "name": name.strip(),
            "role": role.strip().lower(),
            "embeddings": vec[None, :],
            "centroid": vec.copy(),
        })

    def _compute_dataset_signature(self, dataset_dir: Path) -> Tuple[str, List[Tuple[str, str, Path]]]:
        roster_names: Dict[Tuple[str, str], str] = {}
        roster_path = dataset_dir / "enrolment_roster.json"
        if roster_path.exists():
            try:
                roster = json.loads(roster_path.read_text(encoding="utf-8"))
                for item in roster:
                    r = str(item.get("role", "")).strip().lower()
                    n = str(item.get("name", "")).strip()
                    slug = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in n).strip("_").lower()
                    if r and slug:
                        roster_names[(r, slug)] = n
            except Exception:
                pass

        records: List[Tuple[str, str, Path]] = []
        hasher = hashlib.sha256()

        for role_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            role = role_dir.name.strip().lower()
            for person_dir in sorted(p for p in role_dir.iterdir() if p.is_dir()):
                slug = person_dir.name.strip()
                display_name = roster_names.get((role, slug.lower()), slug)
                imgs = sorted(
                    p for p in person_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )
                for img_path in imgs:
                    st = img_path.stat()
                    hasher.update(f"{role}/{slug}/{img_path.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
                    records.append((display_name, role, img_path))

        return hasher.hexdigest(), records

    def load_or_build_gallery(self, dataset_dir: Optional[Path] = None) -> int:
        root = Path(dataset_dir or self.cfg.dataset_dir)
        self.gallery.clear()
        if not root.exists():
            return 0

        sig, records = self._compute_dataset_signature(root)
        cache_file = Path(self.cfg.cache_path)

        if cache_file.exists():
            try:
                with np.load(str(cache_file), allow_pickle=False) as data:
                    cached_sig = str(data["signature"].item())
                    if cached_sig == sig:
                        meta = json.loads(str(data["meta_json"].item()))
                        for idx, entry_meta in enumerate(meta):
                            embs = np.asarray(data[f"emb_{idx}"], dtype=np.float32)
                            self.gallery.append({
                                "key": entry_meta["key"],
                                "name": entry_meta["name"],
                                "role": entry_meta["role"],
                                "embeddings": embs,
                                "centroid": _l2_normalize(embs.mean(axis=0)),
                            })
                        return len(self.gallery)
            except Exception:
                pass

        for display_name, role, img_path in records:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            faces = self.extract_faces_and_features(img)
            if not faces:
                continue
            best_face = max(faces, key=lambda item: item[1])
            self.enroll_embedding(display_name, role, best_face[2])

        if self.gallery:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                meta = [
                    {"key": e["key"], "name": e["name"], "role": e["role"]}
                    for e in self.gallery
                ]
                arrays: Dict[str, Any] = {
                    "signature": np.array(sig),
                    "meta_json": np.array(json.dumps(meta)),
                }
                for idx, e in enumerate(self.gallery):
                    arrays[f"emb_{idx}"] = e["embeddings"]
                np.savez_compressed(str(cache_file), **arrays)
            except Exception:
                pass

        return len(self.gallery)

    def match_embedding(self, embedding: np.ndarray) -> Tuple[Optional[dict], float]:
        if not self.gallery:
            return None, 0.0

        query = _l2_normalize(embedding)
        best_entry = None
        best_sim = -1.0

        for entry in self.gallery:
            sims = entry["embeddings"] @ query
            max_sim = float(np.max(sims))
            cent_sim = float(np.dot(entry["centroid"], query))
            score = 0.75 * max_sim + 0.25 * cent_sim
            if score > best_sim:
                best_sim = score
                best_entry = entry

        return best_entry, best_sim

    def update(
        self,
        frame: Optional[np.ndarray],
        now: Optional[float] = None,
        people: Optional[Sequence[dict]] = None,
        sensor_healthy: bool = True,
    ) -> FaceRecognitionResult:
        now = time.monotonic() if now is None else float(now)

        if not sensor_healthy or frame is None or getattr(frame, "size", 0) == 0:
            self._person_state.clear()
            res = FaceRecognitionResult(
                enrolled_people_count=len(self.gallery),
                sensor_healthy=False,
                status_text="CREW VERIFICATION PAUSED (CAMERA UNHEALTHY)",
                evidence_summary="Camera unhealthy; face recognition suppressed.",
            )
            self._last_result = res
            return res

        if (now - self._last_check_t) < self.cfg.check_interval and self._last_check_t >= 0:
            return FaceRecognitionResult(
                matches=list(self._last_result.matches),
                known_count=self._last_result.known_count,
                unknown_count=self._last_result.unknown_count,
                enrolled_people_count=len(self.gallery),
                inference_ms=0.0,
                skipped=True,
                sensor_healthy=True,
                status_text=self._last_result.status_text,
                evidence_summary=self._last_result.evidence_summary,
            )

        self._last_check_t = now
        t0 = time.perf_counter()
        faces = self.extract_faces_and_features(frame)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        assigned_by_pid: Dict[str, Tuple[Tuple[int, int, int, int], float, np.ndarray]] = {}
        unassigned_faces: List[Tuple[Tuple[int, int, int, int], float, np.ndarray]] = []

        for bbox, det_score, emb in faces:
            pid = associate_face_to_person(bbox, people)
            if pid is not None:
                pkey = str(pid)
                prev = assigned_by_pid.get(pkey)
                if prev is None or det_score > prev[1]:
                    assigned_by_pid[pkey] = (bbox, det_score, emb)
            else:
                unassigned_faces.append((bbox, det_score, emb))

        matches: List[FaceMatch] = []
        active_pkeys = set()

        if people:
            for idx, person in enumerate(people):
                if not isinstance(person, dict):
                    continue
                pid = person.get("id", person.get("person_id", idx + 1))
                pkey = str(pid)
                active_pkeys.add(pkey)
                pb = _parse_bbox(person.get("bbox")) or (0, 0, 0, 0)

                if pkey in assigned_by_pid:
                    fbbox, det_score, emb = assigned_by_pid[pkey]
                    matches.append(self._classify_for_person(pkey, pid, fbbox, det_score, emb, now))
                else:
                    st = self._person_state.get(pkey)
                    if (
                        st is not None
                        and st.get("last_known") is not None
                        and (now - st.get("last_known_t", -1e9)) <= self.cfg.identity_hold_seconds
                    ):
                        lk = st["last_known"]
                        matches.append(FaceMatch(
                            person_id=pid,
                            bbox=pb,
                            det_score=0.0,
                            is_known=True,
                            status=STATUS_KNOWN,
                            identity=lk["identity"],
                            role=lk["role"],
                            similarity=lk["similarity"],
                            confidence=lk["confidence"],
                            confirmed=True,
                        ))
                    else:
                        if st is not None:
                            st["unknown_hits"] = 0
                            st["unknown_first_t"] = None
                        matches.append(FaceMatch(
                            person_id=pid,
                            bbox=pb,
                            status=STATUS_NO_FACE,
                            identity="NO_FACE",
                            role="unverified",
                            confidence=0.0,
                        ))

        for idx, (fbbox, det_score, emb) in enumerate(unassigned_faces):
            synth_id = f"face_{idx + 1}"
            pkey = synth_id
            active_pkeys.add(pkey)
            matches.append(self._classify_for_person(pkey, synth_id, fbbox, det_score, emb, now))

        for old_key in list(self._person_state.keys()):
            if old_key not in active_pkeys:
                del self._person_state[old_key]

        known_cnt = sum(1 for m in matches if m.status == STATUS_KNOWN)
        unknown_cnt = sum(1 for m in matches if m.status == STATUS_UNKNOWN)

        if unknown_cnt > 0:
            status_text = f"UNRECOGNIZED PERSON DETECTED ({unknown_cnt}) - VERIFY IDENTITY"
            summary = f"{unknown_cnt} unrecognized face(s) confirmed; {known_cnt} authorized crew verified."
        elif not self.gallery:
            status_text = "CREW VERIFICATION UNCONFIGURED (ENROLL CREW)"
            summary = "No enrolled crew profiles found; skipping unknown-person alerts."
        elif known_cnt > 0:
            names = ", ".join(f"{m.identity} ({m.role})" for m in matches if m.status == STATUS_KNOWN)
            status_text = f"CREW VERIFIED: {names.upper()}"
            summary = f"Authorized crew verified: {names}."
        else:
            status_text = "CREW VERIFICATION ACTIVE (AWAITING CLEAR FACE)"
            summary = "No clear front/profile face visible in frame."

        res = FaceRecognitionResult(
            matches=matches,
            known_count=known_cnt,
            unknown_count=unknown_cnt,
            enrolled_people_count=len(self.gallery),
            inference_ms=infer_ms,
            skipped=False,
            sensor_healthy=True,
            status_text=status_text,
            evidence_summary=summary,
        )
        self._last_result = res
        return res

    def _classify_for_person(
        self,
        pkey: str,
        pid: Any,
        fbbox: Tuple[int, int, int, int],
        det_score: float,
        emb: np.ndarray,
        now: float,
    ) -> FaceMatch:
        st = self._person_state.setdefault(pkey, {
            "unknown_hits": 0,
            "unknown_first_t": None,
            "last_known": None,
            "last_known_t": -1e9,
        })

        if not self.gallery:
            st["unknown_hits"] = 0
            st["unknown_first_t"] = None
            return FaceMatch(
                person_id=pid,
                bbox=fbbox,
                det_score=det_score,
                is_known=None,
                status=STATUS_UNCONFIGURED,
                identity="NO_CREW_ENROLLED",
                role="unconfigured",
                similarity=0.0,
                confidence=0.0,
                confirmed=False,
            )

        entry, sim = self.match_embedding(emb)

        if entry is not None and sim >= self.cfg.cosine_threshold:
            st["unknown_hits"] = 0
            st["unknown_first_t"] = None
            conf = float(min(1.0, max(0.60, sim)))
            st["last_known"] = {
                "identity": entry["name"],
                "role": entry["role"],
                "similarity": sim,
                "confidence": conf,
            }
            st["last_known_t"] = now
            return FaceMatch(
                person_id=pid,
                bbox=fbbox,
                det_score=det_score,
                is_known=True,
                status=STATUS_KNOWN,
                identity=entry["name"],
                role=entry["role"],
                similarity=sim,
                confidence=conf,
                confirmed=True,
            )

        if st["unknown_hits"] == 0:
            st["unknown_first_t"] = now
        st["unknown_hits"] += 1
        span = now - (st["unknown_first_t"] if st["unknown_first_t"] is not None else now)

        gap = max(0.0, self.cfg.cosine_threshold - max(sim, 0.0))
        unk_conf = float(min(1.0, max(0.65, 0.65 + 0.70 * gap)))

        if st["unknown_hits"] >= self.cfg.unknown_confirm_hits and span >= self.cfg.unknown_confirm_seconds:
            return FaceMatch(
                person_id=pid,
                bbox=fbbox,
                det_score=det_score,
                is_known=False,
                status=STATUS_UNKNOWN,
                identity="UNKNOWN",
                role="unauthorized",
                similarity=max(0.0, sim),
                confidence=unk_conf,
                confirmed=True,
            )

        return FaceMatch(
            person_id=pid,
            bbox=fbbox,
            det_score=det_score,
            is_known=None,
            status=STATUS_PENDING_UNKNOWN,
            identity="VERIFYING",
            role="verifying",
            similarity=max(0.0, sim),
            confidence=unk_conf,
            confirmed=False,
        )


def draw_face_overlay(frame: np.ndarray, result: Optional[FaceRecognitionResult]) -> np.ndarray:
    if frame is None or result is None or not result.matches:
        return frame

    vis = frame
    for m in result.matches:
        if m.status == STATUS_NO_FACE:
            continue
        x1, y1, x2, y2 = m.bbox
        if x2 <= x1 or y2 <= y1:
            continue

        if m.status == STATUS_KNOWN:
            color = (40, 200, 80)
            label = f"{m.role.upper()}: {m.identity} ({m.similarity:.2f})"
        elif m.status == STATUS_UNKNOWN:
            color = (0, 0, 255)
            label = f"UNKNOWN PERSON ({m.confidence:.2f})"
        elif m.status == STATUS_UNCONFIGURED:
            color = (180, 180, 180)
            label = "FACE DETECTED (NO CREW ENROLLED)"
        else:
            color = (0, 200, 255)
            label = "VERIFYING FACE..."

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            label,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis
