"""Cloud- and browser-ready media analyzer for AeroGuard AI.

Runs the AeroGuard AI pipeline on uploaded images, video clips, or audio files
without requiring local webcam or microphone hardware.
"""
from __future__ import annotations

import io
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from aeroguard.overlays import (
    draw_face_with_person_overlay,
    draw_hud_strip,
    draw_tracking_boxes,
)
from modules.audio_health import compute_audio_metrics
from modules.camera_health import classify_frame
from modules.face_recognition import FaceRecognitionResult, FaceRecognizer
from modules.fusion import FusionEngine
from modules.object_detection import SharpObjectDetector, draw_sharp_object_overlay


def analyze_image(
    image_bgr: np.ndarray,
    tracker=None,
    face_recognizer: Optional[FaceRecognizer] = None,
) -> Dict[str, Any]:
    """Run camera health, YOLO person/sharp-object detection, and face verification on one image."""
    t0 = time.perf_counter()
    condition, metrics = classify_frame(image_bgr)
    cam_healthy = condition not in ("BLACK", "OBSTRUCTED", "FROZEN", "DISCONNECTED")

    people: List[dict] = []
    sharp_raw: List[tuple] = []
    if tracker is not None and cam_healthy:
        _, people, sharp_raw = tracker.track_with_objects(
            image_bgr,
            extra_classes=(43, 76),
            draw=False,
            imgsz=int(getattr(config, "SHARP_OBJECT_IMGSZ", 640)),
        )

    # Single-image sharp-object check (immediate report with advisory label)
    sharp_dets = []
    if sharp_raw and cam_healthy:
        sd = SharpObjectDetector(predict_fn=lambda _f: list(sharp_raw))
        sd.cfg.min_confirm_hits = 1
        sd.cfg.confirm_seconds = 0.0
        sd.cfg.min_hit_ratio = 0.0
        sharp_res = sd.update(image_bgr, now=1.0, people=people, sensor_healthy=True)
        sharp_dets = sharp_res.to_fusion_results()
    else:
        sd = SharpObjectDetector(predict_fn=lambda _f: [])
        sharp_res = sd.update(image_bgr, now=1.0, people=people, sensor_healthy=cam_healthy)

    face_res = FaceRecognitionResult()
    if face_recognizer is not None and cam_healthy:
        prev_interval = face_recognizer.cfg.check_interval
        face_recognizer.cfg.check_interval = 0.0
        try:
            face_res = face_recognizer.update(
                image_bgr, now=time.monotonic(), people=people, sensor_healthy=True
            )
            match_by_pid = {str(m.person_id): m for m in face_res.matches if m.person_id is not None}
            for person in people:
                m = match_by_pid.get(str(person.get("id")))
                if m is not None:
                    person["identity"] = m.identity
                    person["role"] = m.role
                    person["face_status"] = m.status
                    person["face_similarity"] = round(m.similarity, 3)
        finally:
            face_recognizer.cfg.check_interval = prev_interval

    fe = FusionEngine(cooldown_seconds=0.0)
    fusion_res = fe.update(
        visual_results=[{"id": p["id"], "posture": {}, "hands": []} for p in people],
        audio_result=None,
        face_results=face_res.to_fusion_results(),
        object_results=sharp_dets,
        camera_condition=condition,
    )

    face_drawn = {
        str(m.person_id) for m in face_res.matches
        if m.status != "no_face" and m.person_id is not None and m.bbox[2] > m.bbox[0]
    }
    vis = draw_tracking_boxes(image_bgr, people, skip_header_pids=face_drawn)
    if sharp_res.detections:
        vis = draw_sharp_object_overlay(vis, sharp_res, show_banner=False)
    if face_res.matches:
        vis = draw_face_with_person_overlay(vis, face_res, people)
    cam_sev = "ok" if condition == "NORMAL" else ("warn" if condition == "BLURRED" else "alert")
    vis = draw_hud_strip(vis, condition, cam_sev, fusion_res["system_level"], len(people))

    return {
        "annotated_bgr": vis,
        "camera_condition": condition,
        "camera_metrics": metrics,
        "people": people,
        "sharp_object": sharp_res.as_dict(),
        "face_result": face_res.as_dict(),
        "fusion_result": fusion_res,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def decode_audio_bytes(data: bytes, filename: str = "audio.wav", target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Decode WAV/MP3/OGG/M4A/FLAC bytes into mono float32 audio at target_sr."""
    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        import soundfile as sf
        audio, sr = sf.read(str(tmp_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
    except Exception:
        import librosa
        mono, sr = librosa.load(str(tmp_path), sr=target_sr, mono=True)
    finally:
        tmp_path.unlink(missing_ok=True)

    if sr != target_sr and mono.size > 0:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), int(target_sr))
        mono = resample_poly(mono, target_sr // g, int(sr) // g).astype(np.float32)
        sr = target_sr
    return mono.astype(np.float32), int(sr)


def analyze_audio_clip(audio_bytes: bytes, filename: str, audio_detector) -> Dict[str, Any]:
    """Analyze an uploaded audio clip with Vosk + YAMNet (ONNX or TF)."""
    t0 = time.perf_counter()
    mono, sr = decode_audio_bytes(audio_bytes, filename, target_sr=int(config.AUDIO_SAMPLE_RATE))
    metrics = compute_audio_metrics(mono)
    result = audio_detector.analyze_audio(mono, sample_rate=sr)
    fe = FusionEngine(cooldown_seconds=0.0)
    fusion_res = fe.update(audio_result=result)
    return {
        "duration_seconds": round(len(mono) / max(sr, 1), 2),
        "sample_rate": sr,
        "metrics": metrics,
        "audio_result": result,
        "fusion_result": fusion_res,
        "waveform_preview": mono[:: max(1, len(mono) // 250)].tolist() if mono.size else [],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def analyze_video_sample(
    video_bytes: bytes,
    filename: str,
    tracker,
    face_recognizer: Optional[FaceRecognizer] = None,
    max_frames: int = 12,
) -> Dict[str, Any]:
    """Sample frames evenly across an uploaded video clip and aggregate detections."""
    suffix = Path(filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    frame_reports: List[dict] = []
    sample_annotated: List[np.ndarray] = []
    peak_level = "NORMAL"
    level_rank = {"NORMAL": 0, "CONFIRM": 1, "ADVISORY": 2, "CRITICAL": 3}

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        duration = round(total_frames / max(fps, 1.0), 2) if total_frames > 0 else 0.0
        step = max(1, total_frames // max_frames) if total_frames > 0 else 10

        idx = 0
        sampled = 0
        while sampled < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            rep = analyze_image(frame, tracker=tracker, face_recognizer=face_recognizer)
            lvl = rep["fusion_result"]["system_level"]
            if level_rank.get(lvl, 0) > level_rank.get(peak_level, 0):
                peak_level = lvl
            frame_reports.append({
                "frame": idx,
                "time_s": round(idx / max(fps, 1.0), 2),
                "camera": rep["camera_condition"],
                "people": len(rep["people"]),
                "sharp_object": rep["sharp_object"]["label"] if rep["sharp_object"]["raw_detected"] else "None",
                "level": lvl,
            })
            if len(sample_annotated) < 6:
                sample_annotated.append(rep["annotated_bgr"])
            sampled += 1
            idx += step
            if total_frames > 0 and idx >= total_frames:
                break
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "duration_seconds": duration,
        "frames_analyzed": len(frame_reports),
        "peak_level": peak_level,
        "timeline": frame_reports,
        "thumbnails_bgr": sample_annotated,
    }

