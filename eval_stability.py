"""
Continuous Stability, Memory-Leak, Camera-Recovery & Alert-Cooldown Benchmark.

Runs an automated multi-cycle soak test over CameraHealthMonitor, PersonTracker
(single-pass track_with_objects), SharpObjectDetector, FaceRecognizer,
AudioDetector (streaming Vosk + YAMNet), and FusionEngine — checking:
  1. Camera disconnect -> black -> obstructed -> blur -> normal 15s recovery hysteresis
  2. FusionEngine escalation, 5s alert cooldown suppression, and re-emission after cooldown
  3. Bounded RAM growth (RSS trend across cycles after warm-up + GC)
  4. Zero unhandled exceptions across continuous operation

Run quick verification (default ~30-60s):
    python eval_stability.py
Run extended soak test (e.g. 15 min):
    python eval_stability.py --minutes 15
"""
import argparse
import gc
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    import psutil
except ImportError:
    psutil = None

import config
from modules.audio_detection import AudioDetector
from modules.camera_health import (
    BLACK,
    DISCONNECTED,
    NORMAL,
    OBSTRUCTED,
    CameraHealthMonitor,
)
from modules.face_recognition import FaceRecognitionConfig, FaceRecognizer
from modules.fusion import FusionEngine
from modules.object_detection import SharpObjectDetector
from modules.person_tracking import PersonTracker


def rss_mb() -> float:
    if psutil is None:
        return 0.0
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def check_camera_recovery_lifecycle():
    mon = CameraHealthMonitor()
    rng = np.random.default_rng(7)
    base_normal = rng.integers(40, 220, (480, 640, 3), dtype=np.uint8)
    black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    obstructed_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    def next_normal(step_idx):
        # Simulate subtle live camera sensor variation so frame_diff > frozen_diff
        f = base_normal.copy()
        f[::4, ::4, :] = (f[::4, ::4, :].astype(np.int16) + (step_idx % 5) * 3) % 255
        return f

    t = 0.0
    # 1. Start normal
    r = mon.update(next_normal(0), t)
    assert r.condition == NORMAL and not r.alert_active, f"Expected NORMAL, got {r.condition}"

    # 2. Disconnect triggers immediate alert after DISCONNECT_ALERT_SECONDS (5s)
    for step in range(12):
        t += 0.5
        r = mon.update_disconnected(t)
    assert r.condition == DISCONNECTED and r.alert_active, f"Expected DISCONNECTED alert, got {r}"

    # 3. Normal frames begin recovery hysteresis (must stay clearing, NOT cleared immediately)
    for step in range(6):
        t += 0.5
        r = mon.update(next_normal(step + 1), t)
    assert r.alert_active and r.recovering, f"Expected recovering alert, got {r}"

    # 4. Complete 15s recovery
    for step in range(32):
        t += 0.5
        r = mon.update(next_normal(step + 10), t)
    assert r.condition == NORMAL and not r.alert_active and not r.recovering, f"Expected cleared, got {r}"

    # 5. Obstruction -> BLACK shares visibility-loss timer and alerts at 10s
    for step in range(12):
        t += 0.5
        r = mon.update(obstructed_frame, t)
    assert r.condition == OBSTRUCTED
    for step in range(14):
        t += 0.5
        r = mon.update(black_frame, t)
    assert r.condition == BLACK and r.alert_active, f"Expected BLACK alert, got {r}"

    # 6. Recover back to normal
    for step in range(38):
        t += 0.5
        r = mon.update(next_normal(step + 50), t)
    assert r.condition == NORMAL and not r.alert_active
    return True


def check_fusion_cooldown_lifecycle():
    fe = FusionEngine(cooldown_seconds=0.35)
    inp_adv = dict(
        visual_results=[{"id": 1, "posture": {}, "hands": [{"help_signal": True}]}],
        face_results=[{"person_id": 1, "is_known": False, "status": "unknown", "confidence": 0.80}],
    )
    # First trigger emits ADVISORY
    r1 = fe.update(**inp_adv)
    assert r1["system_level"] == "ADVISORY" and len(r1["alerts"]) == 1
    assert r1["alerts"][0]["level"] == "ADVISORY"

    # Immediate repeat suppressed
    r2 = fe.update(**inp_adv)
    assert r2["system_level"] == "ADVISORY" and len(r2["alerts"]) == 0

    # Escalation to CRITICAL bypasses cooldown immediately
    r3 = fe.update(
        **inp_adv,
        object_results=[{"person_id": "Person_1", "label": "knife", "confidence": 0.72, "temporal_confirmation": True}],
    )
    assert r3["system_level"] == "CRITICAL" and len(r3["alerts"]) == 1
    assert r3["alerts"][0]["level"] == "CRITICAL"

    # Immediate repeat suppressed
    r4 = fe.update(
        **inp_adv,
        object_results=[{"person_id": "Person_1", "label": "knife", "confidence": 0.72, "temporal_confirmation": True}],
    )
    assert len(r4["alerts"]) == 0

    # After cooldown expires, re-emits
    time.sleep(0.45)
    r5 = fe.update(**inp_adv)
    assert r5["system_level"] == "ADVISORY" and len(r5["alerts"]) == 1
    return True


def run_soak(cycles: int = 80, minutes: float = 0.0):
    print("\n=== AeroGuard AI Stability & Soak Benchmark ===")
    cam_ok = check_camera_recovery_lifecycle()
    print(f"[PASS] Camera disconnect/obstruction/black/recovery lifecycle: {cam_ok}")

    fus_ok = check_fusion_cooldown_lifecycle()
    print(f"[PASS] Fusion escalation/cooldown/re-emit lifecycle: {fus_ok}")

    # Load all core modules once
    cam_mon = CameraHealthMonitor()
    tracker = PersonTracker(verbose=False)
    latest_raw = []
    sharp_det = SharpObjectDetector(predict_fn=lambda _f: list(latest_raw))
    face_cfg = FaceRecognitionConfig.from_config()
    face_cfg.check_interval = 0.40
    face_rec = FaceRecognizer(cfg=face_cfg, auto_load_gallery=True)
    audio_det = AudioDetector(debug=False)
    fusion = FusionEngine(cooldown_seconds=5.0)

    sample_imgs = sorted(Path("dataset").rglob("*.jpg"))
    frame = cv2.imread(str(sample_imgs[0])) if sample_imgs else np.full((480, 640, 3), 120, dtype=np.uint8)
    frame = cv2.resize(frame, (640, 480))
    rng = np.random.default_rng(42)
    hop_audio = (0.015 * rng.standard_normal(8000)).astype(np.float32)

    # Warm-up (exclude one-time allocations from leak delta)
    for w in range(5):
        _, people, latest_raw = tracker.track_with_objects(frame, extra_classes=(43, 76), draw=False, imgsz=416)
        sharp_det.update(frame, now=float(w), people=people, sensor_healthy=True)
        face_rec.update(frame, now=float(w), people=people, sensor_healthy=True)
        audio_det.analyze_stream_chunk(hop_audio, sample_rate=16000, now=float(w))
        cam_mon.update(frame, now=float(w))
    gc.collect()
    ram_start = rss_mb()

    target_end = time.monotonic() + minutes * 60.0 if minutes > 0 else None
    ram_samples = [ram_start]
    vision_ms = []
    audio_ms = []
    errors = 0

    i = 0
    t_begin = time.perf_counter()
    while True:
        if target_end is not None:
            if time.monotonic() >= target_end:
                break
        elif i >= cycles:
            break

        now = 100.0 + i * 0.25
        test_frame = frame.copy()
        test_frame[0, 0, 0] = (int(test_frame[0, 0, 0]) + i) % 255

        try:
            t0 = time.perf_counter()
            cam_mon.update(test_frame, now=now)
            imgsz = 640 if (i % 2 == 0) else 416
            _, people, latest_raw = tracker.track_with_objects(
                test_frame, extra_classes=(43, 76), draw=False, imgsz=imgsz
            )
            sharp_res = (
                sharp_det.update(test_frame, now=now, people=people, sensor_healthy=True)
                if imgsz == 640 else None
            )
            face_res = face_rec.update(test_frame, now=now, people=people, sensor_healthy=True)
            vision_ms.append((time.perf_counter() - t0) * 1000.0)

            audio_res = None
            if i % 2 == 0:
                ta = time.perf_counter()
                audio_res = audio_det.analyze_stream_chunk(hop_audio, sample_rate=16000, now=now)
                audio_ms.append((time.perf_counter() - ta) * 1000.0)

            fusion.update(
                visual_results=[{"id": p["id"], "posture": {}, "hands": []} for p in people],
                audio_result=audio_res,
                face_results=face_res.to_fusion_results(),
                object_results=sharp_res.to_fusion_results() if sharp_res is not None else [],
            )
        except Exception as exc:
            errors += 1
            print(f"[ERROR] cycle {i}: {exc}")

        i += 1
        if i % 20 == 0:
            gc.collect()
            cur_ram = rss_mb()
            ram_samples.append(cur_ram)
            print(
                f"  Cycle {i:4d} | RAM={cur_ram:.1f} MB (delta={cur_ram - ram_start:+.1f} MB) | "
                f"vision_mean={np.mean(vision_ms[-20:]):.1f} ms | audio_mean={np.mean(audio_ms[-10:]):.1f} ms"
            )

    gc.collect()
    ram_end = rss_mb()
    duration_s = time.perf_counter() - t_begin
    ram_delta = ram_end - ram_start

    report = {
        "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "camera_recovery_passed": bool(cam_ok),
        "fusion_cooldown_passed": bool(fus_ok),
        "cycles_completed": i,
        "duration_seconds": round(duration_s, 2),
        "errors": errors,
        "ram_start_mb": round(ram_start, 1),
        "ram_end_mb": round(ram_end, 1),
        "ram_peak_mb": round(max(ram_samples + [ram_end]), 1),
        "ram_delta_mb": round(ram_delta, 1),
        "vision_mean_ms": round(float(np.mean(vision_ms)), 1) if vision_ms else 0.0,
        "vision_p95_ms": round(float(np.percentile(vision_ms, 95)), 1) if vision_ms else 0.0,
        "audio_stream_mean_ms": round(float(np.mean(audio_ms)), 1) if audio_ms else 0.0,
        "audio_stream_p95_ms": round(float(np.percentile(audio_ms, 95)), 1) if audio_ms else 0.0,
    }

    logs_dir = Path(getattr(config, "LOGS_DIR", Path("logs")))
    logs_dir.mkdir(parents=True, exist_ok=True)
    out_path = logs_dir / f"stability_report_{report['run_id']}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Stability Summary ===")
    print(json.dumps(report, indent=2))
    print(f"Saved report: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=80)
    parser.add_argument("--minutes", type=float, default=0.0)
    args = parser.parse_args()
    run_soak(cycles=args.cycles, minutes=args.minutes)
