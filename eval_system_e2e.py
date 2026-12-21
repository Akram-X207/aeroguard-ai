
"""
Full-System End-to-End Integration & Resource Benchmark for AeroGuard AI.

Evaluates:
- Multimodal FusionEngine escalation scenarios
- Camera health monitoring
- YOLO + ByteTrack person tracking
- Sharp-object detection
- Face recognition
- YAMNet + Vosk audio analysis
- CPU, RAM, latency and estimated video FPS

Run: python eval_system_e2e.py
"""

import csv
from datetime import datetime
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

try:
    import psutil
except ImportError:
    psutil = None

import config
from modules.audio_detection import AudioDetector
from modules.camera_health import CameraHealthMonitor
from modules.face_recognition import FaceRecognitionConfig, FaceRecognizer
from modules.fusion import FusionEngine
from modules.object_detection import SharpObjectDetector
from modules.person_tracking import PersonTracker


def get_memory_mb() -> float:
    if psutil is not None:
        proc = psutil.Process(os.getpid())
        return proc.memory_info().rss / (1024.0 * 1024.0)
    return 0.0


def run_fusion_e2e_scenarios():
    print("\n[1/2] END-TO-END MULTIMODAL FUSION SCENARIO VERIFICATION...")

    fe = FusionEngine(cooldown_seconds=5.0)
    scenarios = []

    # Scenario 1: Authorized crew, normal posture and clean audio.
    out1 = fe.update(
        visual_results=[
            {"id": 1, "posture": {"possible_fall": False}, "hands": []}
        ],
        audio_result={"distress_detected": False, "confidence": 0.05},
        face_results=[
            {
                "person_id": 1,
                "is_known": True,
                "status": "known",
                "confidence": 0.91,
            }
        ],
        object_results=[],
    )

    scenarios.append(
        ("1. Authorized Crew Baseline", "NORMAL",
         out1["system_level"], out1["assessments"])
    )

    # Scenario 2: Single-source possible fall.
    fe_s2 = FusionEngine(cooldown_seconds=0.0)

    out2 = fe_s2.update(
        visual_results=[
            {"id": 1, "posture": {"possible_fall": True}, "hands": []}
        ]
    )

    scenarios.append(
        ("2. Single-Source Fall Cue", "CONFIRM",
         out2["system_level"], out2["assessments"])
    )

    # Scenario 3: Unknown person + help signal.
    fe_s3 = FusionEngine(cooldown_seconds=5.0)

    scenario3_input = {
        "visual_results": [
            {
                "id": 2,
                "posture": {},
                "hands": [{"help_signal": True}],
            }
        ],
        "face_results": [
            {
                "person_id": 2,
                "is_known": False,
                "status": "unknown",
                "confidence": 0.78,
            }
        ],
    }

    out3 = fe_s3.update(**scenario3_input)

    scenarios.append(
        ("3. Unknown Person + Help Signal", "ADVISORY",
         out3["system_level"], out3["assessments"])
    )

    # Scenario 4: Unknown person + sharp object + audio distress.
    fe_s4 = FusionEngine(cooldown_seconds=0.0)

    out4 = fe_s4.update(
        visual_results=[
            {"id": 2, "posture": {}, "hands": []}
        ],
        audio_result={
            "person_id": 2,
            "distress_detected": True,
            "confidence": 0.62,
        },
        face_results=[
            {
                "person_id": 2,
                "is_known": False,
                "status": "unknown",
                "confidence": 0.82,
            }
        ],
        object_results=[
            {
                "person_id": 2,
                "label": "knife",
                "confidence": 0.74,
            }
        ],
    )

    scenarios.append(
        ("4. Multi-Modal Threat Escalation", "CRITICAL",
         out4["system_level"], out4["assessments"])
    )

    # Scenario 5: Repeated advisory within the cooldown period.
    out5_repeat = fe_s3.update(**scenario3_input)

    cooldown_ok = (
        out5_repeat["system_level"] == "ADVISORY"
        and len(out5_repeat["alerts"]) == 0
    )

    scenarios.append(
        (
            "5. Alert Cooldown Suppression",
            "SUPPRESSED",
            "SUPPRESSED" if cooldown_ok else "LEAKED",
            out5_repeat["assessments"],
        )
    )

    passed = 0
    rows = []

    for name, expected, actual, assessments in scenarios:
        ok = expected == actual
        passed += int(ok)

        score = (
            assessments[0]["risk_score"]
            if assessments else 0.0
        )

        sources = (
            ",".join(assessments[0]["sources"])
            if assessments else "none"
        )

        print(
            f"      -> {name:<34} | "
            f"Expected: {expected:<10} | "
            f"Actual: {actual:<10} | "
            f"Score: {score:.2f} | "
            f"Sources: {sources}"
        )

        rows.append({
            "scenario": name,
            "expected_level": expected,
            "actual_level": actual,
            "passed": int(ok),
            "risk_score": score,
            "sources": sources,
        })

    print(
        f"\nFusion scenarios passed: {passed}/{len(scenarios)}"
    )

    return rows, {
        "scenarios_total": len(scenarios),
        "scenarios_passed": passed,
    }


def run_pipeline_resource_benchmark(iterations: int = 15):

    print(
        f"\n[2/2] FULL-PIPELINE THROUGHPUT & "
        f"RESOURCE BENCHMARK ({iterations} cycles)..."
    )

    ram_before_mb = get_memory_mb()

    if psutil is not None:
        psutil.cpu_percent(interval=None)

    # Initialize all models.
    t_load0 = time.perf_counter()

    cam_mon = CameraHealthMonitor()
    tracker = PersonTracker()
    sharp_det = SharpObjectDetector()

    face_cfg = FaceRecognitionConfig.from_config()
    face_cfg.check_interval = 0.0

    face_rec = FaceRecognizer(
        cfg=face_cfg,
        auto_load_gallery=True,
    )

    audio_det = AudioDetector()
    fusion = FusionEngine(cooldown_seconds=5.0)

    cold_start_s = time.perf_counter() - t_load0
    ram_loaded_mb = get_memory_mb()

    # Load a sample frame.
    sample_imgs = sorted(Path("dataset").rglob("*.jpg"))

    if sample_imgs:
        frame = cv2.imread(str(sample_imgs[0]))

        if frame is None:
            raise RuntimeError(
                f"Could not read sample image: {sample_imgs[0]}"
            )

        frame = cv2.resize(frame, (640, 480))

    else:
        print(
            "\nWARNING: No enrollment/sample JPG found in dataset/. "
            "Using a synthetic frame for benchmarking."
        )

        frame = np.full(
            (480, 640, 3),
            120,
            dtype=np.uint8,
        )

    rng = np.random.default_rng(42)

    audio_2s = (
        0.02 * rng.standard_normal(32000)
    ).astype(np.float32)

    timings = {
        "camera_health_ms": [],
        "person_tracking_ms": [],
        "sharp_object_ms": [],
        "face_recognition_ms": [],
        "audio_yamnet_vosk_ms": [],
        "fusion_engine_ms": [],
    }

    # Warm-up pass.
    print("\nWarming up models...")

    _ = tracker.track(frame)

    _ = sharp_det.update(
        frame,
        now=1.0,
        people=[],
    )

    _ = face_rec.update(
        frame,
        now=1.0,
        people=[],
    )

    _ = audio_det.analyze_audio(
        audio_2s,
        sample_rate=16000,
    )

    print("Warm-up complete.")

    t_bench0 = time.perf_counter()

    for i in range(iterations):

        now = 10.0 + i * 0.5

        test_frame = frame.copy()

        # Small pixel variation for camera-health testing.
        test_frame[0, 0, 0] = (
            int(test_frame[0, 0, 0]) + i
        ) % 255

        # 1. Camera health.
        t0 = time.perf_counter()

        cam_health = cam_mon.update(
            test_frame,
            now=now,
        )

        timings["camera_health_ms"].append(
            (time.perf_counter() - t0) * 1000.0
        )

        # 2. Person tracking.
        # PersonTracker.track() returns:
        # (annotated_frame, detected_people)
        t0 = time.perf_counter()

        _, people = tracker.track(test_frame)

        timings["person_tracking_ms"].append(
            (time.perf_counter() - t0) * 1000.0
        )

        # 3. Sharp-object detection.
        t0 = time.perf_counter()

        sharp_res = sharp_det.update(
            test_frame,
            now=now,
            people=people,
            sensor_healthy=True,
        )

        timings["sharp_object_ms"].append(
            (time.perf_counter() - t0) * 1000.0
        )

        # 4. Face recognition.
        t0 = time.perf_counter()

        face_res = face_rec.update(
            test_frame,
            now=now,
            people=people,
            sensor_healthy=True,
        )

        timings["face_recognition_ms"].append(
            (time.perf_counter() - t0) * 1000.0
        )

        # 5. Audio analysis.
        if i % 2 == 0:

            t0 = time.perf_counter()

            audio_res = audio_det.analyze_audio(
                audio_2s,
                sample_rate=16000,
            )

            timings["audio_yamnet_vosk_ms"].append(
                (time.perf_counter() - t0) * 1000.0
            )

        else:
            audio_res = None

        # 6. Multimodal fusion.
        t0 = time.perf_counter()

        _ = fusion.update(
            visual_results=[
                {
                    "id": p["id"],
                    "posture": {},
                    "hands": [],
                }
                for p in people
            ],
            audio_result=audio_res,
            face_results=face_res.to_fusion_results(),
            object_results=sharp_res.to_fusion_results(),
        )

        timings["fusion_engine_ms"].append(
            (time.perf_counter() - t0) * 1000.0
        )

        print(
            f"Benchmark cycle {i + 1}/{iterations} completed "
            f"| People detected: {len(people)}"
        )

    total_bench_s = time.perf_counter() - t_bench0

    cpu_pct = (
        psutil.cpu_percent(interval=None)
        if psutil is not None else 0.0
    )

    ram_peak_mb = get_memory_mb()

    # Calculate video-path latency.
    video_modules = [
        "camera_health_ms",
        "person_tracking_ms",
        "sharp_object_ms",
        "face_recognition_ms",
        "fusion_engine_ms",
    ]

    video_step_ms = sum(
        float(np.mean(timings[key]))
        for key in video_modules
        if timings[key]
    )

    est_video_fps = (
        1000.0 / max(video_step_ms, 1e-3)
    )

    summary = {
        "cold_start_seconds": round(cold_start_s, 2),
        "benchmark_duration_seconds": round(total_bench_s, 2),
        "ram_before_mb": round(ram_before_mb, 1),
        "ram_loaded_mb": round(ram_loaded_mb, 1),
        "ram_peak_mb": round(ram_peak_mb, 1),
        "cpu_utilization_pct": round(float(cpu_pct), 1),
        "video_pipeline_step_ms": round(
            float(video_step_ms), 1
        ),
        "estimated_video_pipeline_fps": round(
            float(est_video_fps), 1
        ),
        "module_mean_latency_ms": {
            key: round(float(np.mean(values)), 2)
            for key, values in timings.items()
            if values
        },
        "module_p95_latency_ms": {
            key: round(
                float(np.percentile(values, 95)), 2
            )
            for key, values in timings.items()
            if values
        },
    }

    print("\n=== Full-System Resource & Latency Breakdown ===")

    print(
        f"All-Models Cold Start Time: "
        f"{summary['cold_start_seconds']} s"
    )

    print(
        f"RAM Usage (Base -> Loaded -> Peak): "
        f"{summary['ram_before_mb']} MB -> "
        f"{summary['ram_loaded_mb']} MB -> "
        f"{summary['ram_peak_mb']} MB"
    )

    print(
        f"CPU Utilization: "
        f"{summary['cpu_utilization_pct']}%"
    )

    print(
        f"Combined Video AI Pipeline Step: "
        f"{summary['video_pipeline_step_ms']} ms "
        f"(~{summary['estimated_video_pipeline_fps']} FPS)"
    )

    for mod, mean_val in summary["module_mean_latency_ms"].items():

        p95_val = summary["module_p95_latency_ms"][mod]

        print(
            f"  - {mod:<24}: "
            f"mean={mean_val:6.2f} ms | "
            f"p95={p95_val:6.2f} ms"
        )

    return summary


def main():

    scenario_rows, scenario_summary = (
        run_fusion_e2e_scenarios()
    )

    perf_summary = run_pipeline_resource_benchmark(
        iterations=15
    )

    logs_dir = Path(
        getattr(config, "LOGS_DIR", Path("logs"))
    )

    logs_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    csv_path = (
        logs_dir /
        f"system_e2e_scenarios_{run_id}.csv"
    )

    json_path = (
        logs_dir /
        f"system_e2e_benchmark_{run_id}.json"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(scenario_rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(scenario_rows)

    report = {
        "run_id": run_id,
        "e2e_scenarios": scenario_summary,
        "system_performance": perf_summary,
    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    print(f"\nSaved Scenario CSV:  {csv_path}")
    print(f"Saved Benchmark JSON: {json_path}")


if __name__ == "__main__":
    main()
