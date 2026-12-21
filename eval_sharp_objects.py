"""
Live webcam evaluation tool for SharpObjectDetector (evidence-logged).
Run: python eval_sharp_objects.py

Controls in video window:
  n = NEGATIVE / look-alike mode (empty hands, pen, phone, ruler, glasses)
  p = POSITIVE prop mode (hold safe scissors / butter knife in clear view)
  r = reset detector state between trials
  q = quit, print summary table, and save CSV + JSON logs to logs/
"""
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

import config
from modules.object_detection import (
    SharpObjectConfig,
    SharpObjectDetector,
    draw_sharp_object_overlay,
)


def main():
    cfg = SharpObjectConfig.from_config()
    detector = SharpObjectDetector(cfg=cfg)

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    logs_dir = Path(getattr(config, "LOGS_DIR", Path("logs")))
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = logs_dir / f"sharp_object_eval_{run_id}.csv"
    json_path = logs_dir / f"sharp_object_eval_{run_id}.json"

    mode = "NEGATIVE"
    stats = {
        "POSITIVE": {
            "checks": 0,
            "raw_hits": 0,
            "confirmed_ticks": 0,
            "confirmed_episodes": 0,
            "seconds": 0.0,
        },
        "NEGATIVE": {
            "checks": 0,
            "raw_hits": 0,
            "confirmed_ticks": 0,
            "confirmed_episodes": 0,
            "seconds": 0.0,
        },
    }

    infer_times = []
    frame_times = []
    confirm_delays = []
    rows = []

    t_start = time.monotonic()
    prev_t = t_start
    prev_confirmed = False
    pos_episode_start = None
    pos_confirmed_this_trial = False

    print("Live Sharp-Object Eval started (click the video window so keys register):")
    print("  [n] NEGATIVE / look-alike mode (default)")
    print("  [p] POSITIVE prop mode (scissors / safe knife)")
    print("  [r] Reset detector state")
    print("  [q] Quit and save evaluation report\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            now = time.monotonic()
            dt = now - prev_t
            prev_t = now
            frame_times.append(dt)
            stats[mode]["seconds"] += dt

            res = detector.update(frame, now=now, sensor_healthy=True)
            if not res.skipped:
                infer_times.append(res.inference_ms)
                stats[mode]["checks"] += 1
                if res.raw_detected:
                    stats[mode]["raw_hits"] += 1
                if res.detected:
                    stats[mode]["confirmed_ticks"] += 1

                if res.detected and not prev_confirmed:
                    stats[mode]["confirmed_episodes"] += 1
                    print(
                        f"  [CONFIRMED | {mode}] label={res.label} conf={res.confidence:.2f} "
                        f"dur={res.duration_seconds:.1f}s"
                    )
                    if mode == "POSITIVE" and pos_episode_start is not None and not pos_confirmed_this_trial:
                        delay = now - pos_episode_start
                        confirm_delays.append(delay)
                        pos_confirmed_this_trial = True
                        print(f"    -> Confirmation delay from prop entry: {delay:.2f}s")
                elif not res.detected and prev_confirmed:
                    print(f"  [CLEARED   | {mode}] alert cleared")

                prev_confirmed = res.detected

                rows.append({
                    "elapsed_s": round(now - t_start, 2),
                    "mode": mode,
                    "raw_detected": int(res.raw_detected),
                    "confirmed": int(res.detected),
                    "label": res.label,
                    "confidence": round(res.confidence, 3),
                    "hit_count": res.hit_count,
                    "hit_ratio": round(res.hit_ratio, 3),
                    "duration_s": round(res.duration_seconds, 2),
                    "inference_ms": round(res.inference_ms, 1),
                })

            vis = draw_sharp_object_overlay(frame, res)
            fps = 1.0 / max(float(np.mean(frame_times[-30:])), 1e-6)
            avg_ms = float(np.mean(infer_times[-20:])) if infer_times else 0.0
            mode_color = (0, 255, 255) if mode == "POSITIVE" else (0, 255, 0)
            hud = (
                f"MODE: {mode} (p/n/r/q) | FPS: {fps:.1f} | "
                f"YOLO: {avg_ms:.0f}ms | Hits: {res.hit_count} ({res.hit_ratio:.0%})"
            )
            cv2.rectangle(vis, (0, vis.shape[0] - 28), (vis.shape[1], vis.shape[0]), (20, 20, 20), -1)
            cv2.putText(
                vis, hud, (8, vis.shape[0] - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, mode_color, 1, cv2.LINE_AA
            )
            cv2.imshow("AeroGuard AI - Sharp Object Eval", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("p"):
                mode = "POSITIVE"
                pos_episode_start = time.monotonic()
                pos_confirmed_this_trial = False
                print("[MODE] POSITIVE (hold sharp prop clearly in frame)")
            elif key == ord("n"):
                mode = "NEGATIVE"
                pos_episode_start = None
                pos_confirmed_this_trial = False
                print("[MODE] NEGATIVE (empty hands / pen / phone / ruler)")
            elif key == ord("r"):
                detector.reset()
                prev_confirmed = False
                pos_episode_start = time.monotonic() if mode == "POSITIVE" else None
                pos_confirmed_this_trial = False
                print("[RESET] Detector state cleared")
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    avg_fps = 1.0 / max(float(np.mean(frame_times)), 1e-6) if frame_times else 0.0
    avg_ms = float(np.mean(infer_times)) if infer_times else 0.0
    p95_ms = float(np.percentile(infer_times, 95)) if infer_times else 0.0
    avg_delay = float(np.mean(confirm_delays)) if confirm_delays else None

    # Save per-check CSV
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "run_id": run_id,
        "config": {
            "model_path": cfg.model_path,
            "imgsz": cfg.imgsz,
            "min_confidence": cfg.min_confidence,
            "check_interval_s": cfg.check_interval,
            "confirm_seconds": cfg.confirm_seconds,
            "min_confirm_hits": cfg.min_confirm_hits,
            "clear_seconds": cfg.clear_seconds,
        },
        "performance": {
            "avg_loop_fps": round(avg_fps, 2),
            "avg_yolo_ms": round(avg_ms, 1),
            "p95_yolo_ms": round(p95_ms, 1),
            "avg_confirm_delay_s": round(avg_delay, 2) if avg_delay is not None else None,
            "confirm_delays_s": [round(d, 2) for d in confirm_delays],
        },
        "modes": {},
    }

    print("\n=== Sharp-Object Live Evaluation Summary ===")
    print(f"Average Loop FPS:         {avg_fps:.1f}")
    print(f"Average YOLO Inference:   {avg_ms:.1f} ms (p95: {p95_ms:.1f} ms)")
    if avg_delay is not None:
        print(f"Mean Confirmation Delay:  {avg_delay:.2f} s ({len(confirm_delays)} trial(s))")
    else:
        print("Mean Confirmation Delay:  N/A (no POSITIVE confirmation recorded)")

    print("-" * 92)
    print(f"{'MODE':<9} | {'TIME':>6} | {'CHECKS':>6} | {'RAW HITS':>14} | {'CONFIRMED':>15} | {'EPISODES':>8} | {'FP/MIN':>6}")
    print("-" * 92)

    for m in ("POSITIVE", "NEGATIVE"):
        s = stats[m]
        mins = max(s["seconds"] / 60.0, 1e-6)
        raw_rate = (s["raw_hits"] / s["checks"] * 100.0) if s["checks"] else 0.0
        conf_rate = (s["confirmed_ticks"] / s["checks"] * 100.0) if s["checks"] else 0.0
        ep_per_min = s["confirmed_episodes"] / mins if s["seconds"] > 0 else 0.0
        fp_col = f"{ep_per_min:6.2f}" if m == "NEGATIVE" else "   -  "
        print(
            f"{m:<9} | {s['seconds']:5.1f}s | {s['checks']:6d} | "
            f"{s['raw_hits']:4d} ({raw_rate:5.1f}%) | "
            f"{s['confirmed_ticks']:4d} ({conf_rate:5.1f}%) | "
            f"{s['confirmed_episodes']:8d} | {fp_col}"
        )
        summary["modes"][m] = {
            **s,
            "seconds": round(s["seconds"], 2),
            "raw_hit_rate_pct": round(raw_rate, 2),
            "confirmed_rate_pct": round(conf_rate, 2),
            "episodes_per_min": round(ep_per_min, 2),
        }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("-" * 92)
    print(f"Saved CSV log:  {csv_path}")
    print(f"Saved JSON log: {json_path}")


if __name__ == "__main__":
    main()
