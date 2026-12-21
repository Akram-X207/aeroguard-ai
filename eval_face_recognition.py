"""
Offline Leave-One-Out + Live Webcam Evaluation for modules/face_recognition.py.
Run: python eval_face_recognition.py
"""
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np

import config
from modules.face_recognition import (
    FaceRecognitionConfig,
    FaceRecognizer,
    STATUS_KNOWN,
    draw_face_overlay,
)


def run_loocv_and_impostor_benchmark(cfg: FaceRecognitionConfig):
    ds_dir = Path(cfg.dataset_dir)
    probe_fr = FaceRecognizer(cfg=cfg, auto_load_gallery=False)
    _, records = probe_fr._compute_dataset_signature(ds_dir)

    extracted = []
    latencies_ms = []
    for name, role, img_path in records:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        t0 = time.perf_counter()
        faces = probe_fr.extract_faces_and_features(img)
        ms = (time.perf_counter() - t0) * 1000.0
        if faces:
            best = max(faces, key=lambda x: x[1])
            extracted.append((name, role, img_path, best[1], best[2]))
            latencies_ms.append(ms)

    print(f"\n[1/2] LEAVE-ONE-OUT GALLERY & IMPOSTOR BENCHMARK ({len(extracted)} enrolled images)...")
    rows = []
    loocv_hits = 0

    for i, (true_name, true_role, img_path, det_score, query_emb) in enumerate(extracted):
        eval_fr = FaceRecognizer(cfg=cfg, auto_load_gallery=False)
        for j, (enr_name, enr_role, _, _, enr_emb) in enumerate(extracted):
            if i != j:
                eval_fr.enroll_embedding(enr_name, enr_role, enr_emb)

        match_entry, sim = eval_fr.match_embedding(query_emb)
        accepted = bool(match_entry is not None and sim >= cfg.cosine_threshold and match_entry["name"] == true_name)
        loocv_hits += int(accepted)
        rows.append({
            "probe_type": "enrolled_loocv",
            "file": str(img_path.relative_to(ds_dir)),
            "expected_identity": true_name,
            "predicted_identity": match_entry["name"] if (match_entry and sim >= cfg.cosine_threshold) else "UNKNOWN",
            "det_score": round(float(det_score), 3),
            "cosine_similarity": round(float(sim), 3),
            "accepted": int(accepted),
            "latency_ms": round(latencies_ms[i], 1),
        })

    # Impostor False-Accept Rate (FAR) across 20 deterministic out-of-distribution vectors
    full_fr = FaceRecognizer(cfg=cfg, auto_load_gallery=True)
    rng = np.random.default_rng(2026)
    impostor_false_accepts = 0
    impostor_sims = []
    for k in range(20):
        v = rng.standard_normal(128).astype(np.float32)
        v /= np.linalg.norm(v)
        m_entry, sim = full_fr.match_embedding(v)
        impostor_sims.append(float(sim))
        fa = bool(m_entry is not None and sim >= cfg.cosine_threshold)
        impostor_false_accepts += int(fa)
        rows.append({
            "probe_type": "impostor_probe",
            "file": f"synthetic_impostor_{k + 1:02d}",
            "expected_identity": "UNKNOWN",
            "predicted_identity": m_entry["name"] if fa else "UNKNOWN",
            "det_score": 1.0,
            "cosine_similarity": round(float(sim), 3),
            "accepted": int(fa),
            "latency_ms": 0.0,
        })

    tar_pct = (loocv_hits / max(len(extracted), 1)) * 100.0
    far_pct = (impostor_false_accepts / 20.0) * 100.0
    mean_sim = float(np.mean([r["cosine_similarity"] for r in rows if r["probe_type"] == "enrolled_loocv"])) if extracted else 0.0
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    print(
        f"      -> Enrolled LOOCV Accuracy: {loocv_hits}/{len(extracted)} ({tar_pct:.1f}%) "
        f"| Mean Cosine Sim: {mean_sim:.3f}"
    )
    print(
        f"      -> Impostor False-Accept Rate: {impostor_false_accepts}/20 ({far_pct:.1f}%) "
        f"| Max Impostor Sim: {max(impostor_sims):.3f}"
    )
    print(f"      -> YuNet + SFace Mean Latency: {mean_ms:.1f} ms (p95: {p95_ms:.1f} ms)")

    summary = {
        "enrolled_images": len(extracted),
        "loocv_hits": loocv_hits,
        "loocv_accuracy_pct": round(tar_pct, 2),
        "mean_enrolled_similarity": round(mean_sim, 3),
        "impostor_probes": 20,
        "impostor_false_accepts": impostor_false_accepts,
        "impostor_far_pct": round(far_pct, 2),
        "max_impostor_similarity": round(float(max(impostor_sims)), 3),
        "mean_latency_ms": round(mean_ms, 1),
        "p95_latency_ms": round(p95_ms, 1),
    }
    return rows, summary


def run_live_webcam_check(cfg: FaceRecognitionConfig):
    ans = input("\n[2/2] Run 8s live webcam crew-recognition check now? [Enter = Yes, s = Skip]: ").strip().lower()
    if ans == "s":
        return None

    live_cfg = FaceRecognitionConfig.from_config()
    live_cfg.check_interval = 0.0
    fr = FaceRecognizer(cfg=live_cfg, auto_load_gallery=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
    if not cap.isOpened():
        print("WARNING: Could not open webcam; skipping live check.")
        return None

    frames_checked = 0
    known_frames = 0
    unknown_frames = 0
    sims = []
    latencies = []
    start = time.monotonic()

    try:
        while (time.monotonic() - start) < 8.0:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            res = fr.update(frame, now=time.monotonic(), people=[{"id": 1, "bbox": [0, 0, w, h]}])
            frames_checked += 1
            latencies.append(res.inference_ms)
            if res.known_count > 0:
                known_frames += 1
                for m in res.matches:
                    if m.status == STATUS_KNOWN:
                        sims.append(m.similarity)
            if res.unknown_count > 0:
                unknown_frames += 1

            vis = draw_face_overlay(frame.copy(), res)
            cv2.imshow("AeroGuard AI - Live Crew Verification (8s)", vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    live_summary = {
        "frames_checked": frames_checked,
        "known_crew_frames": known_frames,
        "unknown_frames": unknown_frames,
        "mean_live_similarity": round(float(np.mean(sims)), 3) if sims else 0.0,
        "mean_live_latency_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
    }
    print("\n=== Live Webcam Crew Verification Summary ===")
    print(f"Frames evaluated:    {frames_checked}")
    print(f"Verified crew frames:{known_frames}/{frames_checked} (mean similarity: {live_summary['mean_live_similarity']:.3f})")
    print(f"Mean live latency:   {live_summary['mean_live_latency_ms']:.1f} ms")
    return live_summary


def main():
    cfg = FaceRecognitionConfig.from_config()
    rows, offline_summary = run_loocv_and_impostor_benchmark(cfg)
    live_summary = run_live_webcam_check(cfg)

    logs_dir = Path(getattr(config, "LOGS_DIR", Path("logs")))
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = logs_dir / f"face_eval_{run_id}.csv"
    json_path = logs_dir / f"face_eval_{run_id}.json"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "run_id": run_id,
        "cosine_threshold": cfg.cosine_threshold,
        "det_score_threshold": cfg.det_score_threshold,
        "offline_benchmark": offline_summary,
        "live_webcam_check": live_summary,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
