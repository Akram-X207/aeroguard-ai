"""
Multi-dataset & cockpit-noise SNR evaluation for modules/audio_detection.py.

Benchmarks YAMNet acoustic distress rules against:
  1. Positive Distress (FSD50K Screaming + Crying_and_sobbing, ESC-50 crying_baby)
  2. Hard Non-Distress Negatives (laughter, coughing, sneezing, snoring, siren, alarm, speech)
  3. Real Aircraft Noise (AeroSonicDB Piston, Turboprop, Turbofan)
  4. Cockpit-Noise SNR Sweep (Distress mixed with AeroSonicDB aircraft noise at +10 dB, +5 dB, 0 dB)

Run: python eval_audio_datasets.py
"""
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import librosa
import numpy as np
import pandas as pd

import config
from modules.audio_detection import AudioDetector

SR = 16000
MAX_CLIP_SECONDS = 5.0
RNG = np.random.default_rng(42)


def load_clip(path: Path, max_seconds: float = MAX_CLIP_SECONDS) -> np.ndarray:
    audio, _ = librosa.load(str(path), sr=SR, mono=True, duration=max_seconds)
    return np.asarray(audio, dtype=np.float32)


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix target distress signal with background aircraft noise at a target SNR (dB)."""
    if len(noise) < len(signal):
        reps = int(np.ceil(len(signal) / max(len(noise), 1)))
        noise = np.tile(noise, reps)
    start = int(RNG.integers(0, max(1, len(noise) - len(signal) + 1)))
    noise_seg = noise[start: start + len(signal)].astype(np.float32)

    sig_rms = float(np.sqrt(np.mean(signal ** 2))) + 1e-8
    noise_rms = float(np.sqrt(np.mean(noise_seg ** 2))) + 1e-8
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise_seg * (target_noise_rms / noise_rms)

    mixed = signal + scaled_noise
    peak = float(np.max(np.abs(mixed))) if mixed.size else 1.0
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def collect_samples():
    base = Path(config.BASE_DIR) / "datasets" / "raw"

    # --- 1) FSD50K eval set ---
    fsd_csv = base / "FSD50K" / "FSD50K.ground_truth" / "eval.csv"
    fsd_dir = base / "FSD50K" / "FSD50K.eval_audio"
    fsd_df = pd.read_csv(fsd_csv)

    pos_samples = []
    hard_neg_samples = []

    def labels_set(val):
        return {tok.strip() for tok in str(val).split(",") if tok.strip()}

    # Positive FSD50K: Screaming or Crying_and_sobbing (excluding Laughter/Giggle overlap)
    fsd_scream = []
    fsd_cry = []
    for _, row in fsd_df.iterrows():
        lset = labels_set(row["labels"])
        if {"Laughter", "Giggle", "Chuckle_chortle"} & lset:
            continue
        wav = fsd_dir / f"{row['fname']}.wav"
        if not wav.exists():
            continue
        if "Screaming" in lset and len(fsd_scream) < 20:
            fsd_scream.append(("FSD50K:Screaming", "POSITIVE", wav))
        elif "Crying_and_sobbing" in lset and len(fsd_cry) < 15:
            fsd_cry.append(("FSD50K:Crying", "POSITIVE", wav))
        if len(fsd_scream) >= 20 and len(fsd_cry) >= 15:
            break
    pos_samples.extend(fsd_scream)
    pos_samples.extend(fsd_cry)

    # Hard-negative FSD50K: Laughter, Cough, Sneeze, Siren, Alarm, Speech
    neg_targets = [
        ("FSD50K:Laughter", {"Laughter"}, 8),
        ("FSD50K:Cough", {"Cough"}, 6),
        ("FSD50K:Siren_Alarm", {"Siren", "Alarm"}, 8),
        ("FSD50K:Speech", {"Speech"}, 8),
    ]
    for tag, target_labels, limit in neg_targets:
        picked = 0
        for _, row in fsd_df.iterrows():
            lset = labels_set(row["labels"])
            if {"Screaming", "Crying_and_sobbing", "Groan", "Whimper"} & lset:
                continue
            if target_labels & lset:
                wav = fsd_dir / f"{row['fname']}.wav"
                if wav.exists():
                    hard_neg_samples.append((tag, "HARD_NEG", wav))
                    picked += 1
                    if picked >= limit:
                        break

    # --- 2) ESC-50 ---
    esc_csv = base / "ESC-50" / "ESC-50-master" / "meta" / "esc50.csv"
    esc_dir = base / "ESC-50" / "ESC-50-master" / "audio"
    esc_df = pd.read_csv(esc_csv)

    esc_cry = esc_df[esc_df["category"] == "crying_baby"].head(15)
    for _, row in esc_cry.iterrows():
        wav = esc_dir / row["filename"]
        if wav.exists():
            pos_samples.append(("ESC50:crying_baby", "POSITIVE", wav))

    for cat, limit in [("laughing", 5), ("coughing", 5), ("sneezing", 5), ("snoring", 5), ("siren", 5), ("clock_alarm", 5)]:
        sub = esc_df[esc_df["category"] == cat].head(limit)
        for _, row in sub.iterrows():
            wav = esc_dir / row["filename"]
            if wav.exists():
                hard_neg_samples.append((f"ESC50:{cat}", "HARD_NEG", wav))

    # --- 3) AeroSonicDB (real aircraft recordings: class == 1) ---
    aero_csv = base / "AeroSonicDB" / "sample_meta.csv"
    aero_root = base / "AeroSonicDB" / "audio"
    aero_df = pd.read_csv(aero_csv)
    aero_active = aero_df[aero_df["class"] == 1]

    aircraft_samples = []
    for eng in ("Piston", "Turboprop", "Turbofan"):
        sub = aero_active[aero_active["engtype"] == eng].head(10)
        for _, row in sub.iterrows():
            cand = aero_root / "audio" / str(row["fold"]) / str(row["filename"])
            if not cand.exists():
                matches = list(aero_root.rglob(str(row["filename"])))
                cand = matches[0] if matches else cand
            if cand.exists():
                aircraft_samples.append((f"AeroSonicDB:{eng}", "AIRCRAFT", cand))

    return pos_samples, hard_neg_samples, aircraft_samples


def main():
    t_init = time.perf_counter()
    detector = AudioDetector()
    # Isolate pure acoustic YAMNet evaluation (speech keywords evaluated separately in eval_speech_keywords.py)
    detector.speech_detector = None
    init_s = time.perf_counter() - t_init

    pos_samples, hard_neg_samples, aircraft_samples = collect_samples()
    all_clean = pos_samples + hard_neg_samples + aircraft_samples
    print(
        f"\nLoaded benchmark sets: {len(pos_samples)} positive distress, "
        f"{len(hard_neg_samples)} hard negatives, {len(aircraft_samples)} AeroSonicDB aircraft clips."
    )

    rows = []
    latencies = []

    def eval_one(subset: str, group: str, label_name: str, audio: np.ndarray, expected: bool):
        t0 = time.perf_counter()
        res = detector.analyze_audio(audio, sample_rate=SR)
        ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(ms)
        pred = bool(res.get("distress_detected", False))
        rows.append({
            "subset": subset,
            "group": group,
            "clip": label_name,
            "expected": int(expected),
            "predicted": int(pred),
            "correct": int(pred == expected),
            "distress_type": res.get("distress_type") or "",
            "confidence": round(float(res.get("confidence", 0.0)), 3),
            "temporal_confirmation": int(bool(res.get("temporal_confirmation", False))),
            "latency_ms": round(ms, 1),
        })
        return pred

    print("\n[1/2] Running Clean Multi-Dataset Evaluation (FSD50K + ESC-50 + AeroSonicDB)...")
    for subset, group, path in all_clean:
        wav = load_clip(path)
        if wav.size == 0:
            continue
        eval_one(subset, group, path.name, wav, expected=(group == "POSITIVE"))

    # --- 2) Cockpit-Noise SNR Sweep using real AeroSonicDB aircraft recordings ---
    print("[2/2] Running AeroSonicDB Cockpit-Noise SNR Sweep (+10 dB, +5 dB, 0 dB)...")
    noise_pool = [load_clip(p) for _, _, p in aircraft_samples[:12]]
    noise_pool = [n for n in noise_pool if n.size >= SR]
    snr_pos = pos_samples[:25]

    snr_summary = {}
    for snr_db in (10.0, 5.0, 0.0):
        hits = 0
        total = 0
        for idx, (subset, _, path) in enumerate(snr_pos):
            sig = load_clip(path)
            if sig.size < SR or not noise_pool:
                continue
            noise = noise_pool[idx % len(noise_pool)]
            mixed = mix_at_snr(sig, noise, snr_db=snr_db)
            pred = eval_one(f"SNR_{int(snr_db)}dB", "SNR_MIX", f"{path.name}@{int(snr_db)}dB", mixed, expected=True)
            hits += int(pred)
            total += 1
        recall_pct = (hits / total * 100.0) if total else 0.0
        snr_summary[f"{int(snr_db)}dB"] = {
            "clips": total,
            "detected": hits,
            "recall_pct": round(recall_pct, 2),
        }

    df_res = pd.DataFrame(rows)
    clean_df = df_res[df_res["group"] != "SNR_MIX"]

    pos_df = clean_df[clean_df["group"] == "POSITIVE"]
    neg_df = clean_df[clean_df["group"] == "HARD_NEG"]
    air_df = clean_df[clean_df["group"] == "AIRCRAFT"]

    tp = int(pos_df["predicted"].sum())
    fn = int(len(pos_df) - tp)
    fp_neg = int(neg_df["predicted"].sum())
    fp_air = int(air_df["predicted"].sum())
    fp_total = fp_neg + fp_air
    tn_total = int((len(neg_df) - fp_neg) + (len(air_df) - fp_air))

    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp_total, 1)
    f1 = (2 * precision * recall / max(precision + recall, 1e-8))
    fpr_neg = fp_neg / max(len(neg_df), 1)
    fpr_air = fp_air / max(len(air_df), 1)

    print("\n=== Audio Distress Multi-Dataset Evaluation Summary ===")
    print(f"YAMNet Init Time:         {init_s:.2f} s")
    print(f"Mean Clip Inference:      {np.mean(latencies):.1f} ms (p95: {np.percentile(latencies, 95):.1f} ms)")
    print("-" * 78)
    print(f"Positive Distress Recall (FSD50K + ESC-50): {tp}/{len(pos_df)} ({recall * 100:.1f}%)")
    print(f"Hard-Negative False Positives:              {fp_neg}/{len(neg_df)} ({fpr_neg * 100:.1f}%)")
    print(f"AeroSonicDB Aircraft False Positives:       {fp_air}/{len(air_df)} ({fpr_air * 100:.1f}%)")
    print(f"Overall Precision / Recall / F1:            {precision * 100:.1f}% / {recall * 100:.1f}% / {f1:.3f}")
    print("-" * 78)
    print("Breakdown by Subset:")
    for subset, grp in clean_df.groupby("subset"):
        det_cnt = int(grp["predicted"].sum())
        tot_cnt = len(grp)
        print(f"  {subset:<22}: {det_cnt:2d}/{tot_cnt:2d} ({det_cnt / tot_cnt * 100:5.1f}%)")
    print("-" * 78)
    print("AeroSonicDB Cockpit-Noise SNR Robustness (Distress + Aircraft Noise):")
    for snr_label, s in snr_summary.items():
        print(f"  SNR {snr_label:<6}: {s['detected']:2d}/{s['clips']:2d} detected ({s['recall_pct']:5.1f}% recall)")

    logs_dir = Path(getattr(config, "LOGS_DIR", Path("logs")))
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_out = logs_dir / f"audio_distress_eval_{run_id}.csv"
    json_out = logs_dir / f"audio_distress_eval_{run_id}.json"

    df_res.to_csv(csv_out, index=False)
    report = {
        "run_id": run_id,
        "yamnet_init_seconds": round(init_s, 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
        "clean_metrics": {
            "positive_clips": int(len(pos_df)),
            "true_positives": tp,
            "recall_pct": round(recall * 100.0, 2),
            "hard_neg_clips": int(len(neg_df)),
            "hard_neg_fp": fp_neg,
            "hard_neg_fpr_pct": round(fpr_neg * 100.0, 2),
            "aircraft_clips": int(len(air_df)),
            "aircraft_fp": fp_air,
            "aircraft_fpr_pct": round(fpr_air * 100.0, 2),
            "precision_pct": round(precision * 100.0, 2),
            "f1_score": round(f1, 4),
        },
        "snr_robustness": snr_summary,
    }
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("-" * 78)
    print(f"Saved CSV:  {csv_out}")
    print(f"Saved JSON: {json_out}")


if __name__ == "__main__":
    main()
