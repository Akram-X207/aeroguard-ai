"""
Real Vosk evaluation for modules/speech_recognition.py (matches AudioDetector 3s sliding windows).
Run: python eval_speech_keywords.py
"""
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import librosa
import numpy as np

import config
from modules.speech_recognition import SpeechKeywordConfig, SpeechKeywordDetector


def run_wav_sweep(detector: SpeechKeywordDetector, max_files: int = 25):
    normal_dir = Path(config.BASE_DIR) / "test_audio" / "normal"
    wavs = sorted(normal_dir.glob("*.wav"))[:max_files] if normal_dir.exists() else []
    if not wavs:
        return [], {}

    print(f"\n[1/2] OFFLINE NORMAL-AUDIO FALSE-POSITIVE SWEEP ({len(wavs)} WAV clips)...")
    rows, latencies, fps = [], [], 0
    for wav_path in wavs:
        audio, sr = librosa.load(str(wav_path), sr=detector.cfg.sample_rate, mono=True)
        t0 = time.perf_counter()
        res = detector.analyze_window(audio, sample_rate=sr)
        ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(ms)
        if res.detected:
            fps += 1
        rows.append({
            "file": wav_path.name,
            "duration_s": round(len(audio) / float(sr), 2),
            "detected": int(res.detected),
            "matched_keywords": ";".join(res.matched_keywords),
            "transcript": res.transcript,
            "confidence": round(res.confidence, 3),
            "latency_ms": round(ms, 1),
        })

    fp_rate = (fps / len(wavs)) * 100.0
    summary = {
        "clips_tested": len(wavs),
        "false_positives": fps,
        "false_positive_rate_pct": round(fp_rate, 2),
        "avg_latency_ms": round(float(np.mean(latencies)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
    }
    print(
        f"      -> Clips: {len(wavs)} | False Positives: {fps} ({fp_rate:.1f}%) "
        f"| Mean Latency: {summary['avg_latency_ms']} ms (p95: {summary['p95_latency_ms']} ms)"
    )
    return rows, summary


def run_live_mic_test(detector: SpeechKeywordDetector):
    ans = input("\n[2/2] Run 20s live microphone test now? [Enter = Yes, s = Skip]: ").strip().lower()
    if ans == "s":
        return None

    import sounddevice as sd

    sr = detector.cfg.sample_rate
    hop = int(sr * 1.0)      # 1.0 s hop (matches AudioDetector)
    win_len = int(sr * 3.0)  # 3.0 s window (matches AudioDetector)

    def record_sliding(title: str, duration_s: float):
        print(f"\n--- {title} ({int(duration_s)}s) ---")
        buf = np.empty(0, dtype=np.float32)
        seen_events = set()
        hits = []
        start = time.monotonic()

        with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=hop) as stream:
            while time.monotonic() - start < duration_s:
                data, _ = stream.read(hop)
                buf = np.concatenate((buf, data[:, 0]))
                if len(buf) > win_len:
                    buf = buf[-win_len:]
                if len(buf) < int(sr * 2.0):
                    continue

                now = time.monotonic()
                res = detector.analyze_window(buf, sample_rate=sr, now=now)
                if res.transcript:
                    print(f"  [{now - start:4.1f}s] transcript='{res.transcript}' | detected={res.detected}")
                if res.detected:
                    ev_key = (tuple(res.matched_keywords), res.transcript)
                    if ev_key not in seen_events:
                        seen_events.add(ev_key)
                        hits.append({
                            "elapsed_s": round(now - start, 2),
                            "keywords": list(res.matched_keywords),
                            "transcript": res.transcript,
                            "confidence": round(res.confidence, 3),
                        })
                        print(
                            f"  >>> [TRIGGER @ {now - start:4.1f}s] kw={res.matched_keywords} "
                            f"conf={res.confidence:.2f} text='{res.transcript}'"
                        )
        return {"hits": hits}

    input("Phase A (NEGATIVE - 10s): Press Enter, then say 'this is not an emergency, just testing the help desk'...")
    neg = record_sliding("NEGATIVE / IGNORE PHRASES", 10.0)

    input("\nPhase B (POSITIVE - 12s): Press Enter, then say 'help me' (wait 3s), 'mayday' (wait 3s), 'emergency'...")
    pos = record_sliding("POSITIVE DISTRESS KEYWORDS", 12.0)

    print("\n=== Live Mic Speech Summary ===")
    print(f"Negative phase false triggers: {len(neg['hits'])} (expected 0)")
    print(f"Positive phase triggers:       {len(pos['hits'])} (expected >= 2)")
    return {"negative": neg, "positive": pos}


def main():
    cfg = SpeechKeywordConfig.from_config()
    detector = SpeechKeywordDetector(cfg=cfg)
    print(f"Loading Vosk model from: {cfg.model_path}")
    t0 = time.perf_counter()
    detector.load_model()
    load_s = time.perf_counter() - t0
    print(f"Model loaded in {load_s:.2f}s")

    wav_rows, wav_summary = run_wav_sweep(detector, max_files=25)
    live_summary = run_live_mic_test(detector)

    logs_dir = Path(getattr(config, "LOGS_DIR", Path("logs")))
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = logs_dir / f"speech_eval_{run_id}.csv"
    json_path = logs_dir / f"speech_eval_{run_id}.json"

    if wav_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(wav_rows[0].keys()))
            writer.writeheader()
            writer.writerows(wav_rows)

    report = {
        "run_id": run_id,
        "model_path": cfg.model_path,
        "model_load_seconds": round(load_s, 2),
        "wav_normal_sweep": wav_summary,
        "live_mic_test": live_summary,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved JSON: {json_path}")


if __name__ == "__main__":
    main()
