
from pathlib import Path

import librosa
import numpy as np

from modules.audio_detection import AudioDetector


DATASET = Path("datasets/raw/FSD50K/FSD50K.eval_audio")

CLIPS = {
    "SIREN": ["58368", "117120", "117121"],
    "DISTRESS": ["207451", "48052", "79598"],
}


def inspect_clip(detector, clip_id, group):
    path = DATASET / f"{clip_id}.wav"

    if not path.exists():
        print(f"\nMISSING: {path}")
        return

    audio, sample_rate = librosa.load(
        str(path),
        sr=None,
        mono=True
    )

    audio = detector.prepare_audio(
        audio,
        sample_rate=sample_rate
    )

    windows = detector.generate_audio_windows(audio)

    print("\n" + "=" * 75)
    print(f"{group}: {clip_id}.wav")
    print(f"Duration: {len(audio) / detector.SAMPLE_RATE:.2f}s")
    print(f"Windows: {len(windows)}")
    print("=" * 75)

    records = []

    for index, window in enumerate(windows):
        details = detector.classify_sound_detailed(
            window,
            verbose=False
        )

        # Get the full 521-class YAMNet predictions.
        # This is an additional inference for diagnostics only.
        scores_tensor, _, _ = detector.yamnet(window)

        raw_scores = scores_tensor.numpy().mean(axis=0)

        top_indices = np.argsort(raw_scores)[-5:][::-1]

        top_predictions = [
            (
                detector.class_names[i],
                float(raw_scores[i])
            )
            for i in top_indices
        ]

        scores = details.get("class_scores", {})
        labels = details.get("class_score_labels", {})

        crying = scores.get("crying", 0.0)
        screaming = scores.get("screaming", 0.0)

        best_class = details.get("best_class")
        best_confidence = details.get("best_confidence", 0.0)

        records.append({
            "window": index,
            "crying": crying,
            "screaming": screaming,
            "best_class": best_class,
            "best_confidence": best_confidence,
            "scores": scores,
            "labels": labels,
            "top_predictions": top_predictions,
        })

    print("\nMaximum scores across windows:")

    for category in [
        "crying",
        "whimpering",
        "wailing",
        "screaming",
        "groaning",
        "laughter",
        "snoring",
        "coughing",
    ]:
        maximum = max(
            (r["scores"].get(category, 0.0) for r in records),
            default=0.0
        )

        print(f"  {category:12}: {maximum:.3f}")

    print("\nMost relevant windows:")

    relevant = [
        r for r in records
        if (
            r["crying"] >= 0.08
            or r["screaming"] >= 0.08
            or any(
                word in str(r["best_class"]).lower()
                for word in ["siren", "alarm", "cry", "scream"]
            )
        )
    ]

    relevant.sort(
        key=lambda r: max(r["crying"], r["screaming"]),
        reverse=True
    )

    if not relevant:
        print("  No windows crossed the diagnostic display threshold.")

    for r in relevant[:12]:
        print(
            f"\n  Window {r['window']:02d} "
            f"(time {r['window'] * 0.5:.1f}s)"
        )

        print(
            f"    Best YAMNet class: "
            f"{r['best_class']} ({r['best_confidence']:.3f})"
        )

        print(
            f"    Crying: {r['crying']:.3f} | "
            f"Screaming: {r['screaming']:.3f}"
        )

        for category in [
            "crying",
            "whimpering",
            "wailing",
            "screaming",
            "groaning",
            "laughter",
            "snoring",
            "coughing",
        ]:
            score = r["scores"].get(category, 0.0)
            label = r["labels"].get(category)

            if score >= 0.05:
                print(
                    f"    {category}: {score:.3f} "
                    f"({label})"
                )

        print("    Top 5 YAMNet predictions:")

        for label, score in r["top_predictions"]:
            print(f"      {label}: {score:.3f}")


def main():
    print("AEROGUARD AI - FSD50K WINDOW DIAGNOSTICS")

    detector = AudioDetector()

    for group, clip_ids in CLIPS.items():
        for clip_id in clip_ids:
            inspect_clip(detector, clip_id, group)

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
