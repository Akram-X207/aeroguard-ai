
import csv
from pathlib import Path

import librosa
import numpy as np

from modules.audio_detection import AudioDetector


BASE_DIR = Path(__file__).resolve().parent

SUMMARY_FILE = (
    BASE_DIR / "test_audio" / "evaluation_results"
    / "audio_recording_summary.csv"
)

WINDOW_FILE = (
    BASE_DIR / "test_audio" / "evaluation_results"
    / "audio_window_results.csv"
)

METADATA_FILE = (
    BASE_DIR / "datasets" / "raw" / "ESC-50"
    / "ESC-50-master" / "meta" / "esc50.csv"
)

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 16000
TOP_COUNT = 5


def read_csv(file_path):
    with open(file_path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_metadata():
    metadata = {}

    if METADATA_FILE.exists():
        with open(METADATA_FILE, "r", newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                metadata[row["filename"]] = row.get("category", "unknown")

    return metadata


def get_actual_sound(filename, category, metadata):
    if category != "normal":
        return category

    name = Path(filename).name

    if name.startswith("ESC50_"):
        name = name[len("ESC50_"):]

    return metadata.get(name, "unknown")


def classify_window(detector, audio, class_names):
    scores, embeddings, spectrogram = detector.yamnet(audio)

    scores = scores.numpy()
    average_scores = np.mean(scores, axis=0)

    indices = np.argsort(average_scores)[-TOP_COUNT:][::-1]

    predictions = []

    for index in indices:
        predictions.append((
            class_names[int(index)],
            float(average_scores[index])
        ))

    return predictions, average_scores


def print_predictions(title, predictions):
    print(f"\n{title}")

    for rank, (label, score) in enumerate(predictions, start=1):
        print(f"{rank}. {label:<30} {score:.4f}")


def main():
    print("=" * 70)
    print("AEROGUARD AI - EXTENDED YAMNET CONFUSION DIAGNOSTIC")
    print("=" * 70)

    if not SUMMARY_FILE.exists() or not WINDOW_FILE.exists():
        print("ERROR: Evaluation CSV files not found.")
        return

    summaries = read_csv(SUMMARY_FILE)
    windows = read_csv(WINDOW_FILE)
    metadata = load_metadata()

    selected = [
        row for row in summaries
        if (
            row["category"] == "normal"
            and float(row["max_distress"]) >= 0.20
        ) or row["category"] == "distress"
    ]

    print(f"\nSelected recordings: {len(selected)}")

    print("\nLoading AudioDetector...")
    detector = AudioDetector()

    class_names = detector.class_names

    print(f"Loaded {len(class_names)} YAMNet labels.")

    for number, recording in enumerate(selected, start=1):

        filename = recording["file"]
        audio_path = BASE_DIR / Path(recording["path"])
        category = recording["category"]

        matching = [
            row for row in windows
            if row["path"] == recording["path"]
        ]

        if not matching or not audio_path.exists():
            print(f"\nSkipping: {filename}")
            continue

        highest_distress = max(
            matching,
            key=lambda row: float(row["distress_confidence"])
        )

        highest_screaming = max(
            matching,
            key=lambda row: float(row["screaming_confidence"])
        )

        print("\n" + "=" * 70)
        print(f"[{number}/{len(selected)}] {filename}")
        print(f"Category: {category}")
        print(f"Actual sound: {get_actual_sound(filename, category, metadata)}")

        try:
            audio, _ = librosa.load(
                str(audio_path),
                sr=SAMPLE_RATE,
                mono=True
            )

            all_scores = []

            # Calculate average YAMNet profile across all windows.
            for row in matching:
                start = float(row["start_seconds"])
                end = float(row["end_seconds"])

                segment = audio[
                    int(start * SAMPLE_RATE):
                    int(end * SAMPLE_RATE)
                ]

                if len(segment) == 0:
                    continue

                if len(segment) < WINDOW_SAMPLES:
                    segment = np.pad(
                        segment,
                        (0, WINDOW_SAMPLES - len(segment))
                    )

                segment = segment[:WINDOW_SAMPLES].astype(np.float32)

                scores, embeddings, spectrogram = detector.yamnet(segment)

                all_scores.append(
                    np.mean(scores.numpy(), axis=0)
                )

            if not all_scores:
                print("No valid windows.")
                continue

            average_profile = np.mean(all_scores, axis=0)

            average_indices = np.argsort(
                average_profile
            )[-TOP_COUNT:][::-1]

            average_predictions = [
                (
                    class_names[int(index)],
                    float(average_profile[index])
                )
                for index in average_indices
            ]

            # Inspect highest-distress window.
            start = float(highest_distress["start_seconds"])
            end = float(highest_distress["end_seconds"])

            segment = audio[
                int(start * SAMPLE_RATE):
                int(end * SAMPLE_RATE)
            ]

            if len(segment) < WINDOW_SAMPLES:
                segment = np.pad(
                    segment,
                    (0, WINDOW_SAMPLES - len(segment))
                )

            distress_predictions, _ = classify_window(
                detector,
                segment[:WINDOW_SAMPLES].astype(np.float32),
                class_names
            )

            print(
                f"\nHighest distress window: {start:.1f}-{end:.1f}s"
                f" | Score: {highest_distress['distress_confidence']}"
            )

            print_predictions(
                "Top predictions in highest-distress window:",
                distress_predictions
            )

            # Inspect highest-screaming window.
            start = float(highest_screaming["start_seconds"])
            end = float(highest_screaming["end_seconds"])

            segment = audio[
                int(start * SAMPLE_RATE):
                int(end * SAMPLE_RATE)
            ]

            if len(segment) < WINDOW_SAMPLES:
                segment = np.pad(
                    segment,
                    (0, WINDOW_SAMPLES - len(segment))
                )

            screaming_predictions, _ = classify_window(
                detector,
                segment[:WINDOW_SAMPLES].astype(np.float32),
                class_names
            )

            print(
                f"\nHighest screaming window: {start:.1f}-{end:.1f}s"
                f" | Score: {highest_screaming['screaming_confidence']}"
            )

            print_predictions(
                "Top predictions in highest-screaming window:",
                screaming_predictions
            )

            print_predictions(
                "Average predictions across entire recording:",
                average_predictions
            )

        except Exception as error:
            print(f"ERROR: {error}")

    print("\n" + "=" * 70)
    print("EXTENDED DIAGNOSTIC FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
