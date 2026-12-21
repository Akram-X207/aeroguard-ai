import csv
from pathlib import Path

import librosa

from modules.audio_detection import AudioDetector


DATASET_DIR = Path("test_audio")
OUTPUT_DIR = DATASET_DIR / "evaluation_results"
OUTPUT_FILE = OUTPUT_DIR / "analyze_audio_method_results.csv"

SUPPORTED_FORMATS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

CATEGORIES = {"aircraft", "distress", "normal", "mixed"}


def get_category(file_path):
    for parent in file_path.parents:
        if parent.name.lower() in CATEGORIES:
            return parent.name.lower()

        if parent == DATASET_DIR:
            break

    return "unlabelled"


def main():
    print("\n========== ANALYZE_AUDIO METHOD TEST ==========\n")

    audio_files = sorted(
        path for path in DATASET_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
        and OUTPUT_DIR not in path.parents
    )

    if not audio_files:
        print("No audio files found.")
        return

    print(f"Audio files found: {len(audio_files)}")
    print("Loading AudioDetector...")

    detector = AudioDetector()

    results = []
    successful = 0
    failed = 0

    for number, file_path in enumerate(audio_files, start=1):
        category = get_category(file_path)

        try:
            audio, original_sample_rate = librosa.load(
                str(file_path),
                sr=None,
                mono=True
            )

            if len(audio) == 0:
                raise ValueError("Audio file is empty.")

            # analyze_audio performs its own preprocessing.
            result = detector.analyze_audio(
                audio,
                sample_rate=original_sample_rate
            )

            results.append({
                "file": file_path.name,
                "path": str(file_path),
                "category": category,
                "distress_detected": result.get("distress_detected", False),
                "distress_type": result.get("distress_type"),
                "confidence": result.get("confidence", 0.0),
                "screaming_detected": result.get("screaming_detected", False),
                "help_keyword_detected": result.get("help_keyword_detected", False),
                "crying_windows": result.get("crying_windows", 0),
                "screaming_windows": result.get("screaming_windows", 0),
                "window_count": result.get("window_count", 0),
                "audio_level": result.get("audio_level", 0.0),
            })

            successful += 1

            if number % 25 == 0 or number == len(audio_files):
                print(f"Processed {number}/{len(audio_files)}")

        except Exception as error:
            failed += 1
            print(f"FAILED: {file_path.name}: {error}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if results:
        with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )
            writer.writeheader()
            writer.writerows(results)

    print("\n========== CATEGORY SUMMARY ==========")
    print(f"{'Category':<15}{'Files':>10}{'Detected':>12}{'Not detected':>16}")

    for category in ["aircraft", "normal", "distress", "mixed", "unlabelled"]:
        group = [r for r in results if r["category"] == category]

        if not group:
            continue

        detected = sum(bool(r["distress_detected"]) for r in group)
        not_detected = len(group) - detected

        print(
            f"{category:<15}{len(group):>10}"
            f"{detected:>12}{not_detected:>16}"
        )

    print("\n========== DETECTED RECORDINGS ==========")

    detected_results = [
        r for r in results if r["distress_detected"]
    ]

    if detected_results:
        for r in detected_results:
            print(
                f"{r['file']} | Category={r['category']} | "
                f"Type={r['distress_type']} | "
                f"Confidence={r['confidence']}"
            )
    else:
        print("No distress recordings detected.")

    print("\n========== TEST COMPLETED ==========")
    print(f"Total files: {len(audio_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Report: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
