
import csv
from pathlib import Path

import librosa
import numpy as np

from modules.audio_detection import AudioDetector


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_DIR = Path("test_audio")
OUTPUT_DIR = DATASET_DIR / "evaluation_results"

SUPPORTED_FORMATS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a"
}

THRESHOLDS = [0.20, 0.25, 0.30]

CATEGORY_NAMES = [
    "crying",
    "whimpering",
    "wailing",
    "screaming",
    "laughter",
    "snoring",
    "coughing",
    "groaning"
]


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def calculate_rms(audio):
    return float(np.sqrt(np.mean(np.square(audio))))


def get_category(file_path):
    """
    Get the dataset category from the parent folder.
    Do not guess the category from the filename.
    """

    categories = {
        "aircraft",
        "distress",
        "normal",
        "mixed"
    }

    for parent in file_path.parents:
        if parent.name.lower() in categories:
            return parent.name.lower()

        if parent == DATASET_DIR:
            break

    return "unlabelled"


def get_audio_files():
    files = []

    for file_path in DATASET_DIR.rglob("*"):

        if not file_path.is_file():
            continue

        if OUTPUT_DIR in file_path.parents:
            continue

        if file_path.suffix.lower() in SUPPORTED_FORMATS:
            files.append(file_path)

    return sorted(files)


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("\n========== AUDIO DATASET EVALUATION ==========\n")

    if not DATASET_DIR.exists():
        print("ERROR: test_audio folder not found.")
        return

    audio_files = get_audio_files()

    if not audio_files:
        print("No supported audio recordings found.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Audio files found: {len(audio_files)}")

    # Initialize detector only once.
    detector = AudioDetector()

    window_results = []
    recording_summaries = []

    successful_files = 0
    failed_files = 0

    for file_number, file_path in enumerate(audio_files, start=1):

        print("\n------------------------------------------")
        print(f"File {file_number}/{len(audio_files)}")
        print(f"Name: {file_path.name}")

        category = get_category(file_path)

        print(f"Category: {category}")

        try:

            # Load original audio without changing sample rate.
            audio, original_sample_rate = librosa.load(
                str(file_path),
                sr=None,
                mono=True
            )

            if len(audio) == 0:
                raise ValueError("Audio file is empty.")

            original_duration = len(audio) / original_sample_rate

            # Convert audio to 16 kHz.
            audio = detector.prepare_audio(
                audio,
                sample_rate=original_sample_rate
            )

            audio = np.asarray(audio, dtype=np.float32)

            if len(audio) == 0:
                raise ValueError("Audio became empty after preprocessing.")

            processed_duration = len(audio) / detector.SAMPLE_RATE

            # Generate overlapping one-second windows.
            windows = detector.generate_audio_windows(audio)

            print(f"Original sample rate: {original_sample_rate}")
            print(f"Processed sample rate: {detector.SAMPLE_RATE}")
            print(f"Duration: {processed_duration:.2f} seconds")
            print(f"Windows: {len(windows)}")

            distress_scores = []
            screaming_scores = []

            # Reset category scores for every recording.
            category_scores = {
                name: [] for name in CATEGORY_NAMES
            }

            for index, window in enumerate(windows):

                result = detector.classify_sound_detailed(
                    window,
                    verbose=False
                )

                distress_score = float(
                    result.get("distress_confidence", 0.0)
                )

                screaming_score = float(
                    result.get("screaming_confidence", 0.0)
                )

                best_class = result.get(
                    "best_class",
                    "Unknown"
                )

                best_confidence = float(
                    result.get("best_confidence", 0.0)
                )

                distress_class = result.get(
                    "distress_class",
                    "None"
                )

                # Retrieve individual category scores.
                individual_scores = result.get(
                    "class_scores",
                    {}
                )

                for name in CATEGORY_NAMES:
                    score = float(
                        individual_scores.get(name, 0.0)
                    )

                    category_scores[name].append(score)

                window_rms = calculate_rms(window)

                # One-second windows with half-second overlap.
                start_time = index * detector.HOP_SECONDS
                end_time = start_time + detector.WINDOW_SECONDS

                distress_scores.append(distress_score)
                screaming_scores.append(screaming_score)

                row = {
                    "file": file_path.name,
                    "path": str(file_path),
                    "category": category,
                    "window_number": index + 1,
                    "start_seconds": round(start_time, 2),
                    "end_seconds": round(end_time, 2),
                    "rms": round(window_rms, 6),
                    "best_class": best_class,
                    "best_confidence": round(best_confidence, 6),
                    "distress_class": distress_class,
                    "distress_confidence": round(distress_score, 6),
                    "screaming_confidence": round(screaming_score, 6),

                    "crying_confidence": round(
                        individual_scores.get("crying", 0.0), 6
                    ),
                    "whimpering_confidence": round(
                        individual_scores.get("whimpering", 0.0), 6
                    ),
                    "wailing_confidence": round(
                        individual_scores.get("wailing", 0.0), 6
                    ),
                    "screaming_class_confidence": round(
                        individual_scores.get("screaming", 0.0), 6
                    ),
                    "laughter_confidence": round(
                        individual_scores.get("laughter", 0.0), 6
                    ),
                    "snoring_confidence": round(
                        individual_scores.get("snoring", 0.0), 6
                    ),
                    "coughing_confidence": round(
                        individual_scores.get("coughing", 0.0), 6
                    ),
                    "groaning_confidence": round(
                        individual_scores.get("groaning", 0.0), 6
                    ),

                    "above_020": distress_score >= 0.20,
                    "above_025": distress_score >= 0.25,
                    "above_030": distress_score >= 0.30
                }

                window_results.append(row)

                print(
                    f"Window {index + 1:03d} | "
                    f"RMS={window_rms:.4f} | "
                    f"Best={best_class} ({best_confidence:.3f}) | "
                    f"Distress={distress_score:.3f} | "
                    f"Screaming={screaming_score:.3f}"
                )

            # --------------------------------------
            # RECORDING SUMMARY
            # --------------------------------------

            max_distress = max(distress_scores, default=0.0)
            max_screaming = max(screaming_scores, default=0.0)

            average_distress = (
                float(np.mean(distress_scores))
                if distress_scores else 0.0
            )

            average_screaming = (
                float(np.mean(screaming_scores))
                if screaming_scores else 0.0
            )

            summary = {
                "file": file_path.name,
                "path": str(file_path),
                "category": category,
                "original_sample_rate": original_sample_rate,
                "duration_seconds": round(original_duration, 2),
                "window_count": len(windows),

                "max_distress": round(max_distress, 6),
                "average_distress": round(average_distress, 6),
                "max_screaming": round(max_screaming, 6),
                "average_screaming": round(average_screaming, 6),

                "windows_above_020": sum(
                    score >= 0.20 for score in distress_scores
                ),
                "windows_above_025": sum(
                    score >= 0.25 for score in distress_scores
                ),
                "windows_above_030": sum(
                    score >= 0.30 for score in distress_scores
                ),

                # Maximum score for each category.
                **{
                    f"max_{name}": round(
                        max(category_scores[name], default=0.0),
                        6
                    )
                    for name in CATEGORY_NAMES
                },

                # Average score for each category.
                **{
                    f"average_{name}": round(
                        float(np.mean(category_scores[name]))
                        if category_scores[name] else 0.0,
                        6
                    )
                    for name in CATEGORY_NAMES
                }
            }

            recording_summaries.append(summary)

            print("\nRecording summary:")
            print(f"Maximum distress: {max_distress:.4f}")
            print(f"Maximum screaming: {max_screaming:.4f}")

            for name in CATEGORY_NAMES:
                print(
                    f"Maximum {name}: "
                    f"{summary[f'max_{name}']:.4f}"
                )

            print(
                "Windows >= 0.30:",
                summary["windows_above_030"]
            )

            successful_files += 1

        except Exception as error:

            failed_files += 1

            print(f"ERROR processing {file_path.name}: {error}")

    # --------------------------------------------------
    # EXPORT WINDOW RESULTS
    # --------------------------------------------------

    window_csv = OUTPUT_DIR / "audio_window_results.csv"

    if window_results:

        with open(
            window_csv,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=window_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(window_results)

    # --------------------------------------------------
    # EXPORT RECORDING SUMMARY
    # --------------------------------------------------

    summary_csv = OUTPUT_DIR / "audio_recording_summary.csv"

    if recording_summaries:

        with open(
            summary_csv,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=recording_summaries[0].keys()
            )

            writer.writeheader()
            writer.writerows(recording_summaries)

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\n========== EVALUATION COMPLETED ==========")

    print(f"Total files: {len(audio_files)}")
    print(f"Successful: {successful_files}")
    print(f"Failed: {failed_files}")
    print(f"Total windows: {len(window_results)}")

    print("\nReports saved:")

    print(window_csv)
    print(summary_csv)

    print("\nNOTE:")
    print("Threshold counts are evaluation statistics.")
    print("They are NOT confirmed emergency alerts.")

    print("\n===========================================")


if __name__ == "__main__":
    main()
