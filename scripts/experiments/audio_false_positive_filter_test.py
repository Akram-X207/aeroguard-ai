
import csv
from pathlib import Path

import numpy as np
import librosa

from modules.audio_detection import AudioDetector


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "test_audio"
OUTPUT_DIR = AUDIO_DIR / "evaluation_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_CSV = OUTPUT_DIR / "audio_class_profile_windows.csv"
SUMMARY_CSV = OUTPUT_DIR / "audio_class_profile_summary.csv"

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a"
}

DISTRESS_TERMS = (
    "screaming",
    "scream",
    "crying",
    "sobbing",
    "yelling",
    "yell",
    "shouting",
    "shout"
)

CLASS_GROUPS = {
    "screaming": ("screaming", "scream"),
    "groaning": ("groan", "grunting", "grunt"),
    "wailing": ("wail", "moan"),
    "crying": ("crying", "sobbing"),
    "whimpering": ("whimper",),
    "gasping": ("gasp",),
    "breathing": ("breathing",),
    "snoring": ("snoring", "snore"),
    "snorting": ("snort",),
    "laughter": (
        "laughter", "laughing", "giggle",
        "chuckle", "snicker", "belly laugh"
    ),
    "sneezing": ("sneeze",),
    "coughing": ("cough",),
    "speech": ("speech", "conversation"),
    "silence": ("silence",)
}

DISTRESS_THRESHOLD = 0.20
HOP_SECONDS = 0.5


# --------------------------------------------------
# CATEGORY DETECTION
# --------------------------------------------------

def get_category(path):

    relative = path.relative_to(AUDIO_DIR)

    if len(relative.parts) > 1:

        folder = relative.parts[0].lower()

        if folder in {
            "aircraft", "normal", "distress", "mixed"
        }:
            return folder

    name = path.name.lower()

    if "aircraft" in name:
        return "aircraft"

    if "crying" in name or "scream" in name:
        return "distress"

    return "unknown"


# --------------------------------------------------
# CLASS SCORE HELPERS
# --------------------------------------------------

def get_group_scores(class_names, scores):

    result = {}

    for group_name, terms in CLASS_GROUPS.items():

        matching_indices = [
            i for i, label in enumerate(class_names)
            if any(term in label.lower() for term in terms)
        ]

        if matching_indices:

            result[group_name] = float(
                np.max(scores[matching_indices])
            )

        else:
            result[group_name] = 0.0

    return result


def get_distress_score(class_names, scores):

    matching_indices = [
        i for i, label in enumerate(class_names)
        if any(
            term in label.lower()
            for term in DISTRESS_TERMS
        )
    ]

    if not matching_indices:
        return 0.0

    return float(np.max(scores[matching_indices]))


def longest_consecutive_run(values):

    longest = 0
    current = 0

    for value in values:

        if value:
            current += 1
            longest = max(longest, current)

        else:
            current = 0

    return longest


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("AEROGUARD AI - AUDIO FALSE POSITIVE ANALYSIS")
    print("=" * 65)

    if not AUDIO_DIR.exists():
        print("ERROR: test_audio folder not found.")
        return

    print("\nInitializing AudioDetector...")

    detector = AudioDetector()

    class_names = detector.class_names

    audio_files = sorted(
        path for path in AUDIO_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in AUDIO_EXTENSIONS
        and OUTPUT_DIR not in path.parents
    )

    print(f"\nAudio files found: {len(audio_files)}")

    if not audio_files:
        print("No audio recordings found.")
        return

    window_rows = []
    summary_rows = []

    successful = 0
    failed = 0

    for file_number, path in enumerate(audio_files, start=1):

        print(
            f"\n[{file_number}/{len(audio_files)}] "
            f"Processing: {path.name}"
        )

        try:

            audio, sample_rate = librosa.load(
                str(path),
                sr=None,
                mono=True
            )

            audio = detector.prepare_audio(
                audio,
                sample_rate
            )

            windows = detector.generate_audio_windows(audio)

            if not windows:
                print("Skipped: no usable audio windows.")
                failed += 1
                continue

            category = get_category(path)

            recording_profiles = []
            distress_values = []
            screaming_values = []
            window_distress_flags = []

            for window_number, window in enumerate(windows):

                scores, embeddings, spectrogram = (
                    detector.yamnet(window)
                )

                average_scores = np.mean(
                    scores.numpy(),
                    axis=0
                )

                average_scores = np.asarray(
                    average_scores,
                    dtype=np.float32
                )

                best_index = int(
                    np.argmax(average_scores)
                )

                best_class = class_names[best_index]

                best_confidence = float(
                    average_scores[best_index]
                )

                distress_score = get_distress_score(
                    class_names,
                    average_scores
                )

                groups = get_group_scores(
                    class_names,
                    average_scores
                )

                screaming_score = groups["screaming"]

                start_seconds = (
                    window_number * HOP_SECONDS
                )

                end_seconds = start_seconds + 1.0

                row = {
                    "file": path.name,
                    "category": category,
                    "window_number": window_number,
                    "start_seconds": round(start_seconds, 2),
                    "end_seconds": round(end_seconds, 2),
                    "best_class": best_class,
                    "best_confidence": round(
                        best_confidence, 6
                    ),
                    "distress_confidence": round(
                        distress_score, 6
                    ),
                    "screaming_confidence": round(
                        screaming_score, 6
                    )
                }

                for group_name, value in groups.items():

                    row[group_name] = round(value, 6)

                window_rows.append(row)

                recording_profiles.append(groups)

                distress_values.append(distress_score)

                screaming_values.append(screaming_score)

                window_distress_flags.append(
                    distress_score >= DISTRESS_THRESHOLD
                )

            # --------------------------------------
            # RECORDING SUMMARY
            # --------------------------------------

            max_distress = max(distress_values)
            max_screaming = max(screaming_values)

            average_distress = float(
                np.mean(distress_values)
            )

            average_screaming = float(
                np.mean(screaming_values)
            )

            group_averages = {}

            for group_name in CLASS_GROUPS:

                group_averages[group_name] = float(
                    np.mean([
                        profile[group_name]
                        for profile in recording_profiles
                    ])
                )

            average_best_group = max(
                group_averages,
                key=group_averages.get
            )

            summary = {
                "file": path.name,
                "category": category,
                "duration_seconds": round(
                    len(audio) / detector.SAMPLE_RATE, 2
                ),
                "window_count": len(windows),
                "max_distress": round(max_distress, 6),
                "average_distress": round(
                    average_distress, 6
                ),
                "max_screaming": round(
                    max_screaming, 6
                ),
                "average_screaming": round(
                    average_screaming, 6
                ),
                "windows_above_020": sum(
                    window_distress_flags
                ),
                "longest_distress_run": longest_consecutive_run(
                    window_distress_flags
                ),
                "strongest_average_group": average_best_group
            }

            for group_name, value in group_averages.items():

                summary[f"average_{group_name}"] = round(
                    value, 6
                )

            summary_rows.append(summary)

            successful += 1

            print(
                f"Category={category} | "
                f"Max distress={max_distress:.3f} | "
                f"Max scream={max_screaming:.3f} | "
                f"Windows={len(windows)}"
            )

        except Exception as error:

            failed += 1

            print(f"ERROR: {error}")

    # --------------------------------------------------
    # SAVE WINDOW REPORT
    # --------------------------------------------------

    if window_rows:

        with open(
            WINDOW_CSV,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(window_rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(window_rows)

    # --------------------------------------------------
    # SAVE RECORDING SUMMARY
    # --------------------------------------------------

    if summary_rows:

        with open(
            SUMMARY_CSV,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(summary_rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(summary_rows)

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETE")
    print("=" * 65)

    print(f"Total files: {len(audio_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total windows: {len(window_rows)}")

    print("\nReports saved:")

    print(WINDOW_CSV)
    print(SUMMARY_CSV)

    print("\nNo live detector or Fusion Engine files were modified.")


if __name__ == "__main__":
    main()
