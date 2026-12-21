
import csv
import time
from pathlib import Path

import librosa

from modules.audio_detection import AudioDetector


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path("datasets/raw/FSD50K")
AUDIO_DIR = ROOT / "FSD50K.eval_audio"
GROUND_TRUTH = ROOT / "FSD50K.ground_truth" / "eval.csv"

OUTPUT_DIR = Path("evaluation_results")
OUTPUT_CSV = OUTPUT_DIR / "fsd50k_evaluation_results.csv"


# --------------------------------------------------
# SELECTED EVALUATION CLIPS
# --------------------------------------------------

SAMPLE_IDS = [
    "240186", "264842", "207451", "156098", "79598",
    "355063", "25293", "328813", "48052",
    "34865", "71299", "43806", "9923",
    "205734", "328842", "205735", "60163",
    "101807", "328049", "401539", "215935", "325701",
    "417430", "72240", "17146", "397034", "106972",
    "166416", "163050", "331327", "86040", "76325",
    "18442", "28165", "392257", "317533", "382572",
    "432641", "83465", "118807", "166441",
    "58368", "117120", "117121", "58371",
]


# --------------------------------------------------
# GROUND-TRUTH LABEL GROUPS
# These groups can overlap.
# --------------------------------------------------

DISTRESS_LABELS = {
    "Crying_and_sobbing",
    "Screaming",
    "Shout",
    "Yell",
}

VOCAL_LABELS = {
    "Speech",
    "Human_voice",
    "Laughter",
}

AIRCRAFT_ENGINE_LABELS = {
    "Aircraft",
    "Fixed-wing_aircraft_and_airplane",
    "Engine",
    "Engine_starting",
}

ALARM_LABELS = {
    "Alarm",
    "Siren",
}


def has_any(labels, target_labels):
    return bool(labels.intersection(target_labels))


def load_ground_truth():
    if not GROUND_TRUTH.exists():
        raise FileNotFoundError(
            f"Ground-truth file not found: {GROUND_TRUTH}"
        )

    with open(GROUND_TRUTH, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return {
            row["fname"]: row
            for row in reader
        }


def main():
    print("=" * 65)
    print("AEROGUARD AI - FSD50K AUDIO EVALUATION")
    print("=" * 65)

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"Audio directory not found: {AUDIO_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ground_truth = load_ground_truth()

    print(f"\nSelected clips: {len(SAMPLE_IDS)}")
    print("Loading AudioDetector...")

    detector = AudioDetector()

    print("AudioDetector loaded successfully.\n")

    results = []
    start_time = time.time()

    for index, sample_id in enumerate(SAMPLE_IDS, start=1):
        filename = f"{sample_id}.wav"
        audio_path = AUDIO_DIR / filename

        print(f"\n[{index}/{len(SAMPLE_IDS)}] Processing {filename}")

        result_row = {
            "file": filename,
            "ground_truth_labels": "",
            "ground_truth_distress": False,
            "ground_truth_vocal": False,
            "ground_truth_aircraft_engine": False,
            "ground_truth_alarm": False,
            "distress_detected": False,
            "screaming_detected": False,
            "help_keyword_detected": False,
            "confidence": 0.0,
            "distress_type": "",
            "detected_class": "",
            "best_class": "",
            "best_class_confidence": 0.0,
            "audio_level": 0.0,
            "window_count": 0,
            "crying_windows": 0,
            "screaming_windows": 0,
            "error": "",
        }

        try:
            if not audio_path.exists():
                raise FileNotFoundError(
                    f"Audio file not found: {audio_path}"
                )

            if sample_id not in ground_truth:
                raise KeyError(
                    f"No ground-truth entry for ID {sample_id}"
                )

            labels_text = ground_truth[sample_id]["labels"]
            labels = set(labels_text.split(","))

            result_row["ground_truth_labels"] = ";".join(
                sorted(labels)
            )

            result_row["ground_truth_distress"] = has_any(
                labels, DISTRESS_LABELS
            )
            result_row["ground_truth_vocal"] = has_any(
                labels, VOCAL_LABELS
            )
            result_row["ground_truth_aircraft_engine"] = has_any(
                labels, AIRCRAFT_ENGINE_LABELS
            )
            result_row["ground_truth_alarm"] = has_any(
                labels, ALARM_LABELS
            )

            # Preserve the original sample rate.
            # AudioDetector.prepare_audio() handles resampling.
            audio, sample_rate = librosa.load(
                str(audio_path),
                sr=None,
                mono=True
            )

            detection = detector.analyze_audio(
                audio,
                sample_rate=sample_rate
            )

            result_row.update({
                "distress_detected": detection.get(
                    "distress_detected", False
                ),
                "screaming_detected": detection.get(
                    "screaming_detected", False
                ),
                "help_keyword_detected": detection.get(
                    "help_keyword_detected", False
                ),
                "confidence": detection.get("confidence", 0.0),
                "distress_type": detection.get("distress_type", ""),
                "detected_class": detection.get("detected_class", ""),
                "best_class": detection.get("best_class", ""),
                "best_class_confidence": detection.get(
                    "best_class_confidence", 0.0
                ),
                "audio_level": detection.get("audio_level", 0.0),
                "window_count": detection.get("window_count", 0),
                "crying_windows": detection.get("crying_windows", 0),
                "screaming_windows": detection.get(
                    "screaming_windows", 0
                ),
            })

            print(
                f"Ground-truth distress: "
                f"{result_row['ground_truth_distress']}"
            )
            print(
                f"Detector distress: "
                f"{result_row['distress_detected']}"
            )
            print(
                f"Detected type: {result_row['distress_type']}"
            )

        except Exception as error:
            result_row["error"] = str(error)
            print(f"ERROR: {error}")

        results.append(result_row)

    # --------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------

    fieldnames = list(results[0].keys())

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    processed = [
        row for row in results if not row["error"]
    ]

    failed = len(results) - len(processed)

    def print_group_summary(title, condition):
        group = [
            row for row in processed if condition(row)
        ]

        detected = sum(
            bool(row["distress_detected"]) for row in group
        )

        print(
            f"{title:<28} "
            f"{detected:>3}/{len(group):<3} detected"
        )

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Selected clips:       {len(results)}")
    print(f"Processed:            {len(processed)}")
    print(f"Failed:               {failed}")

    print("\nDetection by ground-truth group:")
    print_group_summary(
        "Distress-labelled",
        lambda r: r["ground_truth_distress"]
    )
    print_group_summary(
        "Vocal-labelled",
        lambda r: r["ground_truth_vocal"]
    )
    print_group_summary(
        "Aircraft/engine",
        lambda r: r["ground_truth_aircraft_engine"]
    )
    print_group_summary(
        "Alarm/siren",
        lambda r: r["ground_truth_alarm"]
    )

    clean_vocal = [
        row for row in processed
        if row["ground_truth_vocal"]
        and not row["ground_truth_distress"]
    ]

    clean_vocal_detected = sum(
        bool(row["distress_detected"])
        for row in clean_vocal
    )

    print(
        "\nVocal-labelled without distress labels: "
        f"{clean_vocal_detected}/{len(clean_vocal)} detected"
    )

    elapsed = time.time() - start_time

    print(f"\nTime taken: {elapsed:.1f} seconds")
    print(f"CSV report: {OUTPUT_CSV}")
    print("=" * 65)

    print(
        "\nNOTE: FSD50K labels can overlap. These groups are not "
        "mutually exclusive, and this small sample is an initial "
        "sound-class evaluation, not proof of emergency detection "
        "accuracy."
    )


if __name__ == "__main__":
    main()
