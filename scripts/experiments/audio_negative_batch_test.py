
import os
import csv
import glob
import soundfile as sf
import numpy as np
import librosa

from modules.audio_detection import AudioDetector

SAMPLE_RATE = 16000

AIRCRAFT_FOLDER = "test_audio/aircraft"
NORMAL_FOLDER = "test_audio/normal"
OUTPUT_FOLDER = "test_audio/evaluation_results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def load_audio(path):
    audio, rate = sf.read(path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if rate != SAMPLE_RATE:
        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=rate,
            target_sr=SAMPLE_RATE
        )

    if len(audio) == 0:
        raise ValueError("Audio file is empty")

    return audio.astype(np.float32)


def test_file(detector, path, category):
    try:
        audio = load_audio(path)
        result = detector.analyze_audio(audio)

        return {
            "category": category,
            "file": os.path.basename(path),
            "duration": round(len(audio) / SAMPLE_RATE, 2),
            "distress_detected": result.get("distress_detected", False),
            "screaming_detected": result.get("screaming_detected", False),
            "help_keyword_detected": result.get("help_keyword_detected", False),
            "distress_type": result.get("distress_type"),
            "confidence": result.get("confidence", 0),
            "screaming_confidence": result.get("screaming_confidence", 0),
            "detected_class": result.get("detected_class"),
            "error": ""
        }

    except Exception as e:
        return {
            "category": category,
            "file": os.path.basename(path),
            "duration": 0,
            "distress_detected": False,
            "screaming_detected": False,
            "help_keyword_detected": False,
            "distress_type": "",
            "confidence": 0,
            "screaming_confidence": 0,
            "detected_class": "",
            "error": str(e)
        }


print("Initializing AudioDetector...")
detector = AudioDetector()

# Only actual AERO aircraft recordings, excluding ESC-50 clips.
aircraft_files = glob.glob(
    os.path.join(AIRCRAFT_FOLDER, "AERO_*.wav")
)

normal_files = glob.glob(
    os.path.join(NORMAL_FOLDER, "*.wav")
)

test_files = (
    [(path, "AIRCRAFT") for path in aircraft_files]
    + [(path, "NORMAL") for path in normal_files]
)

print("\nAircraft recordings:", len(aircraft_files))
print("Normal recordings:", len(normal_files))
print("Total recordings:", len(test_files))

results = []

for index, (path, category) in enumerate(test_files, start=1):
    print(
        f"\n[{index}/{len(test_files)}] "
        f"Testing {category}: {os.path.basename(path)}"
    )

    result = test_file(detector, path, category)
    results.append(result)

    if result["error"]:
        print("ERROR:", result["error"])
    else:
        print(
            "Distress:", result["distress_detected"],
            "| Screaming:", result["screaming_detected"],
            "| Confidence:", round(float(result["confidence"]), 3),
            "| Type:", result["distress_type"]
        )

output_path = os.path.join(
    OUTPUT_FOLDER,
    "audio_negative_batch_results.csv"
)

fieldnames = list(results[0].keys()) if results else []

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print("\n========== FINAL SUMMARY ==========")

for category in ["AIRCRAFT", "NORMAL"]:
    category_results = [
        r for r in results if r["category"] == category
    ]

    valid_results = [
        r for r in category_results if not r["error"]
    ]

    false_positives = [
        r for r in valid_results
        if r["distress_detected"]
    ]

    scream_positives = [
        r for r in valid_results
        if r["screaming_detected"]
    ]

    print(f"\n{category}")
    print("Total:", len(category_results))
    print("Successfully tested:", len(valid_results))
    print("Distress detections:", len(false_positives))
    print("Screaming detections:", len(scream_positives))

    if false_positives:
        print("Files incorrectly flagged:")
        for item in false_positives:
            print(
                item["file"],
                "| Type:", item["distress_type"],
                "| Confidence:", item["confidence"]
            )

print("\nCSV saved to:", output_path)
