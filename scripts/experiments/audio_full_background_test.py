import librosa
import numpy as np

from modules.audio_detection import AudioDetector

FILE = "test_audio/aircraft_background.mp3"

print("Loading aircraft background recording...")

audio, sr = librosa.load(
    FILE,
    sr=16000,
    mono=True
)

print(f"Duration: {len(audio) / sr:.2f} seconds")
print(f"Sample rate: {sr} Hz")

detector = AudioDetector()

windows = detector.generate_audio_windows(audio)

distress_scores = []
screaming_scores = []
results = []

print(f"\nAnalyzing {len(windows)} overlapping windows...")

for index, window in enumerate(windows):

    details = detector.classify_sound_detailed(
        window,
        verbose=False
    )

    distress = details["distress_confidence"]
    screaming = details["screaming_confidence"]

    distress_scores.append(distress)
    screaming_scores.append(screaming)

    results.append({
        "time": index * detector.HOP_SECONDS,
        "distress": distress,
        "screaming": screaming,
        "class": details["distress_class"],
        "overall": details["best_class"]
    })

print("\n========== AIRCRAFT BACKGROUND RESULTS ==========")

print("Total windows:", len(windows))

print(
    "Maximum distress score:",
    round(max(distress_scores, default=0), 4)
)

print(
    "Maximum screaming score:",
    round(max(screaming_scores, default=0), 4)
)

for threshold in (0.20, 0.25, 0.30):

    count = sum(
        score >= threshold
        for score in distress_scores
    )

    print(
        f"Distress windows >= {threshold}: {count}"
    )

print("\n========== STRONGEST DISTRESS WINDOWS ==========")

top_results = sorted(
    results,
    key=lambda item: item["distress"],
    reverse=True
)[:10]

for item in top_results:

    print(
        f"Time: {item['time']:.1f}s | "
        f"Distress: {item['distress']:.4f} | "
        f"Screaming: {item['screaming']:.4f} | "
        f"Candidate: {item['class']} | "
        f"Overall: {item['overall']}"
    )

print("\nAircraft background test completed.")
