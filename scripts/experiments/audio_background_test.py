
import soundfile as sf
import numpy as np
import librosa

from modules.audio_detection import AudioDetector

AUDIO_FILE = "test_audio/aircraft_background.mp3"
SAMPLE_RATE = 16000
CHUNK_DURATION = 2
TEST_DURATION = 30

print("Loading aircraft recording...")

audio, original_rate = sf.read(AUDIO_FILE)

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

if original_rate != SAMPLE_RATE:
    audio = librosa.resample(
        audio.astype(np.float32),
        orig_sr=original_rate,
        target_sr=SAMPLE_RATE
    )

audio = audio.astype(np.float32)
audio = audio[:SAMPLE_RATE * TEST_DURATION]

print("Initializing detector...")
detector = AudioDetector()

total_chunks = 0
distress_candidates = 0
screaming_candidates = 0

print("\nTesting first 30 seconds of aircraft noise...\n")

for start in range(0, len(audio), SAMPLE_RATE * CHUNK_DURATION):

    chunk = audio[start:start + SAMPLE_RATE * CHUNK_DURATION]

    if len(chunk) < SAMPLE_RATE:
        continue

    details = detector.classify_sound_detailed(chunk)

    distress_score = details["distress_confidence"]
    screaming_score = details["screaming_confidence"]

    total_chunks += 1

    if distress_score >= detector.DISTRESS_THRESHOLD:
        distress_candidates += 1

    if screaming_score >= detector.DISTRESS_THRESHOLD:
        screaming_candidates += 1

    print(
        f"Chunk {total_chunks}: "
        f"Main={details['best_class']} "
        f"({details['best_confidence']:.3f}) | "
        f"Distress={distress_score:.3f} | "
        f"Screaming={screaming_score:.3f}"
    )

print("\n========== TEST SUMMARY ==========")
print("Chunks tested:", total_chunks)
print("Distress candidates:", distress_candidates)
print("Screaming candidates:", screaming_candidates)

if distress_candidates == 0 and screaming_candidates == 0:
    print("RESULT: No distress candidates above threshold.")
else:
    print("RESULT: Review candidate chunks for possible false alarms.")

print("==================================")
