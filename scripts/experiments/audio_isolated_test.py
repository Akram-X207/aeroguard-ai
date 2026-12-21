
import soundfile as sf
import numpy as np
import librosa

from modules.audio_detection import AudioDetector

FOLDER = "test_audio"
SAMPLE_RATE = 16000
WINDOW_SECONDS = 2
HOP_SECONDS = 1

FILES = {
    "CRYING": "crying.wav",
    "HELP SCREAM": "help_scream.wav",
    "MALE SCREAMING": "male_screaming.mp3"
}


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

    return audio.astype(np.float32)


print("Initializing AudioDetector...")
detector = AudioDetector()

for label, filename in FILES.items():

    print("\n================================")
    print("TESTING:", label)
    print("================================")

    audio = load_audio(f"{FOLDER}/{filename}")

    duration = len(audio) / SAMPLE_RATE
    rms = float(np.sqrt(np.mean(audio ** 2)))

    print("Duration:", round(duration, 2), "seconds")
    print("Audio RMS:", round(rms, 5))

    print("\nFULL RECORDING ANALYSIS")

    full = detector.classify_sound_detailed(audio)

    print(full)

    print("\nHELP KEYWORD TEST")

    keyword = detector.detect_help_keyword(audio)

    print("HELP KEYWORD:", keyword)

    print("\nOVERLAPPING WINDOW ANALYSIS")

    window_size = SAMPLE_RATE * WINDOW_SECONDS
    hop_size = SAMPLE_RATE * HOP_SECONDS

    scores = []

    for start in range(0, len(audio), hop_size):

        chunk = audio[start:start + window_size]

        if len(chunk) < SAMPLE_RATE:
            continue

        if len(chunk) < window_size:
            chunk = np.pad(
                chunk,
                (0, window_size - len(chunk))
            )

        result = detector.classify_sound_detailed(chunk)

        scores.append(result["distress_confidence"])

        print(
            f"At {start / SAMPLE_RATE:.1f}s | "
            f"Main: {result['best_class']} "
            f"({result['best_confidence']:.3f}) | "
            f"Distress: {result['distress_class']} "
            f"({result['distress_confidence']:.3f}) | "
            f"Screaming: {result['screaming_confidence']:.3f}"
        )

    print("\nSUMMARY")
    print("Maximum distress score:",
          round(max(scores, default=0), 3))
    print("Average distress score:",
          round(float(np.mean(scores)), 3) if scores else 0)

print("\nALL ISOLATED TESTS COMPLETED.")
