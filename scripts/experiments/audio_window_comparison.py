
import soundfile as sf
import numpy as np
import librosa
import contextlib
import io

from modules.audio_detection import AudioDetector

FOLDER = "test_audio"
RATE = 16000

# New test configuration
WINDOW = RATE * 1       # 1-second window
HOP = RATE // 2         # 0.5-second overlap

FILES = {
    "CRYING": "crying.wav",
    "HELP SCREAM": "help_scream.wav",
    "MALE SCREAMING": "male_screaming.mp3"
}

SNR_LEVELS = [10, 5, 0, -5]


def load_audio(path):
    audio, sr = sf.read(path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != RATE:
        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=sr,
            target_sr=RATE
        )

    return audio.astype(np.float32)


def rms(audio):
    return (
        float(np.sqrt(np.mean(audio ** 2)))
        if len(audio) else 0.0
    )


def mix_audio(background, distress, snr):
    bg_rms = rms(background)
    event_rms = rms(distress)

    if bg_rms == 0 or event_rms == 0:
        raise ValueError("Silent input audio.")

    scale = (
        bg_rms * (10 ** (snr / 20))
    ) / event_rms

    mixed = background + distress * scale

    peak = np.max(np.abs(mixed))

    if peak > 0.98:
        mixed *= 0.98 / peak

    return mixed.astype(np.float32)


def evaluate(detector, audio):

    distress_scores = []
    scream_scores = []

    # Move forward in 0.5-second steps.
    for start in range(0, len(audio), HOP):

        chunk = audio[start:start + WINDOW]

        if len(chunk) == 0:
            continue

        # Pad the final incomplete window.
        if len(chunk) < WINDOW:
            chunk = np.pad(
                chunk,
                (0, WINDOW - len(chunk))
            )

        with contextlib.redirect_stdout(io.StringIO()):
            result = detector.classify_sound_detailed(chunk)

        distress_scores.append(
            result["distress_confidence"]
        )

        scream_scores.append(
            result["screaming_confidence"]
        )

    return {
        "windows": len(distress_scores),

        "max_distress": round(
            max(distress_scores, default=0), 4
        ),

        "max_screaming": round(
            max(scream_scores, default=0), 4
        ),

        "windows_above_020": sum(
            score >= 0.20 for score in distress_scores
        ),

        "windows_above_025": sum(
            score >= 0.25 for score in distress_scores
        ),

        "windows_above_030": sum(
            score >= 0.30 for score in distress_scores
        )
    }


print("Loading recordings...")

background = load_audio(
    f"{FOLDER}/aircraft_background.mp3"
)

detector = AudioDetector()

print("\n========== TEST CONFIGURATION ==========")
print("Window: 1 second")
print("Hop: 0.5 seconds")
print("Threshold: 0.30")

print("\n========== AIRCRAFT ONLY ==========")

baseline = background[:RATE * 30]

print(evaluate(detector, baseline))

print("\n========== MIXED DISTRESS TESTS ==========")

for label, filename in FILES.items():

    print(f"\n--- {label} ---")

    distress = load_audio(
        f"{FOLDER}/{filename}"
    )

    repeats = int(
        np.ceil(len(distress) / len(background))
    )

    bg = np.tile(
        background,
        repeats
    )[:len(distress)]

    for snr in SNR_LEVELS:

        mixed = mix_audio(
            bg,
            distress,
            snr
        )

        result = evaluate(
            detector,
            mixed
        )

        print(f"SNR {snr:>3} dB: {result}")


print("\n========== 1-SECOND WINDOW TEST COMPLETE ==========")
