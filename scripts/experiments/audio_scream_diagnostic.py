
import librosa
import numpy as np

from modules.audio_detection import AudioDetector

RATE = 16000
BACKGROUND_FILE = "test_audio/aircraft_background.mp3"
DISTRESS_FILE = "test_audio/help_scream.wav"

BACKGROUND_START_SECONDS = 60
TARGET_BACKGROUND_RMS = 0.05
SNR_LEVELS = [10, 5, 0, -5]


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio))))


def inspect_windows(detector, audio, title):
    print(f"\n--- {title} ---")

    windows = detector.generate_audio_windows(audio)

    for index, window in enumerate(windows):
        details = detector.classify_sound_detailed(
            window,
            verbose=False
        )

        start_time = index * 0.5
        end_time = start_time + 1.0

        print(
            f"\nWindow {index + 1}: "
            f"{start_time:.1f}s - {end_time:.1f}s"
        )
        print(f"Window RMS: {rms(window):.5f}")
        print("YAMNet result:", details)


print("Loading audio files...")

background, _ = librosa.load(
    BACKGROUND_FILE,
    sr=RATE,
    mono=True
)

distress, _ = librosa.load(
    DISTRESS_FILE,
    sr=RATE,
    mono=True
)

detector = AudioDetector()

print("\n========== HELP SCREAM DIAGNOSTIC ==========")

print("\nRecording duration:", len(distress) / RATE, "seconds")
print("Original distress RMS:", rms(distress))

start = int(BACKGROUND_START_SECONDS * RATE)

background_segment = background[
    start:start + len(distress)
].copy()

if len(background_segment) != len(distress):
    raise ValueError("Not enough aircraft background audio.")

background_segment *= (
    TARGET_BACKGROUND_RMS / rms(background_segment)
)

inspect_windows(
    detector,
    distress.astype(np.float32),
    "ISOLATED HELP SCREAM"
)

inspect_windows(
    detector,
    background_segment.astype(np.float32),
    "AIRCRAFT BACKGROUND ONLY"
)

for requested_snr in SNR_LEVELS:

    target_ratio = 10 ** (requested_snr / 20)

    distress_component = (
        distress
        * rms(background_segment)
        * target_ratio
        / rms(distress)
    )

    mixed = background_segment + distress_component

    peak = np.max(np.abs(mixed))

    if peak > 0.99:
        mixed *= 0.99 / peak

    print(
        f"\n\n========== MIXED AUDIO: "
        f"{requested_snr:+} dB SNR =========="
    )

    inspect_windows(
        detector,
        mixed.astype(np.float32),
        f"HELP SCREAM + AIRCRAFT ({requested_snr:+} dB)"
    )

print("\n========== DIAGNOSTIC COMPLETED ==========")
