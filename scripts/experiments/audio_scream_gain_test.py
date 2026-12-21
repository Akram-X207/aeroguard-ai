
import librosa
import numpy as np
from modules.audio_detection import AudioDetector

RATE = 16000
BACKGROUND_FILE = "test_audio/aircraft_background.mp3"
DISTRESS_FILE = "test_audio/help_scream.wav"

BACKGROUND_START_SECONDS = 60
TARGET_BACKGROUND_RMS = 0.05
TARGET_SNR = 10
MAX_SAFE_PEAK = 0.95


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio))))


def inspect(detector, audio, label):
    print(f"\n--- {label} ---")

    windows = detector.generate_audio_windows(audio)

    for i, window in enumerate(windows):
        result = detector.classify_sound_detailed(
            window,
            verbose=False
        )

        print(
            f"Window {i + 1} | "
            f"RMS={rms(window):.4f} | "
            f"Best={result['best_class']} "
            f"({result['best_confidence']:.3f}) | "
            f"Distress={result['distress_class']} "
            f"({result['distress_confidence']:.3f})"
        )


print("Loading recordings...")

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

start = int(BACKGROUND_START_SECONDS * RATE)

background_segment = background[
    start:start + len(distress)
].copy()

background_segment *= (
    TARGET_BACKGROUND_RMS / rms(background_segment)
)

ratio = 10 ** (TARGET_SNR / 20)

distress_component = (
    distress
    * rms(background_segment)
    * ratio
    / rms(distress)
)

mixed = background_segment + distress_component

actual_snr = 20 * np.log10(
    rms(distress_component) / rms(background_segment)
)

print(f"\nActual SNR: {actual_snr:.2f} dB")
print(f"Isolated distress RMS: {rms(distress):.4f}")
print(f"Mixed RMS before gain: {rms(mixed):.4f}")
print(f"Mixed peak before gain: {np.max(np.abs(mixed)):.4f}")

inspect(
    detector,
    distress.astype(np.float32),
    "ORIGINAL ISOLATED RECORDING"
)

inspect(
    detector,
    mixed.astype(np.float32),
    "MIXED RECORDING BEFORE GAIN"
)

# Apply the largest common gain that keeps the peak below 0.95.
gain = MAX_SAFE_PEAK / np.max(np.abs(mixed))

gain_adjusted = mixed * gain

print(f"\nSafe common gain: {gain:.3f}")
print(f"Mixed RMS after gain: {rms(gain_adjusted):.4f}")
print(f"Mixed peak after gain: {np.max(np.abs(gain_adjusted)):.4f}")

# SNR must remain unchanged because both components receive the same gain.
print(
    "SNR after gain:",
    20 * np.log10(
        rms(distress_component * gain)
        / rms(background_segment * gain)
    )
)

inspect(
    detector,
    gain_adjusted.astype(np.float32),
    "MIXED RECORDING AFTER SAFE GAIN"
)

print("\n========== SAFE GAIN TEST COMPLETED ==========")
