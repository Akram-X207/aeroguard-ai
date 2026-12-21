import librosa
import numpy as np

from modules.audio_detection import AudioDetector

RATE = 16000

BACKGROUND_FILE = "test_audio/aircraft_background.mp3"

DISTRESS_FILES = [
    "test_audio/crying.wav",
    "test_audio/help_scream.wav",
    "test_audio/male_screaming.mp3"
]

SNR_LEVELS = [10, 5, 0, -5]

BACKGROUND_START_SECONDS = 60

# Consistent digital RMS level for all background segments.
TARGET_BACKGROUND_RMS = 0.05


def rms(audio):

    return float(
        np.sqrt(np.mean(np.square(audio)))
    )


def analyze_recording(detector, audio):

    windows = detector.generate_audio_windows(audio)

    distress_scores = []
    screaming_scores = []

    for window in windows:

        details = detector.classify_sound_detailed(
            window,
            verbose=False
        )

        distress_scores.append(
            details["distress_confidence"]
        )

        screaming_scores.append(
            details["screaming_confidence"]
        )

    return {
        "windows": len(windows),
        "max_distress": max(distress_scores, default=0),
        "max_screaming": max(screaming_scores, default=0),
        "above_020": sum(s >= 0.20 for s in distress_scores),
        "above_025": sum(s >= 0.25 for s in distress_scores),
        "above_030": sum(s >= 0.30 for s in distress_scores)
    }


print("Loading aircraft background...")

background, _ = librosa.load(
    BACKGROUND_FILE,
    sr=RATE,
    mono=True
)

detector = AudioDetector()

start = int(BACKGROUND_START_SECONDS * RATE)

print("\n========== CORRECTED MIXED AUDIO TEST ==========")

for distress_file in DISTRESS_FILES:

    print("\n\n========================================")
    print("DISTRESS FILE:", distress_file)
    print("========================================")

    distress, _ = librosa.load(
        distress_file,
        sr=RATE,
        mono=True
    )

    length = len(distress)

    background_segment = background[
        start:start + length
    ].copy()

    if len(background_segment) != length:

        print("Not enough background audio.")
        continue

    background_level = rms(background_segment)
    distress_level = rms(distress)

    if background_level == 0 or distress_level == 0:

        print("Invalid audio level. Skipping.")
        continue

    # Normalize background to a consistent RMS.
    background_component = (
        background_segment
        * TARGET_BACKGROUND_RMS
        / background_level
    )

    print("\nAircraft-only baseline:")

    baseline = analyze_recording(
        detector,
        background_component.astype(np.float32)
    )

    print(baseline)

    for requested_snr in SNR_LEVELS:

        target_ratio = 10 ** (requested_snr / 20)

        # Scale distress to achieve the requested SNR.
        distress_component = (
            distress
            * rms(background_component)
            * target_ratio
            / distress_level
        )

        # Mix the two signals.
        mixed = (
            background_component
            + distress_component
        )

        # Apply common gain to prevent clipping.
        peak = np.max(np.abs(mixed))

        common_gain = 1.0

        if peak > 0.99:

            common_gain = 0.99 / peak

            mixed *= common_gain
            background_after_gain = (
                background_component * common_gain
            )
            distress_after_gain = (
                distress_component * common_gain
            )

        else:

            background_after_gain = background_component
            distress_after_gain = distress_component

        # Calculate actual SNR using both equally scaled signals.
        actual_snr = 20 * np.log10(
            rms(distress_after_gain)
            / rms(background_after_gain)
        )

        result = analyze_recording(
            detector,
            mixed.astype(np.float32)
        )

        print(
            f"\nRequested SNR: {requested_snr:+} dB"
            f" | Actual SNR: {actual_snr:+.2f} dB"
            f" | Common gain: {common_gain:.4f}"
        )

        print(
            f"Max distress: {result['max_distress']:.4f}"
            f" | Max screaming: {result['max_screaming']:.4f}"
        )

        print(
            f"Windows >= 0.20: {result['above_020']}"
            f" | >= 0.25: {result['above_025']}"
            f" | >= 0.30: {result['above_030']}"
        )

print("\n========== CORRECTED TEST COMPLETED ==========")
