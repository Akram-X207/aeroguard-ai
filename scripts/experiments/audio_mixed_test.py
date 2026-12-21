
import soundfile as sf
import numpy as np
import librosa

from modules.audio_detection import AudioDetector

FOLDER = "test_audio"
SAMPLE_RATE = 16000

# Correct aircraft background location
BACKGROUND_FILE = f"{FOLDER}/aircraft/aircraft_background.mp3"

# Correct distress recording locations
DISTRESS_FILES = {
    "CRYING": f"{FOLDER}/distress/crying.wav",
    "HELP SCREAM": f"{FOLDER}/distress/help_scream.wav",
    "MALE SCREAMING": f"{FOLDER}/distress/male_screaming.mp3"
}

SNR_LEVELS = [10, 5, 0, -5]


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
        raise ValueError(f"Audio file is empty: {path}")

    return audio.astype(np.float32)


def rms(audio):
    return float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0


def prepare_background(background, length):
    if len(background) < length:
        repeats = int(np.ceil(length / len(background)))
        background = np.tile(background, repeats)

    return background[:length].copy()


def mix_audio(background, distress, snr_db):
    bg_rms = rms(background)
    distress_rms = rms(distress)

    if bg_rms == 0 or distress_rms == 0:
        raise ValueError("One of the audio recordings is silent.")

    target_distress_rms = bg_rms * (10 ** (snr_db / 20))
    scale = target_distress_rms / distress_rms

    mixed = background + (distress * scale)

    peak = np.max(np.abs(mixed))

    if peak > 0.98:
        mixed = mixed * (0.98 / peak)

    return mixed.astype(np.float32)


print("Loading aircraft background...")
background = load_audio(BACKGROUND_FILE)

print("Initializing AudioDetector...")
detector = AudioDetector()
print("\n========== CLEAN HELP SCREAM TEST ==========")

clean_help = load_audio(DISTRESS_FILES["HELP SCREAM"])

print("Duration:", round(len(clean_help) / SAMPLE_RATE, 2), "seconds")
print("RMS:", round(rms(clean_help), 4))

clean_result = detector.analyze_audio(clean_help)

print("CLEAN HELP SCREAM RESULT:")
print({
    "distress_detected": clean_result["distress_detected"],
    "screaming_detected": clean_result["screaming_detected"],
    "help_keyword_detected": clean_result["help_keyword_detected"],
    "confidence": clean_result["confidence"],
    "screaming_confidence": clean_result["screaming_confidence"],
    "detected_class": clean_result["detected_class"],
    "distress_type": clean_result["distress_type"]
})
print("\n========== BASELINE TEST ==========")

baseline = prepare_background(
    background,
    SAMPLE_RATE * 10
)

baseline_result = detector.analyze_audio(baseline)

print("AIRCRAFT ONLY:", {
    "distress": baseline_result["distress_detected"],
    "screaming": baseline_result["screaming_detected"],
    "keyword": baseline_result["help_keyword_detected"],
    "confidence": baseline_result["confidence"]
})

print("\n========== MIXED AUDIO TESTS ==========")

for label, filename in DISTRESS_FILES.items():

    print(f"\n\n===== {label} =====")

    distress = load_audio(filename)

    for snr in SNR_LEVELS:

        bg_segment = prepare_background(
            background,
            len(distress)
        )

        mixed = mix_audio(
            bg_segment,
            distress,
            snr
        )

        print(f"\nTesting SNR: {snr} dB")

        result = detector.analyze_audio(mixed)

        print({
            "distress_detected": result["distress_detected"],
            "screaming_detected": result["screaming_detected"],
            "help_keyword_detected": result["help_keyword_detected"],
            "confidence": result["confidence"],
            "screaming_confidence": result.get("screaming_confidence", 0),
            "detected_class": result["detected_class"],
            "distress_type": result["distress_type"]
        })

print("\n========== ALL TESTS COMPLETED ==========")
