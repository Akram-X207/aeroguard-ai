
import librosa
from pathlib import Path

from modules.audio_detection import AudioDetector

AUDIO_DIR = Path("datasets/raw/FSD50K/FSD50K.eval_audio")

SAMPLE_IDS = [
    "207451",
    "79598",
    "328813",
    "48052",
    "60163",
]

detector = AudioDetector()

for sample_id in SAMPLE_IDS:
    path = AUDIO_DIR / f"{sample_id}.wav"

    audio, sr = librosa.load(
        str(path), sr=None, mono=True
    )

    audio = detector.prepare_audio(audio, sr)
    windows = detector.generate_audio_windows(audio)

    print("\n" + "=" * 85)
    print(f"FILE: {sample_id}.wav")
    print("=" * 85)

    window_results = []

    for index, window in enumerate(windows):
        result = detector.classify_sound_detailed(
            window, verbose=False
        )

        scores = result["class_scores"]

        crying = float(scores.get("crying", 0))
        whimpering = float(scores.get("whimpering", 0))
        wailing = float(scores.get("wailing", 0))
        screaming = float(scores.get("screaming", 0))
        laughter = float(scores.get("laughter", 0))
        snoring = float(scores.get("snoring", 0))
        coughing = float(scores.get("coughing", 0))
        groaning = float(scores.get("groaning", 0))

        crying_pass = (
            crying >= 0.20
            and whimpering >= 0.30
            and wailing >= 0.10
            and laughter < 0.15
            and snoring < 0.15
            and coughing < 0.30
        )

        screaming_pass = (
            screaming >= 0.20
            and groaning >= 0.10
            and laughter < 0.15
            and coughing < 0.30
        )

        window_results.append({
            "index": index,
            "crying": crying,
            "whimpering": whimpering,
            "wailing": wailing,
            "screaming": screaming,
            "laughter": laughter,
            "snoring": snoring,
            "coughing": coughing,
            "groaning": groaning,
            "crying_pass": crying_pass,
            "screaming_pass": screaming_pass,
        })

    # Show the five strongest screaming windows.
    print("\nTOP SCREAMING WINDOWS")

    for item in sorted(
        window_results,
        key=lambda x: x["screaming"],
        reverse=True
    )[:5]:
        print(
            f"Window {item['index']:>3} | "
            f" scream={item['screaming']:.3f} | "
            f"groan={item['groaning']:.3f} | "
            f"laugh={item['laughter']:.3f} | "
            f"cough={item['coughing']:.3f} | "
            f"PASS={item['screaming_pass']}"
        )

    # Show the five strongest crying windows.
    print("\nTOP CRYING WINDOWS")

    for item in sorted(
        window_results,
        key=lambda x: x["crying"],
        reverse=True
    )[:5]:
        print(
            f"Window {item['index']:>3} | "
            f"cry={item['crying']:.3f} | "
            f"whimper={item['whimpering']:.3f} | "
            f"wail={item['wailing']:.3f} | "
            f"laugh={item['laughter']:.3f} | "
            f"snore={item['snoring']:.3f} | "
            f"cough={item['coughing']:.3f} | "
            f"PASS={item['crying_pass']}"
        )

    print("\nQUALIFYING WINDOWS")
    print(
        "Crying:",
        sum(x["crying_pass"] for x in window_results)
    )
    print(
        "Screaming:",
        sum(x["screaming_pass"] for x in window_results)
    )
