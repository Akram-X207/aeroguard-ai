
from modules.audio_detection import AudioDetector


def main():

    detector = AudioDetector(
        microphone_device=1
    )

    print("\nAUDIO DETECTION TEST")
    print("--------------------")

    while True:

        result = detector.listen_once(
            duration=3.0
        )

        print("\nAudio result:")
        print(result)

        print("\nFusion-compatible fields:")

        print(
            "Distress:",
            result["distress_detected"]
        )

        print(
            "Screaming:",
            result["screaming_detected"]
        )

        print(
            "Help keyword:",
            result["help_keyword_detected"]
        )

        print(
            "Confidence:",
            result["confidence"]
        )

        print("\nPress CTRL+C to stop.")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nAudio test stopped.")
