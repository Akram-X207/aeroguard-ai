
import cv2
import time

from modules.person_tracking import PersonTracker
from modules.multi_person_analysis import MultiPersonAnalyzer
from modules.fusion import FusionEngine


def main():
    print("Starting AeroGuard AI visual-fusion test...")

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("Camera could not be opened.")
        return

    tracker = PersonTracker()
    visual_analyzer = MultiPersonAnalyzer()
    fusion = FusionEngine()

    last_status_time = 0

    print("Camera started. Press Q to exit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Failed to read camera frame.")
                break

            # 1. Detect and track people
            output_frame, people = tracker.track(frame)

            # 2. Analyse each tracked person's posture and hands
            visual_results = visual_analyzer.update(frame, people)

            # 3. Send visual results to the Fusion Engine
            fusion_result = fusion.update(
                visual_results=visual_results
            )

            # 4. Display generated alerts
            for alert in fusion_result["alerts"]:
                print("\n========== AEROGUARD ALERT ==========")
                print("Person ID:", alert["person_id"])
                print("Level:", alert["level"])
                print("Risk score:", alert["risk_score"])
                print("Signals:", alert["signals"])
                print("Message:", alert["message"])
                print("=====================================\n")

            # Show current system status periodically
            current_time = time.time()

            if current_time - last_status_time >= 3:
                print(
                    "People:",
                    len(people),
                    "| Visual assessments:",
                    len(visual_results),
                    "| System level:",
                    fusion_result["system_level"]
                )
                last_status_time = current_time

            cv2.imshow("AeroGuard AI - Fusion Integration Test", output_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        visual_analyzer.close()
        cv2.destroyAllWindows()
        print("Integration test stopped.")


if __name__ == "__main__":
    main()
