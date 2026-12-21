
import cv2
import time
import mediapipe as mp

from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import drawing_utils

from modules.gesture_detection import GestureDetector

HAND_MODEL = "models/hand_landmarker.task"
POSE_MODEL = "models/pose_landmarker_lite.task"

gesture_detector = GestureDetector()

hand_options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

pose_options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

try:
    with vision.HandLandmarker.create_from_options(hand_options) as hands, \
         vision.PoseLandmarker.create_from_options(pose_options) as pose:

        print("AeroGuard gesture recognition started.")

        while True:
            success, frame = cap.read()

            if not success:
                print("Camera frame not received.")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.monotonic() * 1000)

            hand_result = hands.detect_for_video(
                mp_image, timestamp
            )

            pose_result = pose.detect_for_video(
                mp_image, timestamp
            )

            # Draw body
            if pose_result.pose_landmarks:
                for person in pose_result.pose_landmarks:
                    drawing_utils.draw_landmarks(
                        image=frame,
                        landmark_list=person,
                        connections=vision.PoseLandmarksConnections.POSE_LANDMARKS
                    )

            # Draw hands
            if hand_result.hand_landmarks:
                for hand in hand_result.hand_landmarks:
                    drawing_utils.draw_landmarks(
                        image=frame,
                        landmark_list=hand,
                        connections=vision.HandLandmarksConnections.HAND_CONNECTIONS
                    )

            # Analyse gestures and posture
            result = gesture_detector.analyze(
                hand_result,
                pose_result
            )

            y = 30

            cv2.putText(
                frame,
                "AEROGUARD AI - LIVE ANALYSIS",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            y += 40

            cv2.putText(
                frame,
                "POSTURE: " + result["posture"]["posture"],
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            y += 35

            for hand in result["hands"]:

                text = (
                    f'{hand["hand"]}: '
                    f'{hand["gesture"]}'
                )

                cv2.putText(
                    frame,
                    text,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

                y += 30

                if hand["raised"]:
                    cv2.putText(
                        frame,
                        f'{hand["hand"]} HAND RAISED',
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        2
                    )
                    y += 30

                if hand["waving"]:
                    cv2.putText(
                        frame,
                        f'{hand["hand"]} WAVING',
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 165, 255),
                        2
                    )
                    y += 30

            if result["posture"]["possible_fall"]:
                cv2.putText(
                    frame,
                    "WARNING: POSSIBLE FALL",
                    (20, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "AeroGuard AI - Gesture Recognition",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Gesture recognition stopped.")
