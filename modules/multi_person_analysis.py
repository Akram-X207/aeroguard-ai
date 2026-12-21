
import cv2
import time
import numpy as np
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from modules.gesture_detection import GestureDetector


class MultiPersonAnalyzer:

    def __init__(self, interval=0.25):

        root = Path(__file__).resolve().parent.parent
        models = root / "models"

        hand_model = models / "hand_landmarker.task"
        pose_model = models / "pose_landmarker_lite.task"

        if not hand_model.exists():
            raise FileNotFoundError(f"Missing model: {hand_model}")

        if not pose_model.exists():
            raise FileNotFoundError(f"Missing model: {pose_model}")

        self.hand_detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(hand_model)
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
        )

        self.pose_detector = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(pose_model)
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        )

        self.interval = interval

        # Independent detection state for every tracked person.
        self.person_detectors = {}
        self.last_processed = {}
        self.last_seen = {}
        self.cached_results = {}

    def analyze_person(self, frame, bbox, detector):

        height, width = frame.shape[:2]

        x1, y1, x2, y2 = [int(v) for v in bbox]

        # Expand the crop so raised hands are less likely to be cut off.
        box_width = x2 - x1
        box_height = y2 - y1

        pad_x = int(box_width * 0.15)
        pad_y = int(box_height * 0.18)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        if crop.shape[0] < 64 or crop.shape[1] < 64:
            return None

        # MediaPipe hand handedness assumes mirrored selfie input.
        crop = cv2.flip(crop, 1)

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        hand_result = self.hand_detector.detect(mp_image)
        pose_result = self.pose_detector.detect(mp_image)

        return detector.analyze(
            hand_result,
            pose_result
        )

    def update(self, frame, people):

        now = time.monotonic()
        results = []

        for person in people:

            person_id = person.get("id")
            bbox = person.get("bbox")

            if person_id is None or bbox is None:
                continue

            key = str(person_id)
            self.last_seen[key] = now

            if key not in self.person_detectors:
                self.person_detectors[key] = GestureDetector()
                self.last_processed[key] = 0

            # Reuse the previous result between inference intervals.
            if (
                now - self.last_processed[key]
                >= self.interval
            ):

                try:
                    analysis = self.analyze_person(
                        frame,
                        bbox,
                        self.person_detectors[key]
                    )

                    if analysis is not None:
                        self.cached_results[key] = {
                            "id": person_id,
                            "posture": analysis["posture"],
                            "hands": analysis["hands"],
                            "events": analysis["events"]
                        }

                except Exception as error:
                    print(
                        f"Gesture analysis error for Person {key}: {error}"
                    )

                self.last_processed[key] = now

            if key in self.cached_results:
                results.append(self.cached_results[key])

        # Remove old tracking states after a person disappears.
        expired = [
            key for key, last_seen in self.last_seen.items()
            if now - last_seen > 3.0
        ]

        for key in expired:
            self.person_detectors.pop(key, None)
            self.last_processed.pop(key, None)
            self.last_seen.pop(key, None)
            self.cached_results.pop(key, None)

        return results

    def close(self):

        self.hand_detector.close()
        self.pose_detector.close()

        self.person_detectors.clear()
        self.last_processed.clear()
        self.last_seen.clear()
        self.cached_results.clear()
