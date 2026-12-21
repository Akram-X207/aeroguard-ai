
import cv2
import time
import mediapipe as mp

from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import drawing_utils

from modules.person_tracking import PersonTracker
from modules.gesture_detection import GestureDetector


# --------------------------------------------------
# MODEL PATHS
# --------------------------------------------------

HAND_MODEL = "models/hand_landmarker.task"
POSE_MODEL = "models/pose_landmarker_lite.task"

MAX_POSES = 6


# --------------------------------------------------
# INITIALIZE MODELS
# --------------------------------------------------

print("Loading AeroGuard AI multi-person visual system...")

tracker = PersonTracker()
gesture_detector = GestureDetector()

hand_options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=HAND_MODEL
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

pose_options = vision.PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=POSE_MODEL
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=MAX_POSES
)


# --------------------------------------------------
# LANDMARK ASSOCIATION HELPERS
# --------------------------------------------------

def get_pose_center(pose_landmarks):
    """
    Get the approximate torso center of a pose.
    Returns normalized x, y coordinates.
    """

    indices = [11, 12, 23, 24]
    points = []

    for index in indices:
        landmark = pose_landmarks[index]

        if landmark.visibility >= 0.3:
            points.append((landmark.x, landmark.y))

    if not points:
        return None

    center_x = sum(p[0] for p in points) / len(points)
    center_y = sum(p[1] for p in points) / len(points)

    return center_x, center_y


def point_inside_bbox(point, bbox, frame_width, frame_height):
    """
    Check whether a normalized landmark point
    falls inside a pixel-based person bounding box.
    """

    if point is None:
        return False

    x = point[0] * frame_width
    y = point[1] * frame_height

    x1, y1, x2, y2 = bbox

    return x1 <= x <= x2 and y1 <= y <= y2


def associate_poses_with_people(
    pose_result,
    people,
    frame_width,
    frame_height
):
    """
    Assign each pose to at most one tracked person.

    Uses torso center and bounding-box containment.
    """

    assignments = {
        person["id"]: None
        for person in people
    }

    candidates = []

    for pose_index, pose_landmarks in enumerate(
        pose_result.pose_landmarks
    ):

        center = get_pose_center(pose_landmarks)

        if center is None:
            continue

        matching_people = []

        for person in people:

            if point_inside_bbox(
                center,
                person["bbox"],
                frame_width,
                frame_height
            ):

                x1, y1, x2, y2 = person["bbox"]

                box_center_x = (x1 + x2) / 2
                box_center_y = (y1 + y2) / 2

                box_width = max(x2 - x1, 1)
                box_height = max(y2 - y1, 1)

                dx = (
                    center[0] * frame_width - box_center_x
                ) / box_width

                dy = (
                    center[1] * frame_height - box_center_y
                ) / box_height

                distance = dx * dx + dy * dy

                matching_people.append(
                    (distance, person["id"])
                )

        if matching_people:

            matching_people.sort(key=lambda item: item[0])

            candidates.append(
                (
                    matching_people[0][0],
                    pose_index,
                    matching_people[0][1]
                )
            )

    # Assign closest matching pose/person pairs first.
    candidates.sort(key=lambda item: item[0])

    used_poses = set()
    used_people = set()

    for distance, pose_index, person_id in candidates:

        if pose_index in used_poses:
            continue

        if person_id in used_people:
            continue

        assignments[person_id] = (
            pose_result.pose_landmarks[pose_index]
        )

        used_poses.add(pose_index)
        used_people.add(person_id)

    return assignments


def associate_hands_with_people(
    hand_result,
    people,
    frame_width,
    frame_height
):
    """
    Associate each detected hand with a person
    using the hand wrist landmark.
    """

    assignments = {
        person["id"]: {
            "hands": [],
            "labels": []
        }
        for person in people
    }

    hands = hand_result.hand_landmarks
    handedness = hand_result.handedness

    for index, hand in enumerate(hands):

        wrist = hand[0]

        wrist_point = (wrist.x, wrist.y)

        matching_people = []

        for person in people:

            if point_inside_bbox(
                wrist_point,
                person["bbox"],
                frame_width,
                frame_height
            ):

                x1, y1, x2, y2 = person["bbox"]

                box_width = max(x2 - x1, 1)
                box_height = max(y2 - y1, 1)

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                dx = (
                    wrist.x * frame_width - center_x
                ) / box_width

                dy = (
                    wrist.y * frame_height - center_y
                ) / box_height

                distance = dx * dx + dy * dy

                matching_people.append(
                    (distance, person["id"])
                )

        if not matching_people:
            continue

        matching_people.sort(key=lambda item: item[0])

        person_id = matching_people[0][1]

        label = "Unknown"

        if index < len(handedness) and handedness[index]:

            label = handedness[index][0].category_name

        assignments[person_id]["hands"].append(hand)
        assignments[person_id]["labels"].append(label)

    return assignments


# --------------------------------------------------
# CAMERA
# --------------------------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    raise SystemExit

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# --------------------------------------------------
# MAIN MULTI-PERSON PIPELINE
# --------------------------------------------------

try:

    with vision.HandLandmarker.create_from_options(
        hand_options
    ) as hands, vision.PoseLandmarker.create_from_options(
        pose_options
    ) as pose:

        print("Multi-person visual monitoring started.")
        print("Press Q to quit.")

        previous_time = time.time()

        while True:

            success, frame = cap.read()

            if not success:
                print("Camera frame could not be read.")
                break

            frame = cv2.flip(frame, 1)

            frame_height, frame_width = frame.shape[:2]

            # 1. TRACK ALL PEOPLE
            output_frame, people = tracker.track(frame)

            # 2. MEDIAPIPE INPUT
            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.monotonic() * 1000)

            # 3. DETECT HANDS
            hand_result = hands.detect_for_video(
                mp_image,
                timestamp
            )

            # 4. DETECT MULTIPLE BODY POSES
            pose_result = pose.detect_for_video(
                mp_image,
                timestamp
            )

            # 5. DRAW ALL BODY LANDMARKS
            if pose_result.pose_landmarks:

                for pose_landmarks in pose_result.pose_landmarks:

                    drawing_utils.draw_landmarks(
                        image=output_frame,
                        landmark_list=pose_landmarks,
                        connections=vision.PoseLandmarksConnections.POSE_LANDMARKS
                    )

            # 6. DRAW ALL HAND LANDMARKS
            if hand_result.hand_landmarks:

                for hand_landmarks in hand_result.hand_landmarks:

                    drawing_utils.draw_landmarks(
                        image=output_frame,
                        landmark_list=hand_landmarks,
                        connections=vision.HandLandmarksConnections.HAND_CONNECTIONS
                    )

            # 7. ASSOCIATE POSES AND HANDS WITH TRACKED PEOPLE
            pose_assignments = associate_poses_with_people(
                pose_result,
                people,
                frame_width,
                frame_height
            )

            hand_assignments = associate_hands_with_people(
                hand_result,
                people,
                frame_width,
                frame_height
            )

            # 8. ANALYSE EACH PERSON INDEPENDENTLY
            active_person_ids = set()
            person_results = []

            for person in people:

                person_id = person["id"]
                active_person_ids.add(person_id)

                person_pose = pose_assignments.get(person_id)

                person_hands = hand_assignments[person_id]

                result = gesture_detector.analyze_person(
                    person_id=person_id,
                    hand_landmarks=person_hands["hands"],
                    handedness_labels=person_hands["labels"],
                    pose_landmarks=person_pose
                )

                person_results.append(result)

            # 9. CLEAN UP OLD PERSON STATES
            gesture_detector.cleanup_people(
                active_person_ids,
                timeout=10.0
            )

            # 10. DASHBOARD HEADER
            y = 30

            cv2.putText(
                output_frame,
                "AEROGUARD AI - MULTI-PERSON MONITORING",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            y += 35

            cv2.putText(
                output_frame,
                f"Tracked People: {len(people)}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            y += 30

            cv2.putText(
                output_frame,
                f"Bodies Detected: {len(pose_result.pose_landmarks)}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2
            )

            y += 35

            # 11. DISPLAY EACH PERSON'S RESULTS
            for result in person_results:

                person_id = result["person_id"]

                posture = result["posture"]["posture"]

                person_line = (
                    f"PERSON {person_id} | {posture}"
                )

                cv2.putText(
                    output_frame,
                    person_line,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 255, 0),
                    2
                )

                y += 25

                if result["posture"]["possible_fall"]:

                    cv2.putText(
                        output_frame,
                        f"WARNING: PERSON {person_id} POSSIBLE FALL",
                        (30, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (0, 0, 255),
                        2
                    )

                    y += 25

                for hand in result["hands"]:

                    hand_line = (
                        f"  {hand['hand']} | "
                        f"{hand['gesture']} | "
                        f"Raised: {hand['raised']} | "
                        f"Wave: {hand['waving']}"
                    )

                    cv2.putText(
                        output_frame,
                        hand_line,
                        (30, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (0, 255, 255),
                        1
                    )

                    y += 22

                    if hand["help_signal"]:

                        cv2.putText(
                            output_frame,
                            f"WARNING: PERSON {person_id} POSSIBLE HELP SIGNAL",
                            (30, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (0, 0, 255),
                            2
                        )

                        y += 24

                for event in result["events"]:

                    print(event)

                y += 8

                # Avoid drawing status text outside the frame.
                if y > frame_height - 50:
                    break

            # 12. FPS
            current_time = time.time()

            fps = 1 / max(
                current_time - previous_time,
                0.001
            )

            previous_time = current_time

            cv2.putText(
                output_frame,
                f"FPS: {fps:.1f}",
                (20, frame_height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "AeroGuard AI - Multi-Person Visual Monitoring",
                output_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Multi-person visual monitoring stopped.")
