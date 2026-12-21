
import math
import time
from collections import deque


class GestureDetector:

    def __init__(self):
        # Each person's gesture state is stored separately.
        self.person_states = {}

        self.help_hold_seconds = 2.0
        self.signal_for_help_hold_seconds = 1.5
        self.fall_confirm_seconds = 1.5
        self.slump_confirm_seconds = 3.0

    # --------------------------------------------------
    # CREATE / RETRIEVE INDIVIDUAL PERSON STATE
    # --------------------------------------------------

    def get_person_state(self, person_id):

        if person_id not in self.person_states:

            self.person_states[person_id] = {
                "wave_history": {
                    "Left": deque(maxlen=20),
                    "Right": deque(maxlen=20),
                    "Unknown": deque(maxlen=20)
                },
                "help_start": {
                    "Left": None,
                    "Right": None,
                    "Unknown": None
                },
                "signal_for_help_start": {
                    "Left": None,
                    "Right": None,
                    "Unknown": None
                },
                "fall_start": None,
                "slump_start": None,
                "last_seen": time.monotonic()
            }

        state = self.person_states[person_id]
        state["last_seen"] = time.monotonic()

        return state

    # --------------------------------------------------
    # CLEAN UP PEOPLE WHO HAVE DISAPPEARED
    # --------------------------------------------------

    def cleanup_people(self, active_person_ids, timeout=10.0):

        now = time.monotonic()

        for person_id in list(self.person_states.keys()):

            state = self.person_states[person_id]

            if (
                person_id not in active_person_ids
                and now - state["last_seen"] > timeout
            ):
                del self.person_states[person_id]

    # --------------------------------------------------
    # BASIC GEOMETRY
    # --------------------------------------------------

    @staticmethod
    def distance(a, b):

        return math.sqrt(
            (a.x - b.x) ** 2 +
            (a.y - b.y) ** 2
        )

    @staticmethod
    def angle_from_vertical(a, b):

        dx = b.x - a.x
        dy = b.y - a.y

        return abs(math.degrees(math.atan2(dx, dy)))

    # --------------------------------------------------
    # FINGER DETECTION
    # --------------------------------------------------

    def analyze_fingers(self, hand):
        """Rotation-invariant finger extension analysis using wrist-to-joint ratios."""
        wrist = hand[0]
        index_mcp = hand[5]
        pinky_mcp = hand[17]
        palm_width = self.distance(index_mcp, pinky_mcp)

        fingers = {
            "thumb": False,
            "index": False,
            "middle": False,
            "ring": False,
            "little": False
        }

        finger_pairs = {
            "index": (8, 6),
            "middle": (12, 10),
            "ring": (16, 14),
            "little": (20, 18)
        }

        for name, (tip, pip) in finger_pairs.items():
            tip_dist = self.distance(hand[tip], wrist)
            pip_dist = self.distance(hand[pip], wrist)
            fingers[name] = tip_dist > (pip_dist * 1.12)

        thumb_tip = hand[4]
        thumb_distance = self.distance(thumb_tip, index_mcp)
        fingers["thumb"] = (
            palm_width > 0
            and thumb_distance > palm_width * 0.55
        )

        # Universal Signal for Help: thumb tucked toward ring/pinky MCP while
        # the four fingers are folded over the palm.
        ring_mcp = hand[13]
        thumb_tucked = (
            palm_width > 0
            and self.distance(thumb_tip, ring_mcp) < palm_width * 0.65
        )
        four_folded = not any(
            fingers[k] for k in ("index", "middle", "ring", "little")
        )

        extended_count = sum(fingers.values())

        if thumb_tucked and four_folded:
            gesture = "SIGNAL_FOR_HELP_POSE"
        elif extended_count >= 4:
            gesture = "OPEN_PALM"
        elif extended_count <= 1:
            gesture = "CLOSED_FIST"
        else:
            gesture = "PARTIALLY_OPEN_HAND"

        return fingers, gesture

    # --------------------------------------------------
    # WAVING DETECTION — PER PERSON AND HAND
    # --------------------------------------------------

    def detect_wave(self, hand, label, state, now):
        """Require both horizontal excursion AND direction reversals to avoid pan false positives."""
        history = state["wave_history"][label]

        wrist = hand[0]
        history.append((now, wrist.x))

        recent = [
            x for t, x in history
            if now - t <= 1.2
        ]

        if len(recent) < 7:
            return False

        movement_range = max(recent) - min(recent)
        if movement_range <= 0.12:
            return False

        # Count meaningful horizontal direction reversals.
        reversals = 0
        last_dir = 0
        min_step = 0.015
        for i in range(1, len(recent)):
            dx = recent[i] - recent[i - 1]
            if abs(dx) < min_step:
                continue
            cur_dir = 1 if dx > 0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir

        return reversals >= 2

    # --------------------------------------------------
    # HAND ANALYSIS — FOR ONE PERSON
    # --------------------------------------------------

    def analyze_hands(
        self,
        hand_landmarks,
        handedness_labels,
        pose_landmarks,
        state,
        now
    ):

        output = []
        detected_labels = set()

        for i, hand in enumerate(hand_landmarks):

            label = "Unknown"

            if (
                i < len(handedness_labels)
                and handedness_labels[i] in
                ("Left", "Right")
            ):
                label = handedness_labels[i]

            detected_labels.add(label)

            fingers, gesture = self.analyze_fingers(hand)

            # Match the hand to the same person's body pose.
            raised = False

            if pose_landmarks is not None:
                if label == "Left":
                    pairs = [(15, 11)]
                elif label == "Right":
                    pairs = [(16, 12)]
                else:
                    # Unknown handedness: pick whichever visible wrist is closest to the hand wrist.
                    hw = hand[0]
                    cands = [
                        (self.distance(hw, pose_landmarks[wi]), wi, si)
                        for wi, si in ((15, 11), (16, 12))
                        if pose_landmarks[wi].visibility > 0.5 and pose_landmarks[si].visibility > 0.5
                    ]
                    pairs = [(min(cands)[1], min(cands)[2])] if cands else []

                for wrist_index, shoulder_index in pairs:
                    wrist = pose_landmarks[wrist_index]
                    shoulder = pose_landmarks[shoulder_index]
                    if wrist.visibility > 0.5 and shoulder.visibility > 0.5:
                        raised = wrist.y < shoulder.y

            waving = self.detect_wave(
                hand,
                label,
                state,
                now
            )

            # HELP signal: raised open palm held for 2 seconds.
            if raised and gesture == "OPEN_PALM":

                if state["help_start"][label] is None:
                    state["help_start"][label] = now

                help_signal = (
                    now - state["help_start"][label]
                    >= self.help_hold_seconds
                )

            else:

                state["help_start"][label] = None
                help_signal = False

            # Universal Signal for Help (thumb tucked under closed fingers) held 1.5s.
            if gesture == "SIGNAL_FOR_HELP_POSE":
                if state["signal_for_help_start"][label] is None:
                    state["signal_for_help_start"][label] = now
                signal_for_help = (
                    now - state["signal_for_help_start"][label]
                    >= self.signal_for_help_hold_seconds
                )
            else:
                state["signal_for_help_start"][label] = None
                signal_for_help = False

            output.append({
                "hand": label,
                "raised": raised,
                "gesture": gesture,
                "waving": waving,
                "help_signal": help_signal,
                "signal_for_help": signal_for_help,
                "fingers": fingers
            })

        # Reset timers for hands that are no longer visible.
        for label in state["help_start"]:

            if label not in detected_labels:
                state["help_start"][label] = None
                state["signal_for_help_start"][label] = None

        return output

    # --------------------------------------------------
    # POSTURE AND FALL DETECTION — FOR ONE PERSON
    # --------------------------------------------------

    def analyze_posture(
        self,
        pose_landmarks,
        state,
        now
    ):

        if pose_landmarks is None:

            state["fall_start"] = None
            state["slump_start"] = None

            return {
                "posture": "BODY_NOT_DETECTED",
                "possible_fall": False,
                "possible_incapacitation": False,
            }

        p = pose_landmarks

        nose = p[0]
        left_shoulder = p[11]
        right_shoulder = p[12]

        left_hip = p[23]
        right_hip = p[24]

        left_knee = p[25]
        right_knee = p[26]

        full_body_points = [
            left_shoulder,
            right_shoulder,
            left_hip,
            right_hip,
            left_knee,
            right_knee
        ]

        # Seated cockpit fallback: when hips/knees are occluded by a desk/panel,
        # assess upper-body posture using shoulders + nose only.
        if any(point.visibility < 0.5 for point in full_body_points):
            state["fall_start"] = None
            upper_ok = (
                left_shoulder.visibility >= 0.45
                and right_shoulder.visibility >= 0.45
                and nose.visibility >= 0.45
            )
            if not upper_ok:
                state["slump_start"] = None
                return {
                    "posture": "LOW_VISIBILITY",
                    "possible_fall": False,
                    "possible_incapacitation": False,
                }

            sh_mid_x = 0.5 * (left_shoulder.x + right_shoulder.x)
            sh_mid_y = 0.5 * (left_shoulder.y + right_shoulder.y)
            sh_width = max(abs(right_shoulder.x - left_shoulder.x), 1e-4)
            head_drop_ratio = (sh_mid_y - nose.y) / sh_width
            sh_tilt_deg = abs(math.degrees(math.atan2(
                right_shoulder.y - left_shoulder.y,
                max(abs(right_shoulder.x - left_shoulder.x), 1e-4)
            )))

            slumped = head_drop_ratio < 0.22 or sh_tilt_deg > 28.0
            if slumped:
                if state["slump_start"] is None:
                    state["slump_start"] = now
            else:
                state["slump_start"] = None

            possible_incap = (
                state["slump_start"] is not None
                and (now - state["slump_start"]) >= self.slump_confirm_seconds
            )
            if possible_incap:
                posture = "POSSIBLE_INCAPACITATION"
            elif slumped:
                posture = "SLUMPED_OR_HEAD_DOWN"
            elif abs(nose.x - sh_mid_x) > sh_width * 0.45:
                posture = "SEATED_LEANING"
            else:
                posture = "SEATED_UPRIGHT"

            return {
                "posture": posture,
                "torso_angle": round(sh_tilt_deg, 1),
                "head_drop_ratio": round(head_drop_ratio, 2),
                "possible_fall": False,
                "possible_incapacitation": possible_incap,
                "mode": "seated_upper_body",
            }

        state["slump_start"] = None

        shoulder_x = (
            left_shoulder.x + right_shoulder.x
        ) / 2

        shoulder_y = (
            left_shoulder.y + right_shoulder.y
        ) / 2

        hip_x = (
            left_hip.x + right_hip.x
        ) / 2

        hip_y = (
            left_hip.y + right_hip.y
        ) / 2

        knee_y = (
            left_knee.y + right_knee.y
        ) / 2

        shoulder = type("Point", (), {
            "x": shoulder_x,
            "y": shoulder_y
        })()

        hip = type("Point", (), {
            "x": hip_x,
            "y": hip_y
        })()

        torso_angle = self.angle_from_vertical(
            shoulder,
            hip
        )

        if torso_angle > 35:
            posture = "LEANING"

        elif hip_y > knee_y - 0.05:
            posture = "SITTING_OR_CROUCHED"

        else:
            posture = "STANDING"

        horizontal_torso = (
            torso_angle > 60
            and abs(shoulder_y - hip_y) < 0.20
        )

        if horizontal_torso:

            if state["fall_start"] is None:
                state["fall_start"] = now

        else:
            state["fall_start"] = None

        possible_fall = (
            state["fall_start"] is not None
            and now - state["fall_start"]
            >= self.fall_confirm_seconds
        )

        if possible_fall:
            posture = "POSSIBLE_FALL_OR_COLLAPSE"

        return {
            "posture": posture,
            "torso_angle": round(torso_angle, 1),
            "possible_fall": possible_fall,
            "possible_incapacitation": False,
            "mode": "full_body",
        }

    # --------------------------------------------------
    # MAIN MULTI-PERSON ANALYSIS FUNCTION
    # --------------------------------------------------

    def analyze_person(
        self,
        person_id,
        hand_landmarks,
        handedness_labels,
        pose_landmarks
    ):

        now = time.monotonic()

        state = self.get_person_state(person_id)

        hand_data = self.analyze_hands(
            hand_landmarks,
            handedness_labels,
            pose_landmarks,
            state,
            now
        )

        posture_data = self.analyze_posture(
            pose_landmarks,
            state,
            now
        )

        events = []

        for hand in hand_data:

            prefix = f"PERSON_{person_id}_{hand['hand']}"

            if hand["raised"]:
                events.append(f"{prefix}_HAND_RAISED")

            if hand["waving"]:
                events.append(f"{prefix}_HAND_WAVING")

            if hand["gesture"] == "OPEN_PALM":
                events.append(f"{prefix}_OPEN_PALM")

            if hand["gesture"] == "CLOSED_FIST":
                events.append(f"{prefix}_CLOSED_FIST")

            if hand["help_signal"]:
                events.append(
                    f"{prefix}_POSSIBLE_HELP_SIGNAL"
                )

            if hand.get("signal_for_help"):
                events.append(
                    f"{prefix}_SIGNAL_FOR_HELP"
                )

        if posture_data["possible_fall"]:
            events.append(
                f"PERSON_{person_id}_POSSIBLE_FALL_OR_COLLAPSE"
            )
        elif posture_data.get("possible_incapacitation"):
            events.append(
                f"PERSON_{person_id}_POSSIBLE_INCAPACITATION"
            )

        return {
            "person_id": person_id,
            "hands": hand_data,
            "posture": posture_data,
            "events": events
        }

    # --------------------------------------------------
    # LEGACY SINGLE-PERSON INTERFACE
    # --------------------------------------------------

    def analyze(self, hand_result, pose_result):

        hands = getattr(
            hand_result,
            "hand_landmarks",
            []
        )

        handedness = getattr(
            hand_result,
            "handedness",
            []
        )

        labels = []

        for item in handedness:
            if item:
                labels.append(item[0].category_name)
            else:
                labels.append("Unknown")

        pose = None

        poses = getattr(
            pose_result,
            "pose_landmarks",
            []
        )

        if poses:
            pose = poses[0]

        return self.analyze_person(
            person_id="legacy",
            hand_landmarks=hands,
            handedness_labels=labels,
            pose_landmarks=pose
        )
