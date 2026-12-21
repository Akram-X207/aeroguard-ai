"""Landmark-to-person bounding-box association helpers."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


def point_to_bbox_distance(
    px: float,
    py: float,
    bbox: Sequence[float],
    frame_width: int,
    frame_height: int,
) -> float:
    x1, y1, x2, y2 = bbox
    x = px * frame_width
    y = py * frame_height
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return math.hypot(dx / max(frame_width, 1), dy / max(frame_height, 1))


def associate_pose_to_people(
    pose_landmarks: Sequence,
    people: Sequence[dict],
    frame_shape: Sequence[int],
    max_distance: float = 0.18,
) -> Dict[str, Optional[object]]:
    height, width = frame_shape[:2]
    assignments: Dict[str, Optional[object]] = {str(p["id"]): None for p in people}
    used_poses = set()

    for person in people:
        bbox = person.get("bbox")
        if not bbox:
            continue

        best_index = None
        best_distance = float("inf")

        for pose_index, pose in enumerate(pose_landmarks):
            if pose_index in used_poses or len(pose) <= 12:
                continue
            # Prefer torso anchor when hips are visible; fall back to shoulders/nose
            # for close-up seated cockpit views.
            torso_pts = [pose[i] for i in (11, 12, 23, 24) if len(pose) > i]
            if len(torso_pts) == 4 and all(getattr(pt, "visibility", 0.0) >= 0.25 for pt in torso_pts):
                anchor_pts = torso_pts
            else:
                upper_pts = [pose[i] for i in (0, 11, 12) if len(pose) > i]
                if len(upper_pts) < 3 or any(getattr(pt, "visibility", 0.0) < 0.25 for pt in upper_pts):
                    continue
                anchor_pts = upper_pts

            anchor_x = sum(pt.x for pt in anchor_pts) / len(anchor_pts)
            anchor_y = sum(pt.y for pt in anchor_pts) / len(anchor_pts)
            distance = point_to_bbox_distance(anchor_x, anchor_y, bbox, width, height)
            if distance < best_distance:
                best_distance = distance
                best_index = pose_index

        if best_index is not None and best_distance <= max_distance:
            assignments[str(person["id"])] = pose_landmarks[best_index]
            used_poses.add(best_index)

    return assignments


def associate_hands_to_people(
    hand_landmarks: Sequence,
    handedness: Sequence,
    people: Sequence[dict],
    frame_shape: Sequence[int],
    max_distance: float = 0.18,
) -> Dict[str, Dict[str, List]]:
    height, width = frame_shape[:2]
    assignments: Dict[str, Dict[str, List]] = {
        str(p["id"]): {"hands": [], "handedness": []} for p in people
    }

    for hand_index, hand in enumerate(hand_landmarks):
        if not hand:
            continue
        wrist = hand[0]
        best_person_id = None
        best_distance = float("inf")

        for person in people:
            bbox = person.get("bbox")
            if not bbox:
                continue
            distance = point_to_bbox_distance(wrist.x, wrist.y, bbox, width, height)
            if distance < best_distance:
                best_distance = distance
                best_person_id = str(person["id"])

        if best_person_id is not None and best_distance <= max_distance:
            assignments[best_person_id]["hands"].append(hand)
            label_list = handedness[hand_index] if hand_index < len(handedness) else []
            assignments[best_person_id]["handedness"].append(label_list)

    return assignments

