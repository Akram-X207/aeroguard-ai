
import cv2
import time
import numpy as np
import yaml

from pathlib import Path
from types import SimpleNamespace
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

try:
    import config as _cfg_mod
except ImportError:
    _cfg_mod = None


def _cfg(name, default):
    return getattr(_cfg_mod, name, default) if _cfg_mod is not None else default


class PersonTracker:

    def __init__(self, verbose=False):

        self.verbose = bool(verbose)
        print("Loading YOLO model...")

        model_path = str(_cfg("YOLO_MODEL_PATH", "yolo11n.pt"))
        self.model = YOLO(model_path)
        self.track_conf = float(_cfg("YOLO_TRACK_CONF", 0.20))
        self.track_iou = float(_cfg("YOLO_TRACK_IOU", 0.50))
        self.default_imgsz = int(_cfg("YOLO_TRACK_IMGSZ", 416))

        self.tracker_config = str(
            Path(__file__).with_name("bytetrack_custom.yaml")
        )
        with open(self.tracker_config, "r", encoding="utf-8") as f:
            self._tracker_args = SimpleNamespace(**yaml.safe_load(f))
        self._byte_tracker = BYTETracker(self._tracker_args)

        # Appearance memory
        self.person_memory = {}

        # ByteTrack ID -> stable project ID
        self.track_to_person = {}

        # Last time each internal track was detected
        self.track_last_seen = {}

        self.next_person_id = 1
        self.current_frame = 0

        # Keep appearance records for five minutes
        self.memory_timeout = float(_cfg("REID_MEMORY_TIMEOUT", 300.0))

        # Keep internal track mappings briefly after disappearance
        self.track_mapping_timeout = 15.0

        # Conservative appearance matching threshold
        self.appearance_threshold = float(_cfg("REID_APPEARANCE_THRESHOLD", 0.40))

        # EMA bounding-box smoothing
        self.smoothed_boxes = {}
        self.box_smoothing_alpha = 0.35

        print("AeroGuard AI Person Re-ID initialized.")

    def reset(self):
        self._byte_tracker = BYTETracker(self._tracker_args)
        self.person_memory.clear()
        self.track_to_person.clear()
        self.track_last_seen.clear()
        self.smoothed_boxes.clear()
        self.next_person_id = 1
        self.current_frame = 0

    def extract_appearance(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        height, width = frame.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        h, w = crop.shape[:2]

        torso = crop[
            int(h * 0.20):int(h * 0.85),
            int(w * 0.15):int(w * 0.85)
        ]

        if torso.size == 0:
            return None

        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

        histogram = cv2.calcHist(
            [hsv], [0, 1], None, [30, 32], [0, 180, 0, 256]
        )

        cv2.normalize(
            histogram, histogram, alpha=1, norm_type=cv2.NORM_L1
        )

        return histogram

    def appearance_distance(self, hist1, hist2):
        return cv2.compareHist(
            hist1, hist2, cv2.HISTCMP_BHATTACHARYYA
        )

    def create_new_id(self, internal_id):
        stable_id = self.next_person_id
        self.next_person_id += 1

        self.track_to_person[internal_id] = stable_id

        if self.verbose:
            print(f"NEW PERSON REGISTERED: Person {stable_id}")

        return stable_id

    def get_stable_id(self, internal_id, histogram, now):

        if internal_id in self.track_to_person:
            self.track_last_seen[internal_id] = now
            return self.track_to_person[internal_id]

        if histogram is None:
            if self.verbose:
                print("RE-ID FAILED: No appearance features extracted.")
            return self.create_new_id(internal_id)

        best_id = None
        best_distance = float("inf")

        if self.verbose:
            print("\n--- RE-ID COMPARISON STARTED ---")

        for person_id, memory in self.person_memory.items():

            elapsed = now - memory["last_seen"]

            if elapsed > self.memory_timeout:
                if self.verbose:
                    print(f"Person {person_id}: Memory expired")
                continue

            if memory["last_seen_frame"] == self.current_frame:
                continue

            distance = self.appearance_distance(
                histogram, memory["histogram"]
            )

            if self.verbose:
                print(
                    f"Person {person_id} | "
                    f"Distance: {distance:.4f} | "
                    f"Time away: {elapsed:.2f} seconds"
                )

            if distance < best_distance:
                best_distance = distance
                best_id = person_id

        if self.verbose:
            print(f"Best distance: {best_distance:.4f}")
            print(f"Allowed threshold: {self.appearance_threshold}")

        if best_id is not None and best_distance <= self.appearance_threshold:

            if self.verbose:
                print(f"RE-ID SUCCESS: Restored Person {best_id}")

            self.track_to_person[internal_id] = best_id
            self.track_last_seen[internal_id] = now

            return best_id

        if self.verbose:
            print("RE-ID FAILED: Creating a new person ID.")

        return self.create_new_id(internal_id)

    def smooth_bbox(self, internal_id, raw_box):

        current = np.array(raw_box, dtype=np.float32)

        previous = self.smoothed_boxes.get(internal_id)

        if previous is None:
            smoothed = current
        else:
            alpha = self.box_smoothing_alpha

            smoothed = (
                alpha * current +
                (1.0 - alpha) * previous
            )

        self.smoothed_boxes[internal_id] = smoothed

        return tuple(
            np.round(smoothed).astype(int).tolist()
        )

    def _process_tracked_persons(self, frame, track_rows, now, draw, output):
        people = []
        active_internal_ids = set()

        for row in track_rows:
            x1r, y1r, x2r, y2r = row[:4]
            internal_id = int(row[4])
            confidence = float(row[5])

            active_internal_ids.add(internal_id)
            raw_bbox = (int(x1r), int(y1r), int(x2r), int(y2r))
            bbox = self.smooth_bbox(internal_id, raw_bbox)
            x1, y1, x2, y2 = bbox

            if self.verbose:
                print(
                    f"DETECTION | Tracker ID: {internal_id} | "
                    f"Confidence: {confidence:.3f} | Box: {bbox}"
                )

            histogram = self.extract_appearance(frame, raw_bbox)
            stable_id = self.get_stable_id(internal_id, histogram, now)
            self.track_last_seen[internal_id] = now

            if histogram is not None:
                if stable_id in self.person_memory:
                    old_hist = self.person_memory[stable_id]["histogram"]
                    updated_hist = 0.8 * old_hist + 0.2 * histogram
                    cv2.normalize(
                        updated_hist,
                        updated_hist,
                        alpha=1,
                        norm_type=cv2.NORM_L1
                    )
                    histogram = updated_hist

                self.person_memory[stable_id] = {
                    "histogram": histogram,
                    "last_seen": now,
                    "last_seen_frame": self.current_frame
                }

            if draw:
                cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"Person {stable_id} | Track {internal_id} | {confidence:.2f}"
                cv2.putText(
                    output,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

            people.append({
                "id": stable_id,
                "tracker_id": internal_id,
                "bbox": bbox,
                "confidence": confidence
            })

        # Clean up expired tracker mappings and smoothing state
        for internal_id in list(self.track_to_person.keys()):
            if internal_id not in active_internal_ids:
                last_seen = self.track_last_seen.get(internal_id, now)
                if now - last_seen > self.track_mapping_timeout:
                    self.track_to_person.pop(internal_id, None)
                    self.track_last_seen.pop(internal_id, None)
                    self.smoothed_boxes.pop(internal_id, None)

        # Expire old appearance memories
        expired_ids = [
            person_id for person_id, memory in self.person_memory.items()
            if now - memory["last_seen"] > self.memory_timeout
        ]
        for person_id in expired_ids:
            del self.person_memory[person_id]
            if self.verbose:
                print(f"Appearance memory expired: Person {person_id}")

        return people

    def track_with_objects(self, frame, extra_classes=(43, 76), draw=False, imgsz=416):
        """
        Single-pass YOLO inference returning tracked people AND raw detections
        for extra_classes (e.g. knife=43, scissors=76) without running YOLO twice.
        """
        now = time.monotonic()
        self.current_frame += 1

        target_classes = [0] + [int(c) for c in extra_classes if int(c) != 0]
        extra_set = {int(c) for c in extra_classes if int(c) != 0}

        results = self.model.predict(
            source=frame,
            classes=target_classes,
            conf=self.track_conf,
            iou=self.track_iou,
            imgsz=imgsz,
            verbose=False
        )

        result = results[0] if results else None
        output = frame.copy() if draw else frame
        extra_detections = []
        track_rows = []

        if result is not None and result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()
            xyxy_arr = boxes.xyxy.cpu().numpy()

            person_mask = cls_arr == 0
            if np.any(person_mask):
                person_boxes = boxes[person_mask].cpu().numpy()
                track_rows = self._byte_tracker.update(person_boxes, frame)
            else:
                self._byte_tracker.update(boxes[person_mask].cpu().numpy(), frame)

            for box_xyxy, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                if cls_id in extra_set:
                    extra_detections.append((
                        int(cls_id),
                        float(conf),
                        tuple(float(v) for v in box_xyxy),
                    ))

        people = self._process_tracked_persons(frame, track_rows, now, draw, output)
        return output, people, extra_detections

    def track(self, frame, draw=True):
        output, people, _ = self.track_with_objects(
            frame,
            extra_classes=(),
            draw=draw,
            imgsz=self.default_imgsz
        )
        return output, people
