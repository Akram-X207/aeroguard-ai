"""
Unit tests for modules/object_detection.py (no camera or YOLO weights needed).
Run: python test_object_detection.py
"""
import unittest
import numpy as np

from modules.object_detection import (
    EVENT_NONE,
    EVENT_SHARP_OBJECT,
    SharpObjectConfig,
    SharpObjectDetector,
)

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
GOOD_SCISSORS = (76, 0.68, (200.0, 180.0, 290.0, 260.0))  # ~2.3% area
GOOD_KNIFE = (43, 0.55, (120.0, 200.0, 240.0, 245.0))     # ~1.8% area
HUGE_FP = (43, 0.80, (10.0, 10.0, 620.0, 460.0))          # ~90% area -> reject
TINY_FP = (76, 0.80, (100.0, 100.0, 105.0, 105.0))        # <0.05% area -> reject
LOW_CONF = (43, 0.15, (200.0, 180.0, 290.0, 260.0))       # below 0.35 -> reject
WRONG_CLASS = (0, 0.95, (100.0, 100.0, 300.0, 400.0))     # person class -> ignore


class MockPredictor:
    def __init__(self):
        self.boxes = []
        self.calls = 0

    def __call__(self, frame):
        self.calls += 1
        return list(self.boxes)


def make_detector():
    pred = MockPredictor()
    cfg = SharpObjectConfig(
        check_interval=0.25,
        window_seconds=2.0,
        confirm_seconds=1.2,
        min_confirm_hits=3,
        min_hit_ratio=0.50,
        max_gap_seconds=1.0,
        clear_seconds=3.0,
    )
    return SharpObjectDetector(cfg=cfg, predict_fn=pred), pred


class TestSharpObjectDetector(unittest.TestCase):
    def test_empty_scene_never_alerts(self):
        det, _ = make_detector()
        t = 100.0
        for _ in range(20):
            t += 0.25
            res = det.update(FRAME, now=t)
            self.assertFalse(res.detected)
            self.assertEqual(res.event, EVENT_NONE)
            self.assertIsNone(res.to_observation())

    def test_single_frame_lookalike_is_ignored(self):
        det, pred = make_detector()
        t = 100.0
        for _ in range(4):
            t += 0.25
            det.update(FRAME, now=t)
        pred.boxes = [GOOD_KNIFE]
        t += 0.25
        res = det.update(FRAME, now=t)
        self.assertTrue(res.raw_detected)
        self.assertFalse(res.detected)
        pred.boxes = []
        for _ in range(8):
            t += 0.25
            res = det.update(FRAME, now=t)
            self.assertFalse(res.detected)

    def test_geometry_confidence_and_class_filtering(self):
        det, pred = make_detector()
        pred.boxes = [HUGE_FP, TINY_FP, LOW_CONF, WRONG_CLASS]
        t = 100.0
        for _ in range(10):
            t += 0.25
            res = det.update(FRAME, now=t)
            self.assertFalse(res.raw_detected)
            self.assertFalse(res.detected)
            self.assertEqual(len(res.detections), 0)

    def test_sustained_detection_confirms_after_persistence(self):
        det, pred = make_detector()
        t = 100.0
        for _ in range(4):
            t += 0.25
            det.update(FRAME, now=t)

        pred.boxes = [GOOD_SCISSORS]
        confirmed_at = None
        for i in range(10):
            t += 0.25
            res = det.update(FRAME, now=t)
            if res.detected and confirmed_at is None:
                confirmed_at = i * 0.25
        self.assertIsNotNone(confirmed_at)
        self.assertGreaterEqual(confirmed_at, 1.2)
        self.assertEqual(res.event, EVENT_SHARP_OBJECT)
        self.assertEqual(res.label, "scissors")

    def test_flicker_tolerant_confirmation(self):
        det, pred = make_detector()
        t = 100.0
        pattern = [True, True, False, True, True, True, True]
        res = None
        for present in pattern:
            pred.boxes = [GOOD_KNIFE] if present else []
            t += 0.25
            res = det.update(FRAME, now=t)
        self.assertTrue(res.detected)
        self.assertEqual(res.label, "knife")

    def test_isolated_glitches_beyond_max_gap_never_confirm(self):
        det, pred = make_detector()
        t = 100.0
        for _ in range(4):
            pred.boxes = [GOOD_KNIFE]
            t += 0.25
            res = det.update(FRAME, now=t)
            self.assertFalse(res.detected)
            pred.boxes = []
            for _ in range(5):  # 1.25s empty > max_gap_seconds
                t += 0.25
                res = det.update(FRAME, now=t)
                self.assertFalse(res.detected)

    def test_clears_after_recovery_period(self):
        det, pred = make_detector()
        pred.boxes = [GOOD_SCISSORS]
        t = 100.0
        for _ in range(7):
            t += 0.25
            res = det.update(FRAME, now=t)
        self.assertTrue(res.detected)

        pred.boxes = []
        # Still held before clear_seconds (3.0s)
        for _ in range(8):  # 2.0s
            t += 0.25
            res = det.update(FRAME, now=t)
        self.assertTrue(res.detected)

        # Clears once >= 3.0s elapsed
        for _ in range(6):  # +1.5s -> 3.5s total
            t += 0.25
            res = det.update(FRAME, now=t)
        self.assertFalse(res.detected)
        self.assertEqual(res.event, EVENT_NONE)

    def test_person_id_association(self):
        det, pred = make_detector()
        people = [
            {"id": 1, "bbox": [10, 50, 120, 420]},
            {"id": 2, "bbox": [170, 80, 340, 450]},
        ]
        pred.boxes = [GOOD_SCISSORS]  # centered at (245, 220) -> Person_2
        t = 100.0
        for _ in range(7):
            t += 0.25
            res = det.update(FRAME, now=t, people=people)
        self.assertTrue(res.detected)
        self.assertEqual(res.person_id, "Person_2")
        obs = res.to_observation("2026-12-13T12:00:00")
        self.assertEqual(obs["person_id"], "Person_2")
        self.assertEqual(obs["source"], "object_detection")
        self.assertEqual(obs["event"], EVENT_SHARP_OBJECT)
        self.assertNotIn("weapon confirmed", obs["evidence_summary"].lower())

    def test_unhealthy_camera_suppresses_detections(self):
        det, pred = make_detector()
        pred.boxes = [GOOD_SCISSORS]
        t = 100.0
        for _ in range(7):
            t += 0.25
            det.update(FRAME, now=t, sensor_healthy=True)
        t += 0.25
        res = det.update(FRAME, now=t, sensor_healthy=False)
        self.assertFalse(res.detected)
        self.assertFalse(res.sensor_healthy)
        self.assertIsNone(res.to_observation())

    def test_cpu_check_interval_throttling(self):
        det, pred = make_detector()
        pred.boxes = [GOOD_SCISSORS]
        det.update(FRAME, now=100.0)
        res_skip = det.update(FRAME, now=100.05)
        self.assertTrue(res_skip.skipped)
        self.assertEqual(pred.calls, 1)
        res_run = det.update(FRAME, now=100.30)
        self.assertFalse(res_run.skipped)
        self.assertEqual(pred.calls, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
