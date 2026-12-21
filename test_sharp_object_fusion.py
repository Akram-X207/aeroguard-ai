"""
End-to-end integration tests for SharpObjectDetector -> FusionEngine.
Run: python test_sharp_object_fusion.py
"""
import unittest
import numpy as np

from modules.fusion import FusionEngine
from modules.object_detection import SharpObjectConfig, SharpObjectDetector

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class TestSharpObjectFusion(unittest.TestCase):
    def _make_confirmed_detector(self, box, people):
        cfg = SharpObjectConfig(
            check_interval=0.25,
            window_seconds=2.0,
            confirm_seconds=1.2,
            min_confirm_hits=3,
            min_hit_ratio=0.50,
        )
        det = SharpObjectDetector(cfg=cfg, predict_fn=lambda f: [box])
        t = 100.0
        res = None
        for _ in range(7):
            t += 0.25
            res = det.update(FRAME, now=t, people=people)
        self.assertTrue(res.detected)
        return res

    def test_confirmed_sharp_object_alone_triggers_confirm(self):
        people = [{"id": 1, "bbox": [150, 80, 350, 450]}]
        res = self._make_confirmed_detector((76, 0.42, (200.0, 180.0, 290.0, 260.0)), people)
        fe = FusionEngine(cooldown_seconds=0.0)
        out = fe.update(
            visual_results=[{"id": 1, "posture": {}, "hands": []}],
            object_results=res.to_fusion_results(),
        )
        self.assertEqual(out["system_level"], "CONFIRM")
        self.assertEqual(len(out["assessments"]), 1)
        self.assertEqual(out["assessments"][0]["risk_score"], 0.40)

    def test_sharp_object_plus_help_signal_fuses_same_person_to_advisory(self):
        people = [{"id": 1, "bbox": [150, 80, 350, 450]}]
        res = self._make_confirmed_detector((43, 0.45, (200.0, 180.0, 290.0, 260.0)), people)
        self.assertEqual(res.person_id, "Person_1")
        fe = FusionEngine(cooldown_seconds=0.0)
        out = fe.update(
            visual_results=[{"id": 1, "posture": {}, "hands": [{"help_signal": True}]}],
            object_results=res.to_fusion_results(),
        )
        self.assertEqual(out["system_level"], "ADVISORY")
        self.assertEqual(len(out["assessments"]), 1)
        self.assertEqual(out["assessments"][0]["source_count"], 2)
        self.assertEqual(out["assessments"][0]["risk_score"], 0.75)

    def test_sharp_object_plus_help_plus_audio_escalates_to_critical(self):
        people = [{"id": 2, "bbox": [150, 80, 350, 450]}]
        res = self._make_confirmed_detector((43, 0.48, (200.0, 180.0, 290.0, 260.0)), people)
        fe = FusionEngine(cooldown_seconds=0.0)
        out = fe.update(
            visual_results=[{"id": 2, "posture": {}, "hands": [{"help_signal": True}]}],
            audio_result={"distress_detected": True, "confidence": 0.65, "person_id": 2},
            object_results=res.to_fusion_results(),
        )
        self.assertEqual(out["system_level"], "CRITICAL")
        self.assertEqual(out["assessments"][0]["source_count"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
