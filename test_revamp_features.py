"""Unit tests covering AeroGuard AI revamp modules and bug fixes."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from aeroguard.simulator import SCENARIOS, run_scenario
from modules.alarm import get_alarm_wav_base64
from modules.audio_health import (
    AudioHealthConfig,
    AudioHealthMonitor,
    CLIPPING,
    NORMAL,
    SILENT_OR_DEAD,
)
from modules.face_recognition import (
    FaceRecognitionConfig,
    FaceRecognizer,
    STATUS_UNCONFIGURED,
)
from modules.fusion import FusionEngine
from modules.gesture_detection import GestureDetector
from modules.incident_recorder import IncidentRecorder


def _pt(x, y, vis=0.9):
    return SimpleNamespace(x=x, y=y, z=0.0, visibility=vis)


class TestRevampFeatures(unittest.TestCase):
    def test_empty_face_gallery_does_not_flag_unknown(self):
        cfg = FaceRecognitionConfig(check_interval=0.0)
        fr = FaceRecognizer(cfg=cfg, auto_load_gallery=False)
        emb = np.ones(128, dtype=np.float32)
        emb /= np.linalg.norm(emb)
        fr.extract_faces_and_features = lambda _f: [((100, 80, 200, 200), 0.95, emb)]

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = fr.update(frame, now=1.0, people=[{"id": 1, "bbox": [50, 50, 250, 400]}])
        self.assertEqual(res.unknown_count, 0)
        self.assertEqual(res.matches[0].status, STATUS_UNCONFIGURED)
        self.assertEqual(res.to_fusion_results(), [])

    def test_multi_person_unattributed_audio_fuses_with_visual_object(self):
        fe = FusionEngine(cooldown_seconds=0.0)
        out = fe.update(
            visual_results=[
                {"id": 1, "posture": {}, "hands": []},
                {"id": 2, "posture": {}, "hands": [{"waving": True}]},
            ],
            audio_result={
                "distress_detected": True,
                "confidence": 0.80,
                "temporal_confirmation": True,
                "person_id": None,
            },
            object_results=[
                {"label": "knife", "confidence": 0.72, "temporal_confirmation": True, "person_id": "Person_2"}
            ],
        )
        self.assertEqual(out["system_level"], "CRITICAL")
        p2 = next(a for a in out["assessments"] if str(a["person_id"]) == "2")
        self.assertGreaterEqual(p2["source_count"], 3)

    def test_blurred_camera_discounts_visual_reliability(self):
        fe = FusionEngine(cooldown_seconds=0.0)
        normal = fe.update(
            object_results=[{"label": "knife", "confidence": 0.70, "temporal_confirmation": True, "person_id": 1}],
            camera_condition="NORMAL",
        )
        blurred = fe.update(
            object_results=[{"label": "knife", "confidence": 0.70, "temporal_confirmation": True, "person_id": 1}],
            camera_condition="BLURRED",
        )
        self.assertLess(blurred["assessments"][0]["risk_score"], normal["assessments"][0]["risk_score"])

    def test_obstructed_camera_suppresses_visual_but_keeps_audio(self):
        fe = FusionEngine(cooldown_seconds=0.0)
        out = fe.update(
            visual_results=[{"id": 1, "posture": {"possible_fall": True}, "hands": []}],
            object_results=[{"label": "knife", "confidence": 0.80, "temporal_confirmation": True, "person_id": 1}],
            audio_result={"distress_detected": True, "confidence": 0.75, "temporal_confirmation": True},
            camera_condition="OBSTRUCTED",
        )
        self.assertEqual(out["system_level"], "CONFIRM")
        self.assertEqual(out["assessments"][0]["sources"], ["audio"])

    def test_wave_requires_direction_reversals(self):
        gd = GestureDetector()
        st = gd.get_person_state("p1")
        # Linear pan from left to right -> should NOT trigger waving
        pan_detected = False
        for i in range(10):
            hand = [_pt(0.1 + i * 0.04, 0.5)] * 21
            pan_detected = gd.detect_wave(hand, "Right", st, now=1.0 + i * 0.08)
        self.assertFalse(pan_detected)

        # Oscillating wave -> SHOULD trigger waving
        st2 = gd.get_person_state("p2")
        xs = [0.2, 0.4, 0.2, 0.4, 0.2, 0.4, 0.2, 0.4]
        wave_detected = False
        for i, x in enumerate(xs):
            hand = [_pt(x, 0.5)] * 21
            wave_detected = gd.detect_wave(hand, "Right", st2, now=2.0 + i * 0.08)
        self.assertTrue(wave_detected)

    def test_seated_posture_detects_upright_and_incapacitation(self):
        gd = GestureDetector()
        st = gd.get_person_state("pilot")

        def make_pose(nose_y):
            pts = [_pt(0.5, 0.5, vis=0.1) for _ in range(33)]
            pts[0] = _pt(0.5, nose_y, vis=0.95)     # nose
            pts[11] = _pt(0.4, 0.5, vis=0.95)       # left shoulder
            pts[12] = _pt(0.6, 0.5, vis=0.95)       # right shoulder
            return pts

        upright = gd.analyze_posture(make_pose(0.32), st, now=1.0)
        self.assertEqual(upright["posture"], "SEATED_UPRIGHT")

        s1 = gd.analyze_posture(make_pose(0.48), st, now=2.0)
        self.assertEqual(s1["posture"], "SLUMPED_OR_HEAD_DOWN")
        s2 = gd.analyze_posture(make_pose(0.48), st, now=5.5)
        self.assertEqual(s2["posture"], "POSSIBLE_INCAPACITATION")
        self.assertTrue(s2["possible_incapacitation"])

    def test_audio_health_monitor_detects_silence_and_clipping(self):
        cfg = AudioHealthConfig(confirm_checks=2, recovery_seconds=2.0)
        cfg.alert_seconds = {**cfg.alert_seconds, SILENT_OR_DEAD: 1.0, CLIPPING: 1.0}
        mon = AudioHealthMonitor(cfg=cfg)
        silent = np.zeros(1600, dtype=np.float32)
        mon.update(silent, now=0.0)
        mon.update(silent, now=0.6)
        h = mon.update(silent, now=2.0)
        self.assertEqual(h.condition, SILENT_OR_DEAD)
        self.assertTrue(h.alert_active)

        clipped = np.full(1600, 1.0, dtype=np.float32)
        mon.update(clipped, now=3.0)
        hc = mon.update(clipped, now=4.5)
        self.assertEqual(hc.condition, CLIPPING)

        normal = 0.05 * np.sin(np.linspace(0, 20, 1600, dtype=np.float32))
        mon.update(normal, now=5.0)
        hn = mon.update(normal, now=5.5)
        self.assertEqual(hn.condition, NORMAL)

    def test_incident_recorder_sqlite_and_exports(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "incidents.db"
            rec_dir = Path(td) / "recs"
            rec = IncidentRecorder(db_path=db, recordings_dir=rec_dir)
            rec.push_frame(np.zeros((60, 80, 3), dtype=np.uint8))
            iid = rec.record_event(
                level="CRITICAL",
                message="Test alert",
                source="fusion",
                person_id="1",
                risk_score=0.95,
                signals=["AUDIO_DISTRESS", "POSSIBLE_SHARP_OBJECT"],
                save_snapshot=True,
            )
            items = rec.list_incidents()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["id"], iid)
            self.assertTrue(Path(items[0]["snapshot_path"]).is_file())
            self.assertTrue(rec.acknowledge(iid, "Verified"))
            self.assertTrue(rec.list_incidents()[0]["acknowledged"])
            self.assertIn("Test alert", rec.export_csv())
            self.assertIn("AUDIO_DISTRESS", rec.export_json())

    def test_all_scenarios_match_expected_levels(self):
        for sid, spec in SCENARIOS.items():
            out = run_scenario(sid)
            self.assertEqual(
                out["result"]["system_level"],
                spec.expected_level,
                msg=f"Scenario {sid} mismatch",
            )

    def test_alarm_base64_valid(self):
        b64 = get_alarm_wav_base64("ADVISORY")
        self.assertTrue(isinstance(b64, str) and len(b64) > 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)

