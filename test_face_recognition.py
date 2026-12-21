"""
Unit, enrolled-dataset & FusionEngine tests for modules/face_recognition.py.
Run: python test_face_recognition.py
"""
from pathlib import Path
import unittest
import cv2
import numpy as np

from modules.face_recognition import (
    FaceRecognitionConfig,
    FaceRecognizer,
    STATUS_KNOWN,
    STATUS_NO_FACE,
    STATUS_PENDING_UNKNOWN,
    STATUS_UNKNOWN,
    associate_face_to_person,
)
from modules.fusion import FusionEngine


def unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def make_stub_recognizer(detections_by_call):
    cfg = FaceRecognitionConfig(
        cosine_threshold=0.42,
        check_interval=0.0,
        unknown_confirm_hits=2,
        unknown_confirm_seconds=0.6,
        identity_hold_seconds=3.0,
    )
    fr = FaceRecognizer(cfg=cfg, auto_load_gallery=False)
    queue = list(detections_by_call)

    def fake_extract(frame):
        if not queue:
            return []
        return queue.pop(0)

    fr.extract_faces_and_features = fake_extract
    return fr


DUMMY_FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
PERSON_1 = [{"id": 1, "bbox": [100, 50, 340, 450]}]
FACE_BOX_1 = (170, 80, 260, 190)


class TestFaceRecognition(unittest.TestCase):
    def test_associate_face_to_person_upper_body_match(self):
        people = [
            {"id": 1, "bbox": [50, 40, 250, 440]},
            {"id": 2, "bbox": [360, 40, 580, 440]},
        ]
        self.assertEqual(associate_face_to_person((110, 70, 180, 160), people), 1)
        self.assertEqual(associate_face_to_person((430, 75, 500, 165), people), 2)
        self.assertIsNone(associate_face_to_person((280, 200, 330, 260), people))

    def test_enrolled_crew_member_confirms_immediately(self):
        pilot_emb = unit_vec(10)
        fr = make_stub_recognizer([[(FACE_BOX_1, 0.93, pilot_emb)]])
        fr.enroll_embedding("himank", "pilot", pilot_emb)

        res = fr.update(DUMMY_FRAME, now=10.0, people=PERSON_1)
        self.assertEqual(res.known_count, 1)
        self.assertEqual(res.unknown_count, 0)
        self.assertEqual(res.matches[0].status, STATUS_KNOWN)
        self.assertEqual(res.matches[0].identity, "himank")
        self.assertEqual(res.matches[0].role, "pilot")
        self.assertTrue(res.matches[0].is_known)

    def test_brief_head_turn_preserves_identity_then_falls_back_to_no_face(self):
        pilot_emb = unit_vec(10)
        fr = make_stub_recognizer([
            [(FACE_BOX_1, 0.92, pilot_emb)],
            [],
            [],
        ])
        fr.enroll_embedding("himank", "pilot", pilot_emb)

        r1 = fr.update(DUMMY_FRAME, now=10.0, people=PERSON_1)
        self.assertEqual(r1.matches[0].status, STATUS_KNOWN)

        r_hold = fr.update(DUMMY_FRAME, now=11.5, people=PERSON_1)
        self.assertEqual(r_hold.matches[0].status, STATUS_KNOWN)

        r_noface = fr.update(DUMMY_FRAME, now=14.0, people=PERSON_1)
        self.assertEqual(r_noface.matches[0].status, STATUS_NO_FACE)
        self.assertIsNone(r_noface.matches[0].is_known)
        self.assertEqual(r_noface.to_fusion_results(), [])

    def test_unknown_face_requires_temporal_confirmation_before_alerting(self):
        pilot_emb = unit_vec(10)
        impostor_emb = unit_vec(999)
        fr = make_stub_recognizer([
            [(FACE_BOX_1, 0.91, impostor_emb)],
            [(FACE_BOX_1, 0.90, impostor_emb)],
            [(FACE_BOX_1, 0.92, impostor_emb)],
        ])
        fr.enroll_embedding("himank", "pilot", pilot_emb)

        r1 = fr.update(DUMMY_FRAME, now=10.0, people=PERSON_1)
        self.assertEqual(r1.matches[0].status, STATUS_PENDING_UNKNOWN)
        self.assertEqual(r1.to_fusion_results(), [])

        r2 = fr.update(DUMMY_FRAME, now=10.3, people=PERSON_1)
        self.assertEqual(r2.matches[0].status, STATUS_PENDING_UNKNOWN)

        r3 = fr.update(DUMMY_FRAME, now=10.7, people=PERSON_1)
        self.assertEqual(r3.unknown_count, 1)
        self.assertEqual(r3.matches[0].status, STATUS_UNKNOWN)
        self.assertFalse(r3.matches[0].is_known)
        self.assertGreaterEqual(r3.matches[0].confidence, 0.65)

    def test_unhealthy_camera_suppresses_face_recognition(self):
        pilot_emb = unit_vec(10)
        fr = make_stub_recognizer([[(FACE_BOX_1, 0.93, pilot_emb)]])
        fr.enroll_embedding("himank", "pilot", pilot_emb)

        res = fr.update(DUMMY_FRAME, now=10.0, people=PERSON_1, sensor_healthy=False)
        self.assertFalse(res.sensor_healthy)
        self.assertEqual(res.to_fusion_results(), [])

    def test_fusion_engine_integration_known_vs_unknown(self):
        pilot_emb = unit_vec(10)
        impostor_emb = unit_vec(777)
        fr = make_stub_recognizer([
            [(FACE_BOX_1, 0.92, pilot_emb)],
            [(FACE_BOX_1, 0.92, impostor_emb)],
            [(FACE_BOX_1, 0.92, impostor_emb)],
        ])
        fr.enroll_embedding("himank", "pilot", pilot_emb)

        fe = FusionEngine(cooldown_seconds=0.0)

        r_known = fr.update(DUMMY_FRAME, now=10.0, people=PERSON_1)
        out_known = fe.update(
            visual_results=[{"id": 1, "posture": {}, "hands": [{"raised": True}]}],
            face_results=r_known.to_fusion_results(),
        )
        self.assertEqual(out_known["system_level"], "NORMAL")

        fr.update(DUMMY_FRAME, now=11.0, people=PERSON_1)
        r_unk = fr.update(DUMMY_FRAME, now=11.8, people=PERSON_1)
        out_unk = fe.update(
            visual_results=[{"id": 1, "posture": {}, "hands": [{"help_signal": True}]}],
            face_results=r_unk.to_fusion_results(),
        )
        self.assertEqual(out_unk["system_level"], "ADVISORY")
        self.assertEqual(out_unk["assessments"][0]["source_count"], 2)

    def test_real_enrolled_dataset_himank_and_cache(self):
        ds_dir = Path("dataset")
        if not (ds_dir / "pilot" / "himank").exists():
            self.skipTest("dataset/pilot/himank not present")

        cfg = FaceRecognitionConfig.from_config()
        cfg.check_interval = 0.0
        fr = FaceRecognizer(cfg=cfg, auto_load_gallery=True)
        self.assertGreaterEqual(fr.gallery[0]["embeddings"].shape[0], 6)
        self.assertEqual(fr.gallery[0]["name"], "himank")
        self.assertEqual(fr.gallery[0]["role"], "pilot")

        sample_img = cv2.imread(str(ds_dir / "pilot" / "himank" / "left" / "left_01.jpg"))
        h, w = sample_img.shape[:2]
        res = fr.update(sample_img, now=20.0, people=[{"id": 1, "bbox": [0, 0, w, h]}])
        self.assertEqual(res.known_count, 1)
        self.assertEqual(res.matches[0].identity, "himank")
        self.assertGreater(res.matches[0].similarity, 0.75)

        _, imp_sim = fr.match_embedding(unit_vec(2026))
        self.assertLess(imp_sim, cfg.cosine_threshold)


if __name__ == "__main__":
    unittest.main(verbosity=2)
