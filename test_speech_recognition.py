"""
Unit & FusionEngine tests for modules/speech_recognition.py (no mic/model needed).
Run: python test_speech_recognition.py
"""
import json
import unittest
import numpy as np

from modules.fusion import FusionEngine
from modules.speech_recognition import (
    EVENT_DISTRESS_KEYWORD,
    EVENT_NONE,
    SpeechKeywordConfig,
    SpeechKeywordDetector,
    to_pcm16_bytes,
)

CHUNK = np.zeros(4000, dtype=np.int16)


class FakeVoskRecognizer:
    """Deterministic stub mimicking Vosk KaldiRecognizer."""

    def __init__(self, responses):
        # responses: list of (is_final: bool, payload_dict: dict)
        self._responses = list(responses)
        self._last_final = {}
        self._last_partial = {}

    def AcceptWaveform(self, data: bytes) -> bool:
        if not self._responses:
            self._last_partial = {"partial": ""}
            return False
        is_final, payload = self._responses.pop(0)
        if is_final:
            self._last_final = payload
            return True
        self._last_partial = payload
        return False

    def Result(self) -> str:
        return json.dumps(self._last_final)

    def PartialResult(self) -> str:
        return json.dumps(self._last_partial)

    def FinalResult(self) -> str:
        return json.dumps(self._last_final)


def make_detector(responses, **cfg_overrides):
    cfg = SpeechKeywordConfig(
        min_confidence=0.45,
        partial_confirm_hits=2,
        partial_confirm_seconds=0.5,
        hold_seconds=6.0,
        cooldown_seconds=4.0,
        **cfg_overrides,
    )
    return SpeechKeywordDetector(cfg=cfg, recognizer=FakeVoskRecognizer(responses))


class TestSpeechKeywordDetector(unittest.TestCase):
    def test_normal_cockpit_chatter_never_alerts(self):
        det = make_detector([
            (False, {"partial": "check altitude"}),
            (True, {"text": "check altitude flight level three five zero"}),
        ])
        r1 = det.process_chunk(CHUNK, now=10.0)
        r2 = det.process_chunk(CHUNK, now=10.5)
        self.assertFalse(r1.detected)
        self.assertFalse(r2.detected)
        self.assertEqual(r2.event, EVENT_NONE)
        self.assertIsNone(r2.to_fusion_result())

    def test_word_boundary_blocks_substrings(self):
        det = make_detector([
            (True, {"text": "that checklist was very helpful for the firewall check"}),
        ])
        res = det.process_chunk(CHUNK, now=10.0)
        self.assertFalse(res.detected)
        self.assertEqual(res.matched_keywords, [])

    def test_ignore_phrases_suppress_false_alarms(self):
        det = make_detector([
            (True, {"text": "this is not an emergency just testing the help desk"}),
        ])
        res = det.process_chunk(CHUNK, now=10.0)
        self.assertFalse(res.detected)

    def test_final_distress_phrase_uses_word_confidence_and_deduplicates_subset(self):
        det = make_detector([
            (True, {
                "text": "please help me right now",
                "result": [
                    {"word": "please", "conf": 0.90},
                    {"word": "help", "conf": 0.88},
                    {"word": "me", "conf": 0.80},
                    {"word": "right", "conf": 0.95},
                    {"word": "now", "conf": 0.92},
                ],
            }),
        ])
        res = det.process_chunk(CHUNK, now=10.0)
        self.assertTrue(res.detected)
        self.assertTrue(res.is_new_event)
        self.assertEqual(res.event, EVENT_DISTRESS_KEYWORD)
        self.assertEqual(res.matched_keywords, ["help me"])
        self.assertAlmostEqual(res.confidence, 0.84, places=2)
        self.assertEqual(res.match_source, "final")

    def test_phonetic_negation_variants_suppress_false_alarms(self):
        det = make_detector([
            (False, {"partial": "this is not the emergency"}),
            (False, {"partial": "this is not the emergency"}),
            (True, {"text": "this is not the emergency just testing the help desk"}),
        ])
        self.assertFalse(det.process_chunk(CHUNK, now=10.0).detected)
        self.assertFalse(det.process_chunk(CHUNK, now=10.6).detected)
        self.assertFalse(det.process_chunk(CHUNK, now=11.0).detected)

    def test_sliding_window_clipped_negation_with_testing_is_suppressed(self):
        det = make_detector([
            (True, {"text": "emergency chester testing help desk"}),
        ])
        self.assertFalse(det.process_chunk(CHUNK, now=10.0).detected)

    def test_low_confidence_word_is_rejected(self):
        det = make_detector([
            (True, {
                "text": "mayday",
                "result": [{"word": "mayday", "conf": 0.22}],
            }),
        ])
        res = det.process_chunk(CHUNK, now=10.0)
        self.assertFalse(res.detected)

    def test_partial_requires_stability_before_confirming(self):
        det = make_detector([
            (False, {"partial": "emergency"}),       # t=10.0 (1st hit -> wait)
            (False, {"partial": "emergency"}),       # t=10.2 (span 0.2s < 0.5s -> wait)
            (False, {"partial": "emergency"}),       # t=10.6 (span 0.6s, hits=3 -> confirm)
        ])
        self.assertFalse(det.process_chunk(CHUNK, now=10.0).detected)
        self.assertFalse(det.process_chunk(CHUNK, now=10.2).detected)
        r3 = det.process_chunk(CHUNK, now=10.6)
        self.assertTrue(r3.detected)
        self.assertEqual(r3.match_source, "partial")
        self.assertEqual(r3.matched_keywords, ["emergency"])

    def test_hold_window_persists_then_expires(self):
        det = make_detector([
            (True, {"text": "mayday"}),
            (False, {"partial": ""}),
            (False, {"partial": ""}),
        ])
        r1 = det.process_chunk(CHUNK, now=10.0)
        self.assertTrue(r1.detected)
        r_hold = det.process_chunk(CHUNK, now=14.0)  # within 6.0 s hold
        self.assertTrue(r_hold.detected)
        self.assertFalse(r_hold.is_new_event)
        self.assertEqual(r_hold.match_source, "hold")
        r_clear = det.process_chunk(CHUNK, now=16.5) # past 6.0 s hold
        self.assertFalse(r_clear.detected)
        self.assertIsNone(r_clear.to_fusion_result())

    def test_unhealthy_microphone_suppresses_detection(self):
        det = make_detector([(True, {"text": "help me"})])
        det.process_chunk(CHUNK, now=10.0, sensor_healthy=True)
        res = det.process_chunk(CHUNK, now=11.0, sensor_healthy=False)
        self.assertFalse(res.detected)
        self.assertFalse(res.sensor_healthy)
        self.assertIsNone(res.to_fusion_result())

    def test_float32_and_stereo_conversion(self):
        stereo_f32 = np.full((1600, 2), 0.5, dtype=np.float32)
        pcm, rms = to_pcm16_bytes(stereo_f32)
        self.assertEqual(len(pcm), 1600 * 2)
        self.assertAlmostEqual(rms, 0.5, places=2)

    def test_fusion_engine_integration_confirm_and_advisory(self):
        det = make_detector([(True, {"text": "help me", "result": [{"word": "help", "conf": 0.85}, {"word": "me", "conf": 0.85}]})])
        res = det.process_chunk(CHUNK, now=10.0)
        fe = FusionEngine(cooldown_seconds=0.0)

        # Speech keyword alone -> CONFIRM (audio weight 0.35)
        out_alone = fe.update(audio_result=res.to_fusion_result(person_id=1))
        self.assertEqual(out_alone["system_level"], "CONFIRM")

        # Speech keyword + visual help_signal -> ADVISORY (0.35 + 0.35 = 0.70, 2 sources)
        out_fused = fe.update(
            visual_results=[{"id": 1, "posture": {}, "hands": [{"help_signal": True}]}],
            audio_result=res.to_fusion_result(person_id=1),
        )
        self.assertEqual(out_fused["system_level"], "ADVISORY")
        self.assertEqual(out_fused["assessments"][0]["source_count"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
