"""
Deterministic unit & FusionEngine tests for modules/audio_detection.py.
Run: python test_audio_detection.py
"""
import unittest
import numpy as np

from modules.audio_detection import AudioDetector
from modules.fusion import FusionEngine


def make_stub_detector(window_scores_seq, speech_detected=False, speech_conf=0.82):
    """Build an AudioDetector bypassing TFHub/Vosk network/model loads."""
    det = AudioDetector.__new__(AudioDetector)
    det.microphone_device = None
    det.vosk = None
    det.speech_detector = None
    det._last_speech_result = type("StubSpeech", (), {
        "detected": speech_detected,
        "confidence": speech_conf,
        "matched_keywords": ["help me"] if speech_detected else [],
        "transcript": "help me" if speech_detected else "",
    })()

    seq = list(window_scores_seq)
    idx = {"i": 0}

    def fake_classify(window, verbose=True):
        scores = seq[min(idx["i"], len(seq) - 1)]
        idx["i"] += 1
        crying = scores.get("crying", 0.0)
        screaming = scores.get("screaming", 0.0)
        distress_conf = max(crying, screaming)
        distress_cls = (
            "Screaming" if screaming >= crying and screaming > 0
            else ("Crying, sobbing" if crying > 0 else None)
        )
        best_cls, best_conf = max(scores.items(), key=lambda kv: kv[1]) if scores else ("Silence", 0.0)
        return {
            "best_class": best_cls,
            "best_confidence": best_conf,
            "distress_class": distress_cls,
            "distress_confidence": distress_conf,
            "screaming_class": "Screaming" if screaming > 0 else None,
            "screaming_confidence": screaming,
            "class_scores": dict(scores),
            "class_score_labels": {k: k.title() for k in scores},
        }

    det.classify_sound_detailed = fake_classify
    det.detect_help_keyword = lambda audio: bool(speech_detected)
    return det


def tone(seconds=2.0, sr=16000, amp=0.1):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    return amp * np.sin(2 * np.pi * 440.0 * t)


class TestAudioDetectorRules(unittest.TestCase):
    def test_low_rms_silence_is_skipped(self):
        det = make_stub_detector([{"screaming": 0.95}])
        quiet = np.full(16000, 1e-5, dtype=np.float32)
        res = det.analyze_audio(quiet, sample_rate=16000)
        self.assertFalse(res["distress_detected"])
        self.assertEqual(res["window_count"], 0)

    def test_single_moderate_window_rejected_without_temporal_confirmation(self):
        # 2.0s audio -> 4 overlapping 1s windows (hop 0.5s)
        det = make_stub_detector([
            {"screaming": 0.28},
            {"speech": 0.60},
            {"screaming": 0.26},
            {"speech": 0.65},
        ])
        res = det.analyze_audio(tone(2.0), sample_rate=16000)
        self.assertFalse(res["distress_detected"])
        self.assertFalse(res["temporal_confirmation"])

    def test_two_consecutive_moderate_windows_confirm_distress(self):
        det = make_stub_detector([
            {"speech": 0.50},
            {"crying": 0.25},
            {"crying": 0.27},
            {"speech": 0.40},
        ])
        res = det.analyze_audio(tone(2.0), sample_rate=16000)
        self.assertTrue(res["distress_detected"])
        self.assertTrue(res["temporal_confirmation"])
        self.assertEqual(res["distress_type"], "crying")
        self.assertAlmostEqual(res["confidence"], 0.27, places=3)

    def test_strong_single_window_triggers_immediately(self):
        det = make_stub_detector([
            {"speech": 0.50},
            {"screaming": 0.52},
            {"speech": 0.45},
            {"speech": 0.45},
        ])
        res = det.analyze_audio(tone(2.0), sample_rate=16000)
        self.assertTrue(res["distress_detected"])
        self.assertTrue(res["screaming_detected"])
        self.assertEqual(res["distress_type"], "screaming")

    def test_laughter_snoring_and_coughing_suppress_false_positives(self):
        det = make_stub_detector([
            {"crying": 0.32, "laughter": 0.22},
            {"crying": 0.34, "laughter": 0.25},
            {"screaming": 0.31, "coughing": 0.35},
            {"crying": 0.30, "snoring": 0.20},
        ])
        res = det.analyze_audio(tone(2.0), sample_rate=16000)
        self.assertFalse(res["distress_detected"])

    def test_alarm_and_siren_competition_filter(self):
        # Moderate screaming (0.28) beaten by siren (0.55 > 0.28 + 0.15) -> suppressed
        det = make_stub_detector([
            {"screaming": 0.28, "siren": 0.55},
            {"screaming": 0.29, "alarm": 0.60},
            {"screaming": 0.27, "siren": 0.52},
            {"screaming": 0.26, "siren": 0.50},
        ])
        res = det.analyze_audio(tone(2.0), sample_rate=16000)
        self.assertFalse(res["distress_detected"])

    def test_resample_48khz_to_16khz(self):
        det = make_stub_detector([{"speech": 0.80}])
        audio_48k = tone(1.0, sr=48000, amp=0.1)
        prepared = det.prepare_audio(audio_48k, sample_rate=48000)
        self.assertEqual(len(prepared), 16000)

    def test_fusion_engine_integration_with_audio_detector_output(self):
        det = make_stub_detector(
            [{"screaming": 0.26}, {"screaming": 0.29}, {"speech": 0.4}, {"speech": 0.4}],
            speech_detected=True,
            speech_conf=0.84,
        )
        audio_res = det.analyze_audio(tone(2.0), sample_rate=16000)
        audio_res["person_id"] = 1

        fe = FusionEngine(cooldown_seconds=0.0)
        out = fe.update(
            visual_results=[{"id": 1, "posture": {}, "hands": [{"help_signal": True}]}],
            audio_result=audio_res,
        )
        self.assertEqual(out["system_level"], "ADVISORY")
        self.assertEqual(out["assessments"][0]["source_count"], 2)

    def test_stream_chunk_temporal_confirmation_across_hops(self):
        det = make_stub_detector([
            {"crying": 0.24},
            {"crying": 0.26},
            {"speech": 0.60},
        ])
        hop = tone(0.5)
        # First 0.5s chunk: buffer < 1.0s, not yet evaluated
        r1 = det.analyze_stream_chunk(hop, sample_rate=16000, now=1.0)
        self.assertFalse(r1["distress_detected"])
        # Second 0.5s chunk: buffer reaches 1.0s -> 1st moderate hit (needs 2 consecutive)
        r2 = det.analyze_stream_chunk(hop, sample_rate=16000, now=1.5)
        self.assertFalse(r2["distress_detected"])
        # Third 0.5s chunk: 2nd consecutive moderate hit -> temporally confirmed
        r3 = det.analyze_stream_chunk(hop, sample_rate=16000, now=2.0)
        self.assertTrue(r3["distress_detected"])
        self.assertTrue(r3["temporal_confirmation"])
        self.assertEqual(r3["distress_type"], "crying")


if __name__ == "__main__":
    unittest.main(verbosity=2)
