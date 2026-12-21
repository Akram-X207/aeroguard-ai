"""
Tests for modules/camera_health.py - no camera needed.
Run:  python test_camera_health.py

Time is simulated (one check every 0.5 s, like the real app).
"""
import unittest

import cv2
import numpy as np

from modules.camera_health import (
    BLACK, BLURRED, DISCONNECTED, FROZEN, NORMAL, OBSTRUCTED,
    CameraHealthMonitor, HealthConfig, classify_frame)

STEP = 0.5   # seconds between checks (OBSTRUCTION_CHECK_INTERVAL in main.py)


def scene(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 140, np.uint8)
    for _ in range(60):
        p1 = tuple(int(v) for v in rng.integers(0, [640, 480]))
        p2 = tuple(int(v) for v in rng.integers(0, [640, 480]))
        color = tuple(int(c) for c in rng.integers(20, 235, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, p1, p2, color, -1)
        else:
            cv2.line(img, p1, p2, color, 2)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def blurred(seed=0):
    return cv2.GaussianBlur(scene(seed), (0, 0), 12)


def black(seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(3, 2, (480, 640, 3)), 0, 255).astype(np.uint8)


def white_paper(seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(215, 2, (480, 640, 3)), 0, 255).astype(np.uint8)


def hand_cover(seed=0):
    """Matches measured webcam hand-over-lens: auto-exposure lifted, warm red, flat."""
    rng = np.random.default_rng(seed)
    img = np.zeros((480, 640, 3), np.float32)
    img[:, :, 0] = rng.normal(40, 6, (480, 640))
    img[:, :, 1] = rng.normal(50, 6, (480, 640))
    img[:, :, 2] = rng.normal(105, 7, (480, 640))
    img = cv2.GaussianBlur(img, (15, 15), 0)
    return np.clip(img, 0, 255).astype(np.uint8)


def dim_but_visible(seed=0):
    return (scene(seed).astype(np.float32) * 0.45).astype(np.uint8)


def _with_sensor_jitter(frame, step_idx):
    delta = 1 if (step_idx % 2 == 0) else -1
    return np.clip(frame.astype(np.int16) + delta, 0, 255).astype(np.uint8)


class Clock:
    def __init__(self):
        self.t = 1000.0
        self._step = 0

    def feed(self, monitor, frame, seconds, frozen=False):
        out = []
        for _ in range(int(round(seconds / STEP))):
            self.t += STEP
            self._step += 1
            f = frame if frozen else _with_sensor_jitter(frame, self._step)
            out.append(monitor.update(f, self.t))
        return out


def new():
    return CameraHealthMonitor(HealthConfig()), Clock()


class TestClassification(unittest.TestCase):
    def test_each_frame_type(self):
        cfg = HealthConfig()
        self.assertEqual(classify_frame(scene(), cfg)[0], NORMAL)
        self.assertEqual(classify_frame(blurred(), cfg)[0], BLURRED)
        self.assertEqual(classify_frame(black(), cfg)[0], BLACK)
        self.assertEqual(classify_frame(white_paper(), cfg)[0], OBSTRUCTED)
        self.assertEqual(classify_frame(hand_cover(), cfg)[0], OBSTRUCTED)

    def test_black_is_not_confused_with_blur(self):
        self.assertEqual(classify_frame(black(), HealthConfig())[0], BLACK)

    def test_dim_scene_is_not_black(self):
        self.assertEqual(classify_frame(dim_but_visible(), HealthConfig())[0], NORMAL)


class TestBehaviour(unittest.TestCase):
    def test_normal_camera_never_warns(self):
        m, c = new()
        rs = c.feed(m, scene(), 120)
        self.assertTrue(all(r.condition == NORMAL and not r.alert_active
                            and r.severity == "ok" and not r.events for r in rs))

    def test_single_bad_frame_is_ignored(self):
        m, c = new()
        c.feed(m, scene(), 5)
        r = c.feed(m, black(), STEP)[0]
        self.assertEqual(r.condition, NORMAL)
        rs = c.feed(m, scene(), 5)
        self.assertTrue(all(x.condition == NORMAL for x in rs))

    def test_blur_alerts_pilot_only_after_timer(self):
        m, c = new()
        c.feed(m, scene(), 5)
        rs = c.feed(m, blurred(), 28)
        self.assertTrue(all(r.condition == BLURRED for r in rs[3:]))
        self.assertFalse(any(r.alert_active for r in rs))
        self.assertEqual(rs[-1].severity, "warn")
        rs = c.feed(m, blurred(), 6)
        raised = [r for r in rs if r.raised_now]
        self.assertEqual(len(raised), 1)
        r = rs[-1]
        self.assertTrue(r.alert_active)
        self.assertEqual(r.recipients, ["Pilot"])
        self.assertEqual(r.alert_level, "ADVISORY")

    def test_hand_cover_alerts_pilot_and_copilot_fast(self):
        m, c = new()
        c.feed(m, scene(), 5)
        rs = c.feed(m, hand_cover(), 8)
        self.assertFalse(any(r.alert_active for r in rs))
        rs = c.feed(m, hand_cover(), 6)
        r = rs[-1]
        self.assertTrue(r.alert_active)
        self.assertEqual(r.condition, OBSTRUCTED)
        self.assertEqual(r.alert_state, OBSTRUCTED)
        self.assertEqual(r.recipients, ["Pilot", "Co-Pilot"])
        self.assertEqual(r.alert_level, "CRITICAL")

    def test_black_alerts_pilot_and_copilot_faster(self):
        m, c = new()
        c.feed(m, scene(), 5)
        rs = c.feed(m, black(), 8)
        self.assertFalse(any(r.alert_active for r in rs))
        rs = c.feed(m, black(), 6)
        r = rs[-1]
        self.assertTrue(r.alert_active)
        self.assertEqual(r.recipients, ["Pilot", "Co-Pilot"])
        self.assertEqual(r.alert_level, "CRITICAL")
        self.assertEqual(r.alert_state, BLACK)

    def test_flickering_obstructed_and_black_still_alerts(self):
        m, c = new()
        c.feed(m, scene(), 5)
        frames = [hand_cover(), black()]
        last = None
        for i in range(28):
            c.t += STEP
            last = m.update(_with_sensor_jitter(frames[i % 2], i), c.t)
        self.assertTrue(last.alert_active)
        self.assertEqual(last.alert_level, "CRITICAL")
        self.assertEqual(last.recipients, ["Pilot", "Co-Pilot"])

    def test_frozen_frame_alerts_and_recovers(self):
        m, c = new()
        static = scene()
        c.feed(m, static, 5, frozen=False)
        rs = c.feed(m, static, 14, frozen=True)
        self.assertEqual(rs[-1].condition, FROZEN)
        self.assertTrue(rs[-1].alert_active)
        self.assertEqual(rs[-1].alert_level, "CRITICAL")
        self.assertEqual(rs[-1].recipients, ["Pilot", "Co-Pilot"])
        rs = c.feed(m, static, 20, frozen=False)
        self.assertFalse(rs[-1].alert_active)
        self.assertEqual(rs[-1].condition, NORMAL)

    def test_alert_clears_only_after_recovery_period(self):
        m, c = new()
        c.feed(m, black(), 15)
        self.assertTrue(m._result("x", {}, False, 0, [], []).alert_active)
        rs = c.feed(m, scene(), 12)
        self.assertTrue(all(r.alert_active for r in rs))
        self.assertTrue(rs[-1].recovering)
        rs = c.feed(m, scene(), 6)
        self.assertFalse(rs[-1].alert_active)
        self.assertEqual(rs[-1].severity, "ok")
        self.assertTrue(any("RESTORED" in e[0] for r in rs for e in r.events))

    def test_problem_returning_during_recovery_continues_episode(self):
        m, c = new()
        c.feed(m, black(), 15)
        c.feed(m, scene(), 8)
        rs = c.feed(m, black(), 4)
        self.assertTrue(rs[-1].alert_active)
        self.assertFalse(any(r.raised_now for r in rs))
        rs = c.feed(m, scene(), 10)
        self.assertTrue(rs[-1].alert_active)
        rs = c.feed(m, scene(), 8)
        self.assertFalse(rs[-1].alert_active)

    def test_short_blur_never_alerts_but_recovers(self):
        m, c = new()
        c.feed(m, scene(), 5)
        rs = c.feed(m, blurred(), 10)
        self.assertFalse(any(r.alert_active for r in rs))
        rs = c.feed(m, scene(), 20)
        self.assertFalse(any(r.alert_active for r in rs))
        self.assertEqual(rs[-1].condition, NORMAL)
        self.assertEqual(rs[-1].problem_seconds, 0)

    def test_blur_then_black_escalates_to_both_recipients(self):
        m, c = new()
        c.feed(m, blurred(), 15)
        rs = c.feed(m, black(), 14)
        r = rs[-1]
        self.assertEqual(r.alert_state, BLACK)
        self.assertEqual(r.recipients, ["Pilot", "Co-Pilot"])

    def test_disconnect_is_immediate_and_recovers(self):
        m, c = new()
        c.feed(m, scene(), 5)
        r = None
        for _ in range(int(7 / STEP)):
            c.t += STEP
            r = m.update_disconnected(c.t)
        self.assertEqual(r.condition, DISCONNECTED)
        self.assertTrue(r.alert_active)
        self.assertEqual(r.recipients, ["Pilot", "Co-Pilot"])
        rs = c.feed(m, scene(), 3)
        self.assertTrue(rs[-1].alert_active)
        rs = c.feed(m, scene(), 20)
        self.assertFalse(rs[-1].alert_active)

    def test_dashboard_dict_is_complete(self):
        m, c = new()
        d = c.feed(m, scene(), 1)[0].as_dict()
        for key in ("condition", "problem_seconds", "alert_active", "recipients",
                    "message", "recovering", "status_text", "metrics"):
            self.assertIn(key, d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
