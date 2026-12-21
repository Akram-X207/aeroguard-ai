import io
import unittest
import wave

from modules.alarm import CockpitAlarm, build_alarm_wav


class TestCockpitAlarm(unittest.TestCase):
    def test_wav_synthesis_valid_for_all_levels(self):
        durations = {}
        for level in ("CONFIRM", "ADVISORY", "CRITICAL"):
            wav_bytes, dur = build_alarm_wav(level)
            self.assertGreater(dur, 0.1)
            durations[level] = dur
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertGreater(wf.getnframes(), 0)
        self.assertLess(durations["CONFIRM"], durations["ADVISORY"])
        self.assertLess(durations["ADVISORY"], durations["CRITICAL"])

    def test_min_level_and_mute_control(self):
        played = []
        alarm = CockpitAlarm(
            enabled=True,
            min_level="ADVISORY",
            play_fn=played.append,
            async_play=False,
        )
        self.assertFalse(alarm.trigger("CONFIRM", "single cue", now=10.0))
        self.assertTrue(alarm.trigger("ADVISORY", "two sources", now=10.5))
        alarm.set_config(enabled=False)
        self.assertFalse(alarm.trigger("CRITICAL", "muted", now=20.0))
        self.assertTrue(alarm.trigger("CRITICAL", "manual test", force=True, now=20.5))
        self.assertEqual(played, ["ADVISORY", "CRITICAL"])

    def test_cooldown_and_instant_escalation_bypass(self):
        played = []
        alarm = CockpitAlarm(
            enabled=True,
            min_level="CONFIRM",
            cooldowns={"CONFIRM": 6.0, "ADVISORY": 4.0, "CRITICAL": 3.0},
            play_fn=played.append,
            async_play=False,
        )
        self.assertTrue(alarm.trigger("CONFIRM", "audio", now=100.0))
        self.assertFalse(alarm.trigger("CONFIRM", "still audio", now=102.0))
        # Escalation to ADVISORY must bypass CONFIRM cooldown immediately.
        self.assertTrue(alarm.trigger("ADVISORY", "audio+visual", now=102.1))
        # Same level inside ADVISORY cooldown must be suppressed.
        self.assertFalse(alarm.trigger("ADVISORY", "still advisory", now=104.0))
        # Escalation to CRITICAL must bypass immediately.
        self.assertTrue(alarm.trigger("CRITICAL", "3 sources", now=104.2))
        # After cooldown expires, repeats again.
        self.assertTrue(alarm.trigger("CRITICAL", "still critical", now=107.5))
        self.assertEqual(played, ["CONFIRM", "ADVISORY", "CRITICAL", "CRITICAL"])

    def test_feedback_guard_suppresses_audio_briefly(self):
        alarm = CockpitAlarm(
            enabled=True,
            min_level="CONFIRM",
            feedback_guard_seconds=0.45,
            play_fn=lambda _lvl: None,
            async_play=False,
        )
        self.assertFalse(alarm.should_suppress_audio(now=10.0))
        self.assertTrue(alarm.trigger("ADVISORY", "test", now=10.0))
        self.assertTrue(alarm.should_suppress_audio(now=10.2))
        self.assertTrue(alarm.should_suppress_audio(now=10.6))
        self.assertFalse(alarm.should_suppress_audio(now=12.0))

    def test_normal_does_not_play_and_resets_level_after_quiet_period(self):
        played = []
        alarm = CockpitAlarm(
            enabled=True,
            min_level="CONFIRM",
            cooldowns={"CONFIRM": 6.0, "ADVISORY": 4.0, "CRITICAL": 3.0},
            play_fn=played.append,
            async_play=False,
        )
        self.assertFalse(alarm.trigger("NORMAL", "all clear", now=1.0))
        self.assertTrue(alarm.trigger("CRITICAL", "obs", now=10.0))
        alarm.reset_level(now=11.0, quiet_seconds=2.0)
        self.assertEqual(alarm.status_snapshot()["last_level"], "CRITICAL")
        alarm.reset_level(now=13.0, quiet_seconds=2.0)
        self.assertEqual(alarm.status_snapshot()["last_level"], "NORMAL")


if __name__ == "__main__":
    unittest.main()
