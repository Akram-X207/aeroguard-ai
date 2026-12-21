
import time


class FusionEngine:
    """
    Combines visual, audio, face and object detection signals.

    This is an advisory risk-assessment engine.
    It does not confirm real emergencies.
    """

    WEIGHTS = {
        "audio_distress": 0.35,
        "sharp_object": 0.40,
        "unknown_person": 0.25,
        "possible_fall": 0.30,
        "seated_incapacitation": 0.30,
        "help_signal": 0.35,
        "signal_for_help": 0.40,
        "raised_hand": 0.15,
        "waving": 0.15,
    }

    CONFIRM_THRESHOLD = 0.30
    ADVISORY_THRESHOLD = 0.60
    CRITICAL_THRESHOLD = 0.90

    UNHEALTHY_CAMERA_STATES = ("BLACK", "OBSTRUCTED", "FROZEN", "DISCONNECTED")

    def __init__(self, cooldown_seconds=5.0):

        self.cooldown_seconds = cooldown_seconds
        self.last_alert = {}
        self.acknowledged_keys = {}

    @staticmethod
    def _as_list(value):

        if value is None:
            return []

        if isinstance(value, list):
            return value

        return [value]

    @staticmethod
    def _confidence(data, default=1.0):

        try:
            return float(data.get("confidence", default))
        except (TypeError, ValueError, AttributeError):
            return default

    @staticmethod
    def _person_bucket_key(person_id):
        if person_id is None:
            return "SYSTEM"
        s = str(person_id).strip()
        if not s:
            return "SYSTEM"
        low = s.lower()
        for prefix in ("person_", "person "):
            if low.startswith(prefix):
                s = s[len(prefix):].strip()
                break
        return s or "SYSTEM"

    def _add_signal(
        self,
        buckets,
        person_id,
        signal_name,
        source,
        weight
    ):

        key = self._person_bucket_key(person_id)

        if key not in buckets:
            buckets[key] = {
                "person_id": person_id,
                "signals": []
            }

        # Prevent duplicate signals in the same update.
        existing = [
            signal["name"]
            for signal in buckets[key]["signals"]
        ]

        if signal_name in existing:
            return

        buckets[key]["signals"].append({
            "name": signal_name,
            "source": source,
            "weight": weight
        })

    # --------------------------------------------------
    # VISUAL SIGNALS
    # --------------------------------------------------

    def _process_visual(self, buckets, visual_results):

        for person in self._as_list(visual_results):

            if not isinstance(person, dict):
                continue

            person_id = person.get("id")

            if person_id is None:
                person_id = person.get("person_id")

            if person_id is None:
                continue

            posture = person.get("posture", {})

            if not isinstance(posture, dict):
                posture = {}

            if (
                posture.get("possible_fall", False)
                or posture.get("posture")
                == "POSSIBLE_FALL_OR_COLLAPSE"
            ):

                self._add_signal(
                    buckets,
                    person_id,
                    "POSSIBLE_FALL",
                    "visual",
                    self.WEIGHTS["possible_fall"]
                )
            elif (
                posture.get("possible_incapacitation", False)
                or posture.get("posture")
                == "POSSIBLE_INCAPACITATION"
            ):
                self._add_signal(
                    buckets,
                    person_id,
                    "POSSIBLE_INCAPACITATION",
                    "visual",
                    self.WEIGHTS["seated_incapacitation"]
                )

            hands = self._as_list(person.get("hands"))

            for hand in hands:

                if not isinstance(hand, dict):
                    continue

                if hand.get("signal_for_help", False):

                    self._add_signal(
                        buckets,
                        person_id,
                        "SIGNAL_FOR_HELP",
                        "visual",
                        self.WEIGHTS["signal_for_help"]
                    )

                elif hand.get("help_signal", False):

                    self._add_signal(
                        buckets,
                        person_id,
                        "POSSIBLE_HELP_SIGNAL",
                        "visual",
                        self.WEIGHTS["help_signal"]
                    )

                elif hand.get("raised", False):

                    self._add_signal(
                        buckets,
                        person_id,
                        "RAISED_HAND",
                        "visual",
                        self.WEIGHTS["raised_hand"]
                    )

                if hand.get("waving", False):

                    self._add_signal(
                        buckets,
                        person_id,
                        "HAND_WAVING",
                        "visual",
                        self.WEIGHTS["waving"]
                    )

    # --------------------------------------------------
    # AUDIO SIGNALS
    # --------------------------------------------------

    def _process_audio(self, buckets, audio_result):

        for item in self._as_list(audio_result):

            if not isinstance(item, dict):
                continue

            detected = (
                item.get("distress_detected", False)
                or item.get("screaming_detected", False)
                or item.get("help_keyword_detected", False)
            )

            if not detected:
                continue

            confidence = self._confidence(item, 0.0)

            temporal_confirmation = item.get(
                "temporal_confirmation",
                False
            )

            # Strong single-window detection.
            strong_detection = (
                confidence >= 0.40
            )

            # Moderate detection supported by
            # two consecutive qualifying windows.
            confirmed_detection = (
                temporal_confirmation
                and confidence >= 0.20
            )

            # Backward compatibility with older
            # audio results.
            legacy_detection = (
                confidence >= 0.60
            )

            if not (
                strong_detection
                or confirmed_detection
                or legacy_detection
            ):
                continue

            self._add_signal(
                buckets,
                item.get("person_id"),
                "AUDIO_DISTRESS",
                "audio",
                self.WEIGHTS["audio_distress"]
            )

    # --------------------------------------------------
    # FACE RECOGNITION SIGNALS
    # --------------------------------------------------

    def _process_faces(self, buckets, face_results):

        for item in self._as_list(face_results):

            if not isinstance(item, dict):
                continue

            unknown = (
                item.get("is_known") is False
                or item.get("status") in (
                    "unknown",
                    "unrecognized"
                )
            )

            if not unknown:
                continue

            confidence = self._confidence(item, 0.0)

            if confidence < 0.60:
                continue

            self._add_signal(
                buckets,
                item.get("person_id"),
                "UNKNOWN_PERSON",
                "face",
                self.WEIGHTS["unknown_person"]
            )

    # --------------------------------------------------
    # OBJECT DETECTION SIGNALS
    # --------------------------------------------------

    def _process_objects(self, buckets, object_results):

        sharp_objects = ("knife", "scissors", "blade")

        for item in self._as_list(object_results):

            if not isinstance(item, dict):
                continue

            label = str(item.get("label", "")).lower()

            if label not in sharp_objects:
                continue

            confidence = self._confidence(item, 0.0)
            temporal_confirmation = bool(item.get("temporal_confirmation", False))

            if not (confidence >= 0.55 or (temporal_confirmation and confidence >= 0.35)):
                continue

            self._add_signal(
                buckets,
                item.get("person_id"),
                "POSSIBLE_SHARP_OBJECT",
                "object",
                self.WEIGHTS["sharp_object"]
            )

    # --------------------------------------------------
    # RISK CALCULATION
    # --------------------------------------------------

    def acknowledge_alert(self, person_id="SYSTEM", level="CONFIRM", duration_seconds=15.0):
        """Temporarily mute repeated alerts at or below `level` while allowing escalations."""
        key = self._person_bucket_key(person_id)
        self.acknowledged_keys[key] = {
            "level": str(level or "CONFIRM").upper(),
            "until": time.monotonic() + max(0.0, float(duration_seconds)),
        }

    def _is_acknowledged(self, assessment, now):
        key = self._person_bucket_key(assessment["person_id"])
        ack = self.acknowledged_keys.get(key)
        if ack is None:
            return False
        if now >= ack["until"]:
            del self.acknowledged_keys[key]
            return False
        priority = {"NORMAL": 0, "CONFIRM": 1, "ADVISORY": 2, "CRITICAL": 3}
        return priority.get(assessment["alert_level"], 0) <= priority.get(ack["level"], 0)

    def _calculate_assessment(self, person_id, signals, reliability=None):

        reliability = reliability or {}
        score = sum(
            signal["weight"] * float(reliability.get(signal["source"], 1.0))
            for signal in signals
        )

        score = min(score, 1.0)

        sources = {
            signal["source"]
            for signal in signals
        }

        source_count = len(sources)

        if (
            score >= self.CRITICAL_THRESHOLD
            and source_count >= 2
        ):
            level = "CRITICAL"

        elif (
            score >= self.ADVISORY_THRESHOLD
            and source_count >= 2
        ):
            level = "ADVISORY"

        elif score >= self.CONFIRM_THRESHOLD:
            level = "CONFIRM"

        else:
            level = "NORMAL"

        return {
            "person_id": person_id,
            "risk_score": round(score, 2),
            "alert_level": level,
            "source_count": source_count,
            "sources": sorted(sources),
            "signals": signals
        }

    # --------------------------------------------------
    # ALERT COOLDOWN
    # --------------------------------------------------

    def _should_emit_alert(self, assessment, now):

        level = assessment["alert_level"]

        if level == "NORMAL":
            return False

        person_id = assessment["person_id"]
        key = self._person_bucket_key(person_id)

        previous = self.last_alert.get(key)

        if previous is None:
            self.last_alert[key] = {
                "level": level,
                "time": now
            }
            return True

        previous_level = previous["level"]

        priority = {
            "NORMAL": 0,
            "CONFIRM": 1,
            "ADVISORY": 2,
            "CRITICAL": 3
        }

        escalated = (
            priority[level] > priority[previous_level]
        )

        cooldown_finished = (
            now - previous["time"]
            >= self.cooldown_seconds
        )

        if escalated or cooldown_finished:

            self.last_alert[key] = {
                "level": level,
                "time": now
            }

            return True

        return False

    # --------------------------------------------------
    # MAIN FUSION FUNCTION
    # --------------------------------------------------

    def update(
        self,
        visual_results=None,
        audio_result=None,
        face_results=None,
        object_results=None,
        camera_condition="NORMAL"
    ):

        now = time.monotonic()

        buckets = {}

        cam_cond = str(camera_condition or "NORMAL").upper()
        cam_unhealthy = cam_cond in self.UNHEALTHY_CAMERA_STATES
        reliability = {
            "visual": 0.75 if cam_cond == "BLURRED" else 1.0,
            "face": 0.70 if cam_cond == "BLURRED" else 1.0,
            "object": 0.75 if cam_cond == "BLURRED" else 1.0,
            "audio": 1.0,
        }

        if not cam_unhealthy:
            self._process_visual(
                buckets,
                visual_results
            )

            self._process_faces(
                buckets,
                face_results
            )

            self._process_objects(
                buckets,
                object_results
            )

        self._process_audio(
            buckets,
            audio_result
        )

        # In multi-person scenes, unattributed microphone distress lands in SYSTEM.
        # Also propagate it as a contextual cockpit-level cue into active person
        # buckets that already have another modality signal, so Audio + Knife or
        # Audio + Help Gesture still fuses into ADVISORY/CRITICAL instead of staying split.
        if "SYSTEM" in buckets and len(buckets) > 1:
            sys_audio = [
                sig for sig in buckets["SYSTEM"]["signals"]
                if sig["source"] == "audio"
            ]
            if sys_audio:
                merged_any = False
                for key, bucket in list(buckets.items()):
                    if key == "SYSTEM":
                        continue
                    has_other_source = any(
                        sig["source"] != "audio" for sig in bucket["signals"]
                    )
                    if has_other_source:
                        for sig in sys_audio:
                            self._add_signal(
                                buckets,
                                bucket["person_id"],
                                sig["name"],
                                sig["source"],
                                sig["weight"],
                            )
                        merged_any = True
                if merged_any:
                    buckets["SYSTEM"]["signals"] = [
                        sig for sig in buckets["SYSTEM"]["signals"]
                        if sig["source"] != "audio"
                    ]
                    if not buckets["SYSTEM"]["signals"]:
                        del buckets["SYSTEM"]

        assessments = []
        alerts = []

        for bucket in buckets.values():

            assessment = self._calculate_assessment(
                bucket["person_id"],
                bucket["signals"],
                reliability=reliability
            )

            assessments.append(assessment)

            if self._is_acknowledged(assessment, now):
                continue

            if self._should_emit_alert(assessment, now):

                sig_names = [signal["name"] for signal in assessment["signals"]]
                alerts.append({
                    "person_id": assessment["person_id"],
                    "level": assessment["alert_level"],
                    "risk_score": assessment["risk_score"],
                    "signals": sig_names,
                    "message": (
                        f"{assessment['alert_level']}: "
                        f"{', '.join(sig_names)}"
                    )
                })

        levels = {
            "NORMAL": 0,
            "CONFIRM": 1,
            "ADVISORY": 2,
            "CRITICAL": 3
        }

        system_level = "NORMAL"

        for assessment in assessments:

            level = assessment["alert_level"]

            if levels[level] > levels[system_level]:
                system_level = level

        return {
            "system_level": system_level,
            "assessments": assessments,
            "alerts": alerts
        }
