"""
AeroGuard AI - Offline Speech Keyword Detection (Vosk).

Detects curated cockpit/cabin distress keywords from 16 kHz mono PCM audio
using an offline Vosk model (default: vosk-model-small-en-us-0.15).

Design notes:
- Accepts raw PCM16 bytes or float32/int16 NumPy audio chunks so it can share
  the primary microphone stream without opening a second audio device.
- Uses word-boundary matching, negation/ignore-phrase filtering, word-level
  confidence checks, and partial-utterance stability checks to reduce false
  positives during normal conversation.
- Advisory cue only: never claims a confirmed emergency on speech alone.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import config
except ImportError:
    config = None

EVENT_NONE = "NONE"
EVENT_DISTRESS_KEYWORD = "POTENTIAL_DISTRESS_KEYWORD"

DEFAULT_KEYWORDS: Tuple[str, ...] = (
    "help",
    "help me",
    "emergency",
    "mayday",
    "pan pan",
    "hijack",
    "hijacking",
    "weapon",
    "knife",
    "gun",
    "attack",
    "stop him",
    "stop her",
    "call security",
    "medical emergency",
    "incapacitated",
    "cannot breathe",
    "can't breathe",
    "fire",
)

DEFAULT_IGNORE_PHRASES: Tuple[str, ...] = (
    "not an emergency",
    "no emergency",
    "false alarm",
    "just testing",
    "test test",
    "help desk",
    "self help",
    "helping hand",
    "fire drill",
    "cease fire",
)


DEFAULT_IGNORE_REGEXES: Tuple[str, ...] = (
    r"(?<!\w)not\s+(?:an?\s+|the\s+)?emergency(?!\w)",
    r"(?<!\w)no\s+(?:real\s+)?emergency(?!\w)",
    r"(?<!\w)not\s+(?:a\s+)?(?:hijack|hijacking|weapon|fire|attack)(?!\w)",
    r"(?<!\w)just\s+testing(?:\s+(?:the\s+)?help(?:\s+desk)?)?(?!\w)",
    r"(?<!\w)emergency\b[\s\w']{0,25}\b(?:just\s+)?testing(?!\w)",
)


def _cfg(name: str, default: Any) -> Any:
    return getattr(config, name, default) if config is not None else default


def _discover_vosk_model(base_dir: Path) -> str:
    candidates = [
        base_dir / "vosk-model-small-en-us-0.15",
        base_dir / "models" / "vosk-model-small-en-us-0.15",
    ]
    for path in candidates:
        if path.exists() and path.is_dir():
            return str(path)
    for root in (base_dir, base_dir / "models"):
        if root.exists():
            for match in sorted(root.glob("vosk-model*")):
                if match.is_dir():
                    return str(match)
    return str(candidates[0])


@dataclass
class SpeechKeywordConfig:
    model_path: str = "vosk-model-small-en-us-0.15"
    sample_rate: int = 16000
    keywords: Tuple[str, ...] = DEFAULT_KEYWORDS
    ignore_phrases: Tuple[str, ...] = DEFAULT_IGNORE_PHRASES

    # Confidence & temporal confirmation
    min_confidence: float = 0.45        # word-level confidence floor
    final_default_conf: float = 0.70    # fallback if recognizer omits word conf
    partial_default_conf: float = 0.55  # confidence assigned to stable partial hit
    partial_confirm_hits: int = 2       # consecutive partial chunks required
    partial_confirm_seconds: float = 0.5

    # Alert hold & event deduplication
    hold_seconds: float = 6.0           # keep cue active for FusionEngine window
    cooldown_seconds: float = 4.0       # minimum gap before re-flagging new event

    @classmethod
    def from_config(cls) -> "SpeechKeywordConfig":
        c = cls()
        base_dir = Path(getattr(config, "BASE_DIR", ".")) if config is not None else Path(".")
        default_model = _discover_vosk_model(base_dir)
        c.model_path = str(_cfg("VOSK_MODEL_PATH", default_model))
        c.sample_rate = int(_cfg("AUDIO_SAMPLE_RATE", c.sample_rate))
        c.min_confidence = float(_cfg("SPEECH_MIN_CONFIDENCE", c.min_confidence))
        c.partial_confirm_hits = int(_cfg("SPEECH_PARTIAL_HITS", c.partial_confirm_hits))
        c.partial_confirm_seconds = float(_cfg("SPEECH_PARTIAL_SECONDS", c.partial_confirm_seconds))
        c.hold_seconds = float(_cfg("SPEECH_HOLD_SECONDS", c.hold_seconds))
        c.cooldown_seconds = float(_cfg("SPEECH_COOLDOWN_SECONDS", c.cooldown_seconds))
        custom_kw = _cfg("SPEECH_DISTRESS_KEYWORDS", None)
        if custom_kw:
            c.keywords = tuple(str(k).strip().lower() for k in custom_kw if str(k).strip())
        custom_ign = _cfg("SPEECH_IGNORE_PHRASES", None)
        if custom_ign:
            c.ignore_phrases = tuple(str(p).strip().lower() for p in custom_ign if str(p).strip())
        return c


@dataclass
class SpeechKeywordResult:
    detected: bool = False
    is_new_event: bool = False
    event: str = EVENT_NONE
    matched_keywords: list = field(default_factory=list)
    transcript: str = ""
    partial_transcript: str = ""
    confidence: float = 0.0
    temporal_confirmation: bool = False
    match_source: str = ""              # "final" | "partial" | "hold" | ""
    rms: float = 0.0
    sensor_healthy: bool = True
    status_text: str = "SPEECH MONITORING ACTIVE"
    evidence_summary: str = "No distress keywords detected in speech."
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "detected": self.detected,
            "is_new_event": self.is_new_event,
            "event": self.event,
            "matched_keywords": list(self.matched_keywords),
            "transcript": self.transcript,
            "partial_transcript": self.partial_transcript,
            "confidence": round(float(self.confidence), 3),
            "temporal_confirmation": bool(self.temporal_confirmation),
            "match_source": self.match_source,
            "rms": round(float(self.rms), 4),
            "sensor_healthy": bool(self.sensor_healthy),
            "status_text": self.status_text,
            "evidence_summary": self.evidence_summary,
            "timestamp": self.timestamp,
        }

    def to_fusion_result(self, person_id: Optional[str] = None) -> Optional[dict]:
        """Return a FusionEngine._process_audio compatible dict when detected."""
        if not self.detected:
            return None
        return {
            "help_keyword_detected": True,
            "distress_detected": False,
            "screaming_detected": False,
            "confidence": round(float(self.confidence), 3),
            "temporal_confirmation": bool(self.temporal_confirmation),
            "person_id": person_id,
            "matched_keywords": list(self.matched_keywords),
            "transcript": self.transcript or self.partial_transcript,
            "timestamp": self.timestamp,
            "evidence_summary": self.evidence_summary,
        }

    def to_observation(
        self,
        iso_timestamp: Optional[str] = None,
        person_id: Optional[str] = None,
    ) -> Optional[dict]:
        """Return standardized observation schema when detected, else None."""
        if not self.detected:
            return None
        ts = iso_timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
        return {
            "timestamp": ts,
            "source": "speech_recognition",
            "event": self.event,
            "confidence": round(float(self.confidence), 3),
            "person_id": person_id,
            "duration_seconds": 0.0,
            "sensor_healthy": bool(self.sensor_healthy),
            "evidence_summary": self.evidence_summary,
        }


# ----------------------------------------------------------------------------
# Audio & text normalization helpers
# ----------------------------------------------------------------------------

def to_pcm16_bytes(audio_chunk: Union[bytes, bytearray, memoryview, np.ndarray]) -> Tuple[bytes, float]:
    """Convert raw PCM16 bytes or NumPy audio chunk to (pcm16_bytes, normalized_rms)."""
    if isinstance(audio_chunk, (bytes, bytearray, memoryview)):
        raw = bytes(audio_chunk)
        if len(raw) < 2:
            return b"", 0.0
        # Ensure even byte length for int16 view
        if len(raw) % 2 == 1:
            raw = raw[:-1]
        arr = np.frombuffer(raw, dtype=np.int16)
        rms = float(np.sqrt(np.mean((arr.astype(np.float32) / 32768.0) ** 2))) if arr.size else 0.0
        return raw, rms

    arr = np.asarray(audio_chunk)
    if arr.size == 0:
        return b"", 0.0

    if arr.ndim == 2:
        # Mix multi-channel to mono
        arr = arr.astype(np.float32).mean(axis=1)

    if np.issubdtype(arr.dtype, np.floating):
        clipped = np.clip(arr.astype(np.float32), -1.0, 1.0)
        rms = float(np.sqrt(np.mean(clipped ** 2)))
        pcm16 = (clipped * 32767.0).astype(np.int16)
    else:
        pcm16 = arr.astype(np.int16)
        rms = float(np.sqrt(np.mean((pcm16.astype(np.float32) / 32768.0) ** 2)))

    return pcm16.tobytes(), rms


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9'\s]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _word_boundary_pattern(phrase: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")


# ----------------------------------------------------------------------------
# Main SpeechKeywordDetector
# ----------------------------------------------------------------------------

class SpeechKeywordDetector:
    """
    Offline Vosk speech keyword detector.

    Parameters
    ----------
    cfg : SpeechKeywordConfig, optional
    recognizer : object, optional
        Test/DI hook implementing AcceptWaveform(bytes), Result(),
        PartialResult(), FinalResult(). When omitted, loads Vosk lazily.
    """

    def __init__(
        self,
        cfg: Optional[SpeechKeywordConfig] = None,
        recognizer: Any = None,
    ):
        self.cfg = cfg or SpeechKeywordConfig.from_config()
        self._recognizer = recognizer
        self._model = None

        # Precompile longest-first so multi-word cues take precedence over subsets
        sorted_kw = sorted(
            {k.strip().lower() for k in self.cfg.keywords if k.strip()},
            key=len,
            reverse=True,
        )
        self._kw_patterns = [(kw, _word_boundary_pattern(kw)) for kw in sorted_kw]
        self._ignore_patterns = [
            _word_boundary_pattern(p.strip().lower())
            for p in self.cfg.ignore_phrases
            if p.strip()
        ] + [re.compile(rx) for rx in DEFAULT_IGNORE_REGEXES]
        self.reset()

    def reset(self) -> None:
        self._partial_key: Tuple[str, ...] = ()
        self._partial_hits: int = 0
        self._partial_first_t: Optional[float] = None

        self._active_until: float = -1.0
        self._active_keywords: list = []
        self._active_transcript: str = ""
        self._active_conf: float = 0.0
        self._last_event_t: float = -1e9
        self._last_event_key: Tuple[str, ...] = ()

    def load_model(self) -> Any:
        """Load and cache the underlying Vosk Model once (safe to share across windows)."""
        if self._model is not None:
            return self._model
        from vosk import Model, SetLogLevel

        SetLogLevel(-1)
        model_dir = Path(self.cfg.model_path)
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Vosk model directory not found: {model_dir}. "
                "Set VOSK_MODEL_PATH in config.py."
            )
        self._model = Model(str(model_dir))
        return self._model

    def analyze_window(
        self,
        audio_chunk: Optional[Union[bytes, bytearray, memoryview, np.ndarray]],
        sample_rate: Optional[int] = None,
        now: Optional[float] = None,
        sensor_healthy: bool = True,
    ) -> SpeechKeywordResult:
        """
        Stateless keyword analysis for a fixed audio window (e.g. 1-5 s buffer or WAV clip).
        Reuses the cached Vosk Model and collects both intermediate and final utterances.
        """
        now = time.monotonic() if now is None else float(now)

        if not sensor_healthy or audio_chunk is None:
            return SpeechKeywordResult(
                detected=False,
                event=EVENT_NONE,
                sensor_healthy=False,
                status_text="SPEECH MONITORING PAUSED (MIC UNHEALTHY)",
                evidence_summary="Microphone unavailable; speech keyword cue suppressed.",
            )

        chunk = audio_chunk
        if (
            sample_rate is not None
            and int(sample_rate) != self.cfg.sample_rate
            and not isinstance(audio_chunk, (bytes, bytearray, memoryview))
        ):
            arr = np.asarray(audio_chunk, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            if arr.size > 0:
                try:
                    from math import gcd
                    from scipy.signal import resample_poly

                    g = gcd(int(sample_rate), int(self.cfg.sample_rate))
                    chunk = resample_poly(
                        arr, int(self.cfg.sample_rate) // g, int(sample_rate) // g
                    ).astype(np.float32)
                except Exception:
                    target_len = max(1, int(round(len(arr) * self.cfg.sample_rate / float(sample_rate))))
                    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
                    x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
                    chunk = np.interp(x_new, x_old, arr).astype(np.float32)

        pcm_bytes, rms = to_pcm16_bytes(chunk)
        if not pcm_bytes:
            return SpeechKeywordResult(detected=False, event=EVENT_NONE, rms=rms)

        from vosk import KaldiRecognizer

        model = self.load_model()
        rec = KaldiRecognizer(model, self.cfg.sample_rate)
        rec.SetWords(True)

        # Feed in 0.5 s slices so multi-utterance clips don't lose earlier segments
        step_bytes = max(3200, int(self.cfg.sample_rate * 0.5) * 2)
        texts = []
        word_items = []
        for idx in range(0, len(pcm_bytes), step_bytes):
            part = pcm_bytes[idx: idx + step_bytes]
            if rec.AcceptWaveform(part):
                payload = json.loads(rec.Result() or "{}")
                t = str(payload.get("text", "")).strip()
                if t:
                    texts.append(t)
                if isinstance(payload.get("result"), list):
                    word_items.extend(payload["result"])

        final_payload = json.loads(rec.FinalResult() or "{}")
        final_text = str(final_payload.get("text", "")).strip()
        if final_text:
            texts.append(final_text)
        if isinstance(final_payload.get("result"), list):
            word_items.extend(final_payload["result"])

        full_text = " ".join(texts).strip()
        matched, conf = self.match_text(
            full_text, word_items=word_items, default_conf=self.cfg.final_default_conf
        )
        if matched and conf >= self.cfg.min_confidence:
            kw_str = ", ".join(matched)
            return SpeechKeywordResult(
                detected=True,
                is_new_event=True,
                event=EVENT_DISTRESS_KEYWORD,
                matched_keywords=list(matched),
                transcript=full_text,
                confidence=conf,
                temporal_confirmation=True,
                match_source="window",
                rms=rms,
                sensor_healthy=True,
                status_text=f"POTENTIAL DISTRESS KEYWORD ({kw_str.upper()}) - REVIEW ADVISED",
                evidence_summary=(
                    f"Potential distress keyword(s) [{kw_str}] detected in speech "
                    f"('{full_text}', conf {conf:.2f}). Advisory only; verify situation."
                ),
            )

        return SpeechKeywordResult(
            detected=False,
            event=EVENT_NONE,
            transcript=full_text,
            rms=rms,
            sensor_healthy=True,
        )

    def _ensure_recognizer(self) -> Any:
        if self._recognizer is not None:
            return self._recognizer

        from vosk import KaldiRecognizer

        model = self.load_model()
        rec = KaldiRecognizer(model, self.cfg.sample_rate)
        rec.SetWords(True)
        self._recognizer = rec
        return self._recognizer

    def match_text(
        self,
        text: str,
        word_items: Optional[Sequence[dict]] = None,
        default_conf: Optional[float] = None,
    ) -> Tuple[list, float]:
        """Return (matched_keywords, confidence) after ignore-phrase filtering."""
        norm = _normalize_text(text)
        if not norm:
            return [], 0.0

        filtered = norm
        for pat in self._ignore_patterns:
            filtered = pat.sub(" ", filtered)
        filtered = re.sub(r"\s+", " ", filtered).strip()
        if not filtered:
            return [], 0.0

        matched = []
        for kw, pat in self._kw_patterns:
            if pat.search(filtered):
                # Skip single-word subset if a longer phrase containing it already matched
                if any(kw in existing.split() or kw == existing for existing in matched):
                    continue
                matched.append(kw)

        if not matched:
            return [], 0.0

        # Compute confidence from Vosk word-level scores when available
        confs = []
        if word_items:
            target_tokens = {tok for kw in matched for tok in kw.split()}
            for item in word_items:
                if not isinstance(item, dict):
                    continue
                w = _normalize_text(str(item.get("word", "")))
                if w in target_tokens and "conf" in item:
                    try:
                        confs.append(float(item["conf"]))
                    except (TypeError, ValueError):
                        pass

        if confs:
            conf = max(0.0, min(1.0, float(np.mean(confs))))
        else:
            conf = float(
                self.cfg.final_default_conf if default_conf is None else default_conf
            )

        return matched, conf

    def _activate_match(
        self,
        matched: list,
        conf: float,
        transcript: str,
        match_source: str,
        now: float,
        rms: float,
        partial_text: str = "",
    ) -> SpeechKeywordResult:
        key = tuple(sorted(matched))
        is_new = (
            key != self._last_event_key
            or (now - self._last_event_t) >= self.cfg.cooldown_seconds
        )
        if is_new:
            self._last_event_t = now
            self._last_event_key = key

        self._active_until = now + self.cfg.hold_seconds
        self._active_keywords = list(matched)
        self._active_transcript = transcript
        self._active_conf = conf

        kw_str = ", ".join(matched)
        return SpeechKeywordResult(
            detected=True,
            is_new_event=is_new,
            event=EVENT_DISTRESS_KEYWORD,
            matched_keywords=list(matched),
            transcript=transcript,
            partial_transcript=partial_text,
            confidence=conf,
            temporal_confirmation=True,
            match_source=match_source,
            rms=rms,
            sensor_healthy=True,
            status_text=f"POTENTIAL DISTRESS KEYWORD ({kw_str.upper()}) - REVIEW ADVISED",
            evidence_summary=(
                f"Potential distress keyword(s) [{kw_str}] detected in speech "
                f"('{transcript}', conf {conf:.2f}). Advisory only; verify situation."
            ),
        )

    def _idle_or_hold_result(
        self,
        now: float,
        rms: float,
        transcript: str = "",
        partial_text: str = "",
    ) -> SpeechKeywordResult:
        if now <= self._active_until and self._active_keywords:
            kw_str = ", ".join(self._active_keywords)
            return SpeechKeywordResult(
                detected=True,
                is_new_event=False,
                event=EVENT_DISTRESS_KEYWORD,
                matched_keywords=list(self._active_keywords),
                transcript=self._active_transcript,
                partial_transcript=partial_text,
                confidence=self._active_conf,
                temporal_confirmation=True,
                match_source="hold",
                rms=rms,
                sensor_healthy=True,
                status_text=f"POTENTIAL DISTRESS KEYWORD ({kw_str.upper()}) - REVIEW ADVISED",
                evidence_summary=(
                    f"Active speech cue [{kw_str}] from recent utterance "
                    f"('{self._active_transcript}', conf {self._active_conf:.2f}). "
                    "Advisory only; verify situation."
                ),
            )

        self._active_keywords = []
        self._active_transcript = ""
        self._active_conf = 0.0
        return SpeechKeywordResult(
            detected=False,
            is_new_event=False,
            event=EVENT_NONE,
            transcript=transcript,
            partial_transcript=partial_text,
            rms=rms,
            sensor_healthy=True,
        )

    def process_chunk(
        self,
        audio_chunk: Optional[Union[bytes, bytearray, memoryview, np.ndarray]],
        now: Optional[float] = None,
        sensor_healthy: bool = True,
    ) -> SpeechKeywordResult:
        now = time.monotonic() if now is None else float(now)

        if not sensor_healthy or audio_chunk is None:
            self.reset()
            return SpeechKeywordResult(
                detected=False,
                event=EVENT_NONE,
                sensor_healthy=False,
                status_text="SPEECH MONITORING PAUSED (MIC UNHEALTHY)",
                evidence_summary="Microphone unavailable; speech keyword cue suppressed.",
            )

        pcm_bytes, rms = to_pcm16_bytes(audio_chunk)
        if not pcm_bytes:
            return self._idle_or_hold_result(now, rms)

        rec = self._ensure_recognizer()
        is_final = bool(rec.AcceptWaveform(pcm_bytes))

        if is_final:
            payload = json.loads(rec.Result() or "{}")
            text = str(payload.get("text", "")).strip()
            word_items = payload.get("result")
            self._partial_key = ()
            self._partial_hits = 0
            self._partial_first_t = None

            matched, conf = self.match_text(
                text, word_items=word_items, default_conf=self.cfg.final_default_conf
            )
            if matched and conf >= self.cfg.min_confidence:
                return self._activate_match(
                    matched, conf, text, "final", now, rms
                )
            return self._idle_or_hold_result(now, rms, transcript=text)

        payload = json.loads(rec.PartialResult() or "{}")
        partial = str(payload.get("partial", "")).strip()
        matched, conf = self.match_text(
            partial, word_items=None, default_conf=self.cfg.partial_default_conf
        )
        if matched and conf >= self.cfg.min_confidence:
            key = tuple(sorted(matched))
            if key == self._partial_key:
                self._partial_hits += 1
            else:
                self._partial_key = key
                self._partial_hits = 1
                self._partial_first_t = now

            span = (now - self._partial_first_t) if self._partial_first_t is not None else 0.0
            if (
                self._partial_hits >= self.cfg.partial_confirm_hits
                and span >= self.cfg.partial_confirm_seconds
            ):
                return self._activate_match(
                    matched, conf, partial, "partial", now, rms, partial_text=partial
                )
        else:
            self._partial_key = ()
            self._partial_hits = 0
            self._partial_first_t = None

        return self._idle_or_hold_result(now, rms, partial_text=partial)

    def flush(self, now: Optional[float] = None) -> SpeechKeywordResult:
        """Finalize any buffered Vosk utterance (useful for WAV evaluation/shutdown)."""
        now = time.monotonic() if now is None else float(now)
        rec = self._ensure_recognizer()
        payload = json.loads(rec.FinalResult() or "{}")
        text = str(payload.get("text", "")).strip()
        word_items = payload.get("result")
        self._partial_key = ()
        self._partial_hits = 0
        self._partial_first_t = None

        matched, conf = self.match_text(
            text, word_items=word_items, default_conf=self.cfg.final_default_conf
        )
        if matched and conf >= self.cfg.min_confidence:
            return self._activate_match(matched, conf, text, "final", now, 0.0)
        return self._idle_or_hold_result(now, 0.0, transcript=text)
