
from collections import deque
import csv
import os
import re
import shutil
import time
from pathlib import Path
from math import gcd

_DEFAULT_TFHUB_CACHE = Path(__file__).resolve().parent.parent / "models" / "tfhub_cache"
_DEFAULT_TFHUB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TFHUB_CACHE_DIR", str(_DEFAULT_TFHUB_CACHE))

import numpy as np
import sounddevice as sd

from scipy.signal import resample_poly

from modules.speech_recognition import (
    SpeechKeywordConfig,
    SpeechKeywordDetector,
    SpeechKeywordResult,
)


try:
    import config as _cfg_mod
except ImportError:
    _cfg_mod = None


def _cfg(name, default):
    return getattr(_cfg_mod, name, default) if _cfg_mod is not None else default


class AudioDetector:
    """
    Experimental audio detection using:
    1. YAMNet sound classification (ONNX Runtime fast path or TF SavedModel)
    2. Vosk emergency keyword recognition
    3. Overlapping 1-second audio windows
    4. Temporal confirmation and alarm/siren competition filtering

    Provides advisory signals for FusionEngine.
    This is not a certified cockpit safety system.
    """

    SAMPLE_RATE = int(_cfg("AUDIO_SAMPLE_RATE", 16000))
    CHANNELS = int(_cfg("AUDIO_CHANNELS", 1))

    WINDOW_SECONDS = float(_cfg("AUDIO_WINDOW_SECONDS", 1.0))
    HOP_SECONDS = float(_cfg("AUDIO_HOP_SECONDS", 0.5))

    WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
    HOP_SAMPLES = int(SAMPLE_RATE * HOP_SECONDS)

    DISTRESS_THRESHOLD = 0.30
    MIN_AUDIO_LEVEL = float(_cfg("AUDIO_MIN_RMS", 0.003))
    MODERATE_THRESHOLD = float(_cfg("AUDIO_DISTRESS_MODERATE_THRESHOLD", 0.16))
    STRONG_THRESHOLD = float(_cfg("AUDIO_DISTRESS_STRONG_THRESHOLD", 0.32))
    COMPETITION_MARGIN = float(_cfg("AUDIO_DISTRESS_COMPETITION_MARGIN", 0.15))

    DISTRESS_KEYWORDS = (
        "help",
        "mayday",
        "emergency"
    )

    DISTRESS_CLASS_TERMS = (
        "screaming",
        "scream",
        "crying",
        "sobbing",
        "yelling",
        "yell",
        "shouting",
        "shout"
    )

    SCREAMING_CLASS_TERMS = (
        "screaming",
        "scream"
    )

    debug = False
    distress_head = None
    yamnet = None
    _yamnet_ready = True
    class_names = []

    def __init__(
        self,
        microphone_device=None,
        vosk_model_path="models/vosk-model-small-en-us-0.15",
        debug=False,
        use_ml_head=True,
        distress_head_path=None,
        load_yamnet=True,
    ):

        self.debug = bool(debug)
        self.microphone_device = microphone_device
        self.vosk = None
        self.speech_detector = None
        self._last_speech_result = SpeechKeywordResult()
        self.yamnet = None
        self._yamnet_ready = False
        self.class_names = []
        self.distress_head = None
        if use_ml_head:
            head_path = (
                Path(distress_head_path)
                if distress_head_path is not None
                else Path(__file__).resolve().parent.parent / "models" / "yamnet_distress_head.npz"
            )
            self.distress_head = self._load_distress_head(head_path)
        self._ensure_stream_state()

        model_path = Path(vosk_model_path)

        if model_path.exists():

            print("Loading Vosk speech recognition model...")

            speech_cfg = SpeechKeywordConfig.from_config()
            speech_cfg.model_path = str(model_path)
            speech_cfg.sample_rate = self.SAMPLE_RATE

            self.speech_detector = SpeechKeywordDetector(
                cfg=speech_cfg
            )

            self.vosk = self.speech_detector.load_model()

            print("Vosk loaded successfully.")

        else:

            print(
                "WARNING: Vosk model not found. "
                "Keyword detection disabled."
            )

        if load_yamnet:
            self.ensure_yamnet_loaded()

        print("AudioDetector initialized successfully.")

    def ensure_yamnet_loaded(self):
        """Load YAMNet once: prefers ONNX Runtime (lightweight/cloud), else local SavedModel, else TFHub."""
        if self.yamnet is not None or getattr(self, "_yamnet_onnx_session", None) is not None:
            return True

        models_dir = Path(__file__).resolve().parent.parent / "models"
        onnx_path = Path(_cfg("YAMNET_ONNX_MODEL_PATH", str(models_dir / "yamnet.onnx")))
        class_map_candidates = [
            models_dir / "yamnet" / "assets" / "yamnet_class_map.csv",
            models_dir / "yamnet_class_map.csv",
        ]
        if onnx_path.is_file():
            try:
                import onnxruntime as ort
                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 2
                sess_opts.inter_op_num_threads = 1
                self._yamnet_onnx_session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self._yamnet_onnx_input = self._yamnet_onnx_session.get_inputs()[0].name
                for cm in class_map_candidates:
                    if cm.is_file():
                        with open(cm, "r", encoding="utf-8") as file:
                            self.class_names = [row["display_name"] for row in csv.DictReader(file)]
                        break
                self._yamnet_ready = True
                print(f"Loaded YAMNet ONNX ({onnx_path.name}, {len(self.class_names)} classes).")
                return True
            except Exception as onnx_err:
                print(f"WARNING: YAMNet ONNX load failed ({onnx_err}); falling back to TF SavedModel.")
                self._yamnet_onnx_session = None

        print("Loading YAMNet...")
        yamnet_url = "https://tfhub.dev/google/yamnet/1"
        local_yamnet = models_dir / "yamnet"
        cache_dir = Path(os.environ.get("TFHUB_CACHE_DIR", str(_DEFAULT_TFHUB_CACHE)))
        cache_dir.mkdir(parents=True, exist_ok=True)

        direct_saved_dir = None
        if (local_yamnet / "saved_model.pb").is_file() or (local_yamnet / "saved_model.pbtxt").is_file():
            direct_saved_dir = local_yamnet
        else:
            for cand in sorted(cache_dir.iterdir()):
                if cand.is_dir() and ((cand / "saved_model.pb").is_file() or (cand / "saved_model.pbtxt").is_file()):
                    direct_saved_dir = cand
                    break

        if direct_saved_dir is not None:
            import tensorflow as tf
            self.yamnet = tf.saved_model.load(str(direct_saved_dir))
        else:
            import tensorflow_hub as hub
            try:
                self.yamnet = hub.load(yamnet_url)
            except (OSError, ValueError) as exc:
                msg = str(exc)
                if "saved_model.pb" not in msg:
                    raise
                match = re.search(r"'([^']+)'", msg)
                if match:
                    broken = Path(match.group(1)).resolve()
                    try:
                        broken.relative_to(cache_dir.resolve())
                        shutil.rmtree(broken, ignore_errors=True)
                    except ValueError:
                        pass
                print("YAMNet cache was incomplete; re-downloading...")
                self.yamnet = hub.load(yamnet_url)

        print("Loading YAMNet class labels...")
        class_map_path = self.yamnet.class_map_path().numpy().decode("utf-8")
        names = []
        with open(class_map_path, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                names.append(row["display_name"])
        self.class_names = names
        self._yamnet_ready = True
        print(f"Loaded {len(self.class_names)} sound classes.")

        # Warm up TensorFlow graph once so first real window has no spike.
        try:
            self.yamnet(np.zeros(self.WINDOW_SAMPLES, dtype=np.float32))
        except Exception:
            pass
        return True

    @staticmethod
    def _load_distress_head(path: Path):
        """Load optional pure-NumPy YAMNet embedding classifier head."""
        if not path.is_file():
            return None
        try:
            with np.load(str(path), allow_pickle=False) as d:
                head_type = str(d["head_type"].item())
                head = {
                    "head_type": head_type,
                    "classes": [str(c) for c in d["classes"].tolist()],
                    "threshold": float(d["threshold"].item()),
                    "single_window_threshold": float(d["single_window_threshold"].item()),
                }
                if head_type == "linear":
                    head["W"] = np.asarray(d["W"], dtype=np.float32)
                    head["b"] = np.asarray(d["b"], dtype=np.float32)
                elif head_type == "mlp":
                    head["W1"] = np.asarray(d["W1"], dtype=np.float32)
                    head["b1"] = np.asarray(d["b1"], dtype=np.float32)
                    head["W2"] = np.asarray(d["W2"], dtype=np.float32)
                    head["b2"] = np.asarray(d["b2"], dtype=np.float32)
                else:
                    return None
            print(
                f"Loaded YAMNet distress head ({head_type}, thr={head['threshold']:.2f}, "
                f"single={head['single_window_threshold']:.2f}) from {path.name}."
            )
            return head
        except Exception as exc:
            print(f"WARNING: Could not load distress head {path}: {exc}")
            return None

    def _predict_distress_head(self, embedding: np.ndarray):
        head = getattr(self, "distress_head", None)
        if head is None or embedding is None or embedding.size == 0:
            return None
        x = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(x))
        if norm > 1e-8:
            x = x / norm
        if head["head_type"] == "linear":
            logits = x @ head["W"] + head["b"]
        else:
            h = np.maximum(0.0, x @ head["W1"] + head["b1"])
            logits = h @ head["W2"] + head["b2"]
        shifted = logits - np.max(logits)
        ex = np.exp(shifted)
        probs = ex / np.sum(ex)
        p_norm, p_cry, p_scream = float(probs[0]), float(probs[1]), float(probs[2])
        return {
            "normal": p_norm,
            "crying": p_cry,
            "screaming": p_scream,
            "distress": p_cry + p_scream,
        }

    # --------------------------------------------------
    # AUDIO LEVEL
    # --------------------------------------------------

    @staticmethod
    def calculate_rms(audio):

        audio = np.asarray(audio, dtype=np.float32)

        if audio.size == 0:
            return 0.0

        return float(
            np.sqrt(np.mean(np.square(audio)))
        )

    # --------------------------------------------------
    # SAMPLE RATE CONVERSION
    # --------------------------------------------------

    def prepare_audio(self, audio, sample_rate=None):

        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        audio = audio.flatten()

        if audio.size == 0:
            return audio

        if sample_rate is None:
            sample_rate = self.SAMPLE_RATE

        sample_rate = int(sample_rate)

        if sample_rate <= 0:
            raise ValueError(
                "Sample rate must be greater than zero."
            )

        if sample_rate != self.SAMPLE_RATE:

            divisor = gcd(
                sample_rate,
                self.SAMPLE_RATE
            )

            audio = resample_poly(
                audio,
                self.SAMPLE_RATE // divisor,
                sample_rate // divisor
            ).astype(np.float32)

            if getattr(self, "debug", False):
                print(
                    f"Audio resampled: {sample_rate} Hz "
                    f"-> {self.SAMPLE_RATE} Hz"
                )

        return audio.astype(np.float32)

    # --------------------------------------------------
    # AUDIO WINDOW GENERATION
    # --------------------------------------------------

    def generate_audio_windows(self, audio):

        audio = np.asarray(
            audio,
            dtype=np.float32
        ).flatten()

        windows = []

        if audio.size == 0:
            return windows

        for start in range(
            0,
            len(audio),
            self.HOP_SAMPLES
        ):

            chunk = audio[
                start:start + self.WINDOW_SAMPLES
            ]

            if len(chunk) == 0:
                continue

            if len(chunk) < self.WINDOW_SAMPLES:

                chunk = np.pad(
                    chunk,
                    (
                        0,
                        self.WINDOW_SAMPLES - len(chunk)
                    )
                )

            windows.append(
                chunk.astype(np.float32)
            )

        return windows

    # --------------------------------------------------
    # SPEECH KEYWORD DETECTION
    # --------------------------------------------------

    def detect_help_keyword(self, audio):

        if self.speech_detector is None:

            self._last_speech_result = SpeechKeywordResult()
            return False

        try:

            res = self.speech_detector.analyze_window(
                audio,
                sample_rate=self.SAMPLE_RATE,
                sensor_healthy=True,
            )

            self._last_speech_result = res

            if res.detected:

                print(
                    "Possible emergency keyword:",
                    res.matched_keywords,
                    f"({res.transcript!r}, conf={res.confidence:.2f})",
                )

            return bool(res.detected)

        except Exception:

            self._last_speech_result = SpeechKeywordResult()
            return False

    # --------------------------------------------------
    # YAMNET SOUND CLASSIFICATION
    # --------------------------------------------------

    def classify_sound_detailed(
        self,
        audio,
        verbose=True
    ):

        audio = np.asarray(
            audio,
            dtype=np.float32
        ).flatten()

        empty_result = {
            "best_class": None,
            "best_confidence": 0.0,
            "distress_class": None,
            "distress_confidence": 0.0,
            "screaming_class": None,
            "screaming_confidence": 0.0,
            "class_scores": {},
            "class_score_labels": {}
        }

        if audio.size == 0:
            return empty_result

        onnx_sess = getattr(self, "_yamnet_onnx_session", None)
        if onnx_sess is not None:
            outputs = onnx_sess.run(None, {self._yamnet_onnx_input: audio.astype(np.float32)})
            average_scores = np.mean(outputs[0], axis=0)
            embeddings_np = outputs[1] if len(outputs) > 1 else None
        else:
            scores, embeddings, spectrogram = self.yamnet(audio)
            average_scores = np.mean(scores.numpy(), axis=0)
            embeddings_np = embeddings.numpy()

        ml_scores = None
        if getattr(self, "distress_head", None) is not None and embeddings_np is not None:
            emb_mean = np.mean(embeddings_np, axis=0).astype(np.float32)
            ml_scores = self._predict_distress_head(emb_mean)

        best_index = int(
            np.argmax(average_scores)
        )

        best_class = self.class_names[best_index]

        best_confidence = float(
            average_scores[best_index]
        )

        distress_matches = []
        screaming_matches = []

        category_terms = {
            "crying": ("crying", "sobbing"),
            "whimpering": ("whimper",),
            "wailing": ("wail",),
            "screaming": ("screaming", "scream"),
            "laughter": ("laughter", "laughing"),
            "snoring": ("snoring", "snore"),
            "coughing": ("cough",),
            "groaning": ("groaning", "groan"),
            "alarm": ("alarm",),
            "siren": ("siren",)
        }

        class_scores = {}
        class_score_labels = {}

        for category, terms in category_terms.items():

            matches = []

            for index, class_name in enumerate(self.class_names):

                name = class_name.lower()
                confidence = float(average_scores[index])

                if any(term in name for term in terms):

                    matches.append(
                        (confidence, class_name)
                    )

            if matches:

                category_score, category_label = max(matches)

                class_scores[category] = category_score
                class_score_labels[category] = category_label

            else:

                class_scores[category] = 0.0
                class_score_labels[category] = None

        for index, class_name in enumerate(self.class_names):

            name = class_name.lower()
            confidence = float(average_scores[index])

            if any(
                term in name
                for term in self.DISTRESS_CLASS_TERMS
            ):

                distress_matches.append(
                    (confidence, class_name)
                )

            if any(
                term in name
                for term in self.SCREAMING_CLASS_TERMS
            ):

                screaming_matches.append(
                    (confidence, class_name)
                )

        distress_matches.sort(reverse=True)
        screaming_matches.sort(reverse=True)

        if distress_matches:

            distress_confidence, distress_class = (
                distress_matches[0]
            )

        else:

            distress_confidence = 0.0
            distress_class = None

        if screaming_matches:

            screaming_confidence, screaming_class = (
                screaming_matches[0]
            )

        else:

            screaming_confidence = 0.0
            screaming_class = None

        if verbose:

            print(
                f"YAMNet overall: {best_class} "
                f"({best_confidence:.3f})"
            )

            if distress_class is not None:

                print(
                    f"Distress candidate: {distress_class} "
                    f"({distress_confidence:.3f})"
                )

            print("Individual sound scores:")

            for category, confidence in class_scores.items():

                print(
                    f"  {category}: {confidence:.3f} "
                    f"({class_score_labels[category]})"
                )

        return {
            "best_class": best_class,
            "best_confidence": best_confidence,
            "distress_class": distress_class,
            "distress_confidence": distress_confidence,
            "screaming_class": screaming_class,
            "screaming_confidence": screaming_confidence,
            "class_scores": class_scores,
            "class_score_labels": class_score_labels,
            "ml_scores": ml_scores,
        }

    # Maintain compatibility with the original two-value method.
    def classify_sound(self, audio):

        details = self.classify_sound_detailed(audio)

        return (
            details["distress_confidence"],
            details["distress_class"]
        )

    # --------------------------------------------------
    # STREAMING STATE & WINDOW EVALUATION HELPERS
    # --------------------------------------------------

    def _ensure_stream_state(self):
        if not hasattr(self, "_stream_buffer"):
            self._stream_buffer = np.empty(0, dtype=np.float32)
        if not hasattr(self, "_stream_crying_history"):
            self._stream_crying_history = deque(maxlen=2)
        if not hasattr(self, "_stream_screaming_history"):
            self._stream_screaming_history = deque(maxlen=2)
        if not hasattr(self, "_stream_distress_history"):
            self._stream_distress_history = deque(maxlen=2)
        if not hasattr(self, "debug"):
            self.debug = False

    def reset_stream(self):
        self._ensure_stream_state()
        self._stream_buffer = np.empty(0, dtype=np.float32)
        self._stream_crying_history.clear()
        self._stream_screaming_history.clear()
        self._stream_distress_history.clear()
        if self.speech_detector is not None:
            self.speech_detector.reset()
        self._last_speech_result = SpeechKeywordResult()

    def _evaluate_window(self, window, window_index=0):
        """Run YAMNet on one 1.0s window and apply candidate/competition filters."""
        MODERATE_THRESHOLD = float(getattr(self, "MODERATE_THRESHOLD", 0.16))
        STRONG_THRESHOLD = float(getattr(self, "STRONG_THRESHOLD", 0.32))
        COMPETITION_MARGIN = float(getattr(self, "COMPETITION_MARGIN", 0.15))

        details = self.classify_sound_detailed(
            window,
            verbose=False
        )

        scores = details.get("class_scores", {})

        raw_crying = scores.get("crying", 0.0)
        whimpering_score = scores.get("whimpering", 0.0)
        wailing_score = scores.get("wailing", 0.0)
        raw_screaming = scores.get("screaming", 0.0)
        groaning_score = scores.get("groaning", 0.0)

        crying_score = max(
            raw_crying,
            whimpering_score * 0.90,
            wailing_score * 0.90,
            groaning_score * 0.85,
        )

        d_cls_low = str(details.get("distress_class") or "").lower()
        vocal_yell = (
            details["distress_confidence"]
            if ("yell" in d_cls_low or "shout" in d_cls_low)
            else 0.0
        )

        screaming_score = max(raw_screaming, vocal_yell)

        laughter_score = scores.get("laughter", 0.0)
        snoring_score = scores.get("snoring", 0.0)
        coughing_score = scores.get("coughing", 0.0)

        alarm_score = scores.get("alarm", 0.0)
        siren_score = scores.get("siren", 0.0)
        competing_score = max(alarm_score, siren_score)

        crying_candidate = (
            crying_score >= MODERATE_THRESHOLD
            and laughter_score < 0.15
            and snoring_score < 0.15
            and coughing_score < 0.30
        )

        screaming_candidate = (
            screaming_score >= MODERATE_THRESHOLD
            and laughter_score < 0.15
            and coughing_score < 0.30
        )

        crying_passes_competition = (
            crying_score >= STRONG_THRESHOLD
            or competing_score <= (crying_score + COMPETITION_MARGIN)
        )

        screaming_passes_competition = (
            screaming_score >= STRONG_THRESHOLD
            or competing_score <= (screaming_score + COMPETITION_MARGIN)
        )

        rule_crying_ok = crying_candidate and crying_passes_competition
        rule_screaming_ok = screaming_candidate and screaming_passes_competition

        ml_scores = details.get("ml_scores")
        head = getattr(self, "distress_head", None)
        used_ml = False
        if ml_scores is not None and head is not None:
            used_ml = True
            ml_thr = float(head["threshold"])
            ml_cry = float(ml_scores["crying"])
            ml_scream = float(ml_scores["screaming"])
            ml_distress = float(ml_scores["distress"])
            ml_hit = ml_distress >= ml_thr
            # Veto clearly dominating non-distress AudioSet classes (laughter, snoring,
            # strong coughing, siren/alarm) unless raw YAMNet distress is also strong.
            ml_vetoed = (
                laughter_score >= 0.20
                or snoring_score >= 0.20
                or coughing_score >= 0.35
                or (
                    competing_score >= 0.30
                    and raw_screaming < 0.30
                    and raw_crying < 0.30
                )
            )
            if ml_vetoed:
                ml_hit = False
            ml_crying_ok = ml_hit and (ml_cry >= ml_scream)
            ml_screaming_ok = ml_hit and (ml_scream > ml_cry)
            crying_ok = ml_crying_ok
            screaming_ok = ml_screaming_ok
            # Report distress class probability weighted into the winning class for clean confidence display.
            eff_crying_score = ml_distress if ml_crying_ok else ml_cry
            eff_screaming_score = ml_distress if ml_screaming_ok else ml_scream
            if ml_hit:
                details["distress_class"] = "Screaming (ML)" if ml_screaming_ok else "Crying (ML)"
        else:
            crying_ok = rule_crying_ok
            screaming_ok = rule_screaming_ok
            eff_crying_score = crying_score
            eff_screaming_score = screaming_score

        if getattr(self, "debug", False):
            print(
                f"[SCREAM DEBUG] "
                f"window={window_index}, "
                f"scream={eff_screaming_score:.3f}, "
                f"crying={eff_crying_score:.3f}, "
                f"laughter={laughter_score:.3f}, "
                f"cough={coughing_score:.3f}, "
                f"alarm={alarm_score:.3f}, "
                f"siren={siren_score:.3f}, "
                f"ml={used_ml}, "
                f"final_window={screaming_ok}"
            )

        return {
            "details": details,
            "crying_score": eff_crying_score,
            "screaming_score": eff_screaming_score,
            "alarm_score": alarm_score,
            "siren_score": siren_score,
            "crying_detected": crying_ok,
            "screaming_detected": screaming_ok,
            "used_ml": used_ml,
        }

    def analyze_stream_chunk(self, audio_chunk, sample_rate=None, now=None):
        """
        Low-latency streaming audio analysis for live monitoring:
        - Feeds only new audio to Vosk's persistent recognizer (process_chunk)
        - Runs YAMNet once on the latest 1.0s rolling window instead of 3x per hop
        - Maintains 2-hop temporal confirmation across consecutive hops
        """
        self._ensure_stream_state()
        now_mono = time.monotonic() if now is None else float(now)

        chunk = self.prepare_audio(audio_chunk, sample_rate)

        help_detected = False
        if self.speech_detector is not None and chunk.size > 0:
            try:
                speech_res = self.speech_detector.process_chunk(
                    chunk,
                    now=now_mono,
                    sensor_healthy=True,
                )
                self._last_speech_result = speech_res
                help_detected = bool(speech_res.detected)
            except Exception:
                self._last_speech_result = SpeechKeywordResult()
                help_detected = False
        elif self.speech_detector is not None:
            speech_res = self.speech_detector.process_chunk(
                np.empty(0, dtype=np.float32),
                now=now_mono,
                sensor_healthy=True,
            )
            self._last_speech_result = speech_res
            help_detected = bool(speech_res.detected)

        if chunk.size > 0:
            self._stream_buffer = np.concatenate((self._stream_buffer, chunk))
            if len(self._stream_buffer) > self.WINDOW_SAMPLES:
                self._stream_buffer = self._stream_buffer[-self.WINDOW_SAMPLES:]

        buf_rms = self.calculate_rms(self._stream_buffer)

        result = {
            "distress_detected": bool(help_detected),
            "screaming_detected": False,
            "help_keyword_detected": bool(help_detected),
            "matched_keywords": list(getattr(self._last_speech_result, "matched_keywords", [])),
            "speech_transcript": str(getattr(self._last_speech_result, "transcript", "")),
            "speech_partial": str(getattr(self._last_speech_result, "partial_transcript", "")),
            "confidence": round(float(getattr(self._last_speech_result, "confidence", 0.0)), 3) if help_detected else 0.0,
            "raw_distress_score": 0.0,
            "person_id": None,
            "audio_level": round(buf_rms, 5),
            "detected_class": None,
            "distress_type": "help_keyword" if help_detected else None,
            "screaming_confidence": 0.0,
            "best_class": "Quiet (below gate)" if buf_rms < self.MIN_AUDIO_LEVEL else "Buffering...",
            "best_class_confidence": 0.0,
            "window_count": 0,
            "windows_above_020": 0,
            "windows_above_025": 0,
            "windows_above_030": 0,
            "crying_windows": 0,
            "screaming_windows": 0,
            "alarm_confidence": 0.0,
            "siren_confidence": 0.0,
            "temporal_confirmation": bool(help_detected and getattr(self._last_speech_result, "temporal_confirmation", False)),
            "timestamp": time.time(),
        }

        if not getattr(self, "_yamnet_ready", True) and getattr(self, "yamnet", None) is None:
            result["best_class"] = "Loading sound AI..."
            return result

        if len(self._stream_buffer) < self.WINDOW_SAMPLES or buf_rms < self.MIN_AUDIO_LEVEL:
            self._stream_crying_history.append((False, 0.0))
            self._stream_screaming_history.append((False, 0.0))
            self._stream_distress_history.append(0.0)
            return result

        ev = self._evaluate_window(self._stream_buffer, window_index=0)
        details = ev["details"]
        raw_distress_score = max(ev["crying_score"], ev["screaming_score"])

        self._stream_crying_history.append((ev["crying_detected"], ev["crying_score"]))
        self._stream_screaming_history.append((ev["screaming_detected"], ev["screaming_score"]))
        self._stream_distress_history.append(details["distress_confidence"])

        head = getattr(self, "distress_head", None)
        if head is not None and ev.get("used_ml"):
            STRONG_THRESHOLD = float(head["single_window_threshold"])
            SCREAM_SINGLE_WINDOW_THRESHOLD = float(head["single_window_threshold"])
        else:
            STRONG_THRESHOLD = 0.32
            SCREAM_SINGLE_WINDOW_THRESHOLD = 0.30

        crying_temporal = (
            len(self._stream_crying_history) == 2
            and all(flag for flag, _ in self._stream_crying_history)
        )
        screaming_temporal = (
            len(self._stream_screaming_history) == 2
            and all(flag for flag, _ in self._stream_screaming_history)
        )

        max_qualifying_crying = max(
            (score for flag, score in self._stream_crying_history if flag),
            default=0.0,
        )
        max_qualifying_screaming = max(
            (score for flag, score in self._stream_screaming_history if flag),
            default=0.0,
        )

        crying_detected = (
            (ev["crying_detected"] and ev["crying_score"] >= STRONG_THRESHOLD)
            or crying_temporal
        )
        screaming_detected = (
            (ev["screaming_detected"] and ev["screaming_score"] >= SCREAM_SINGLE_WINDOW_THRESHOLD)
            or screaming_temporal
        )
        temporal_confirmation = (
            crying_temporal
            or screaming_temporal
            or bool(help_detected and getattr(self._last_speech_result, "temporal_confirmation", False))
        )

        distress_detected = crying_detected or screaming_detected or help_detected
        distress_type = None
        if crying_detected:
            distress_type = "crying"
        if screaming_detected:
            distress_type = "screaming"
        if help_detected:
            distress_type = "help_keyword"

        confidence = max(max_qualifying_crying, max_qualifying_screaming)
        if help_detected:
            speech_conf = float(getattr(self._last_speech_result, "confidence", 0.70))
            confidence = max(confidence, speech_conf)

        result.update({
            "distress_detected": distress_detected,
            "screaming_detected": screaming_detected,
            "help_keyword_detected": help_detected,
            "confidence": round(confidence, 3),
            "raw_distress_score": round(raw_distress_score, 3),
            "detected_class": details["distress_class"],
            "distress_type": distress_type,
            "screaming_confidence": round(ev["screaming_score"], 3),
            "best_class": details["best_class"],
            "best_class_confidence": round(details["best_confidence"], 3),
            "window_count": 1,
            "windows_above_020": int(details["distress_confidence"] >= 0.20),
            "windows_above_025": int(details["distress_confidence"] >= 0.25),
            "windows_above_030": int(details["distress_confidence"] >= self.DISTRESS_THRESHOLD),
            "crying_windows": sum(1 for flag, _ in self._stream_crying_history if flag),
            "screaming_windows": sum(1 for flag, _ in self._stream_screaming_history if flag),
            "alarm_confidence": round(ev["alarm_score"], 3),
            "siren_confidence": round(ev["siren_score"], 3),
            "temporal_confirmation": temporal_confirmation,
        })
        return result

    # --------------------------------------------------
    # MAIN AUDIO ANALYSIS
    # --------------------------------------------------

    def analyze_audio(self, audio, sample_rate=None):

        audio = self.prepare_audio(
            audio,
            sample_rate
        )

        audio_rms = self.calculate_rms(audio)

        result = {
            "distress_detected": False,
            "screaming_detected": False,
            "help_keyword_detected": False,
            "confidence": 0.0,
            "person_id": None,
            "audio_level": round(audio_rms, 5),
            "detected_class": None,
            "distress_type": None,
            "screaming_confidence": 0.0,
            "window_count": 0,
            "windows_above_020": 0,
            "windows_above_025": 0,
            "windows_above_030": 0,
            "crying_windows": 0,
            "screaming_windows": 0,
            "alarm_confidence": 0.0,
            "siren_confidence": 0.0,
            "temporal_confirmation": False,
            "timestamp": time.time()
        }

        if (
            audio.size == 0
            or audio_rms < self.MIN_AUDIO_LEVEL
        ):

            if getattr(self, "debug", False):
                print(
                    "Audio level too low. Skipping analysis."
                )

            return result

        windows = self.generate_audio_windows(audio)

        distress_scores = []
        screaming_scores = []

        crying_windows = []
        screaming_windows = []

        best_distress_class = None
        best_distress_score = 0.0

        best_overall_class = None
        best_overall_confidence = 0.0

        qualifying_crying_scores = []
        qualifying_screaming_scores = []

        alarm_scores = []
        siren_scores = []

        # Experimental thresholds (overridden by trained ML head single-window threshold when loaded).
        head = getattr(self, "distress_head", None)
        if head is not None:
            STRONG_THRESHOLD = float(head["single_window_threshold"])
            SCREAM_SINGLE_WINDOW_THRESHOLD = float(head["single_window_threshold"])
        else:
            STRONG_THRESHOLD = 0.32
            SCREAM_SINGLE_WINDOW_THRESHOLD = 0.30

        for window_index, window in enumerate(windows):

            ev = self._evaluate_window(window, window_index=window_index)
            details = ev["details"]
            crying_score = ev["crying_score"]
            screaming_score = ev["screaming_score"]
            alarm_score = ev["alarm_score"]
            siren_score = ev["siren_score"]
            crying_detected = ev["crying_detected"]
            screaming_detected = ev["screaming_detected"]

            alarm_scores.append(alarm_score)
            siren_scores.append(siren_score)

            crying_windows.append(crying_detected)
            screaming_windows.append(screaming_detected)

            if crying_detected:

                qualifying_crying_scores.append(
                    crying_score
                )

            if screaming_detected:

                qualifying_screaming_scores.append(
                    screaming_score
                )

            distress_score = details["distress_confidence"]

            distress_scores.append(distress_score)
            screaming_scores.append(screaming_score)

            if distress_score > best_distress_score:

                best_distress_score = distress_score
                best_distress_class = details["distress_class"]

            if details["best_confidence"] > best_overall_confidence:

                best_overall_class = details["best_class"]
                best_overall_confidence = details["best_confidence"]

        # ----------------------------------------------
        # TEMPORAL CONFIRMATION
        # ----------------------------------------------

        crying_count = sum(crying_windows)
        screaming_count = sum(screaming_windows)

        def has_consecutive_windows(flags):

            return any(
                flags[index] and flags[index + 1]
                for index in range(len(flags) - 1)
            )

        crying_temporal = has_consecutive_windows(
            crying_windows
        )

        screaming_temporal = has_consecutive_windows(
            screaming_windows
        )

        max_qualifying_crying = max(
            qualifying_crying_scores,
            default=0.0
        )

        max_qualifying_screaming = max(
            qualifying_screaming_scores,
            default=0.0
        )

        crying_detected = (
            max_qualifying_crying >= STRONG_THRESHOLD
            or crying_temporal
        )
        
        screaming_detected = (
          max_qualifying_screaming >= SCREAM_SINGLE_WINDOW_THRESHOLD
          or screaming_temporal
        )
        
        temporal_confirmation = (
            crying_temporal
            or screaming_temporal
        )

        max_distress = max(
            distress_scores,
            default=0.0
        )

        max_screaming = max(
            screaming_scores,
            default=0.0
        )

        max_alarm = max(
            alarm_scores,
            default=0.0
        )

        max_siren = max(
            siren_scores,
            default=0.0
        )

        windows_above_020 = sum(
            score >= 0.20
            for score in distress_scores
        )

        windows_above_025 = sum(
            score >= 0.25
            for score in distress_scores
        )

        windows_above_030 = sum(
            score >= self.DISTRESS_THRESHOLD
            for score in distress_scores
        )

        # ----------------------------------------------
        # VOSK KEYWORD DETECTION
        # ----------------------------------------------

        help_detected = self.detect_help_keyword(audio)

        # ----------------------------------------------
        # FINAL DISTRESS DECISION
        # ----------------------------------------------

        distress_detected = (
            crying_detected
            or screaming_detected
            or help_detected
        )

        distress_type = None

        if crying_detected:
            distress_type = "crying"

        if screaming_detected:
            distress_type = "screaming"

        if help_detected:
            distress_type = "help_keyword"

        confidence = max(
            max_qualifying_crying,
            max_qualifying_screaming
        )

        if help_detected:

            speech_conf = float(
                getattr(
                    self._last_speech_result,
                    "confidence",
                    0.70
                )
            )

            confidence = max(
                confidence,
                speech_conf
            )

        # ----------------------------------------------
        # RESULT
        # ----------------------------------------------

        result.update({

            "distress_detected": distress_detected,

            "screaming_detected": screaming_detected,

            "help_keyword_detected": help_detected,

            "matched_keywords": list(
                getattr(
                    self._last_speech_result,
                    "matched_keywords",
                    []
                )
            ),

            "speech_transcript": str(
                getattr(
                    self._last_speech_result,
                    "transcript",
                    ""
                )
            ),

            "confidence": round(
                confidence,
                3
            ),

            "detected_class": best_distress_class,

            "distress_type": distress_type,

            "screaming_confidence": round(
                max_screaming,
                3
            ),

            "best_class": best_overall_class,

            "best_class_confidence": round(
                best_overall_confidence,
                3
            ),

            "window_count": len(windows),

            "windows_above_020": windows_above_020,

            "windows_above_025": windows_above_025,

            "windows_above_030": windows_above_030,

            "crying_windows": crying_count,

            "screaming_windows": screaming_count,

            "alarm_confidence": round(
                max_alarm,
                3
            ),

            "siren_confidence": round(
                max_siren,
                3
            ),

            "temporal_confirmation": temporal_confirmation

        })

        if getattr(self, "debug", False):
            print(
                "Audio window analysis:",
                f"{len(windows)} windows,",
                f"max distress={max_distress:.3f},",
                f"max screaming={max_screaming:.3f},",
                f"max alarm={max_alarm:.3f},",
                f"max siren={max_siren:.3f},",
                f"crying events={crying_count},",
                f"screaming events={screaming_count},",
                f"temporal confirmation={temporal_confirmation},",
                f"help keyword={help_detected}"
            )

        return result

    # --------------------------------------------------
    # MICROPHONE CAPTURE
    # --------------------------------------------------

    def listen_once(self, duration=2.0):

        print(
            f"\nListening for {duration} seconds..."
        )

        try:

            audio = sd.rec(
                int(duration * self.SAMPLE_RATE),
                samplerate=self.SAMPLE_RATE,
                channels=self.CHANNELS,
                dtype="float32",
                device=self.microphone_device
            )

            sd.wait()

            return self.analyze_audio(
                audio.flatten(),
                sample_rate=self.SAMPLE_RATE
            )

        except Exception as error:

            print(
                "Microphone error:",
                error
            )

            return {
                "distress_detected": False,
                "screaming_detected": False,
                "help_keyword_detected": False,
                "confidence": 0.0,
                "person_id": None,
                "error": str(error)
            }
