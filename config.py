"""
COCKPIT GUARD - CONFIGURATION
Software-only research prototype
Laptop webcam + built-in microphone
"""

from pathlib import Path


# ==========================================
# PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RECORDINGS_DIR = BASE_DIR / "recordings"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

for folder in [RECORDINGS_DIR, LOGS_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# CAMERA SETTINGS
# ==========================================

CAMERA_INDEX = 0

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CAMERA_FPS = 30


# ==========================================
# MICROPHONE SETTINGS
# ==========================================

AUDIO_SAMPLE_RATE = 16000

AUDIO_CHANNELS = 1

AUDIO_BLOCK_SIZE = 8000

AUDIO_QUEUE_SIZE = 20


# ==========================================
# CAMERA HEALTH SETTINGS
# ==========================================

# --- what counts as BLACK / OBSTRUCTED / BLURRED / FROZEN ---
BLACK_P99 = 40.0            # 99% of pixels darker than this           -> BLACK
BLACK_MEAN = 8.0            # or the whole image this dark             -> BLACK
OBSTRUCTED_STD = 14.0       # flat image (hand / paper / cover on lens)
OBSTRUCTED_EDGE = 0.015     #   ...with near-zero edges
OBSTRUCTED_D_SHARP = 5.0    #   ...and low denoised sharpness          -> OBSTRUCTED
BLUR_D_SHARP = 5.0          # denoised Laplacian variance below this   -> BLURRED
FROZEN_FRAME_DIFF = 0.15    # mean pixel diff below this               -> FROZEN

# Legacy aliases retained for compatibility
BLUR_SHARPNESS = 40.0
UNIFORM_STD = OBSTRUCTED_STD
UNIFORM_EDGE = OBSTRUCTED_EDGE

# A condition must appear in this many checks in a row (a check = 0.5 s)
CAMERA_CONFIRM_CHECKS = 3

# --- how long a problem must last before the alert is raised (seconds) ---
OBSTRUCTION_TIME = 30                    # legacy alias for blur timer
BLUR_ALERT_SECONDS = OBSTRUCTION_TIME    # blurred      -> Pilot
OBSTRUCTED_ALERT_SECONDS = 10            # hand/cover   -> Pilot + Co-Pilot
BLACK_ALERT_SECONDS = 10                 # black        -> Pilot + Co-Pilot
FROZEN_ALERT_SECONDS = 10                # frozen frame -> Pilot + Co-Pilot
DISCONNECT_ALERT_SECONDS = 5             # unplugged    -> Pilot + Co-Pilot

# The alert clears only after the camera has been normal for this long (seconds)
CAMERA_RECOVERY_TIME = 15

# --- who is told, and how urgent (shown on the dashboard) ---
CAMERA_ALERT_RECIPIENTS = {
    "BLURRED": ["Pilot"],
    "FROZEN": ["Pilot", "Co-Pilot"],
    "OBSTRUCTED": ["Pilot", "Co-Pilot"],
    "BLACK": ["Pilot", "Co-Pilot"],
    "DISCONNECTED": ["Pilot", "Co-Pilot"],
}
CAMERA_ALERT_LEVELS = {
    "BLURRED": "ADVISORY",
    "FROZEN": "CRITICAL",
    "OBSTRUCTED": "CRITICAL",
    "BLACK": "CRITICAL",
    "DISCONNECTED": "CRITICAL",
}


# ==========================================
# MONITORING SETTINGS
# ==========================================

MONITOR_LOOP_DELAY = 0.03

DASHBOARD_REFRESH_SECONDS = 0.25

MAX_EVENT_HISTORY = 100


# ==========================================
# ALERT LEVELS
# ==========================================

ALERT_NORMAL = "NORMAL"

ALERT_ADVISORY = "ADVISORY"

ALERT_CONFIRM = "CONFIRM"

ALERT_CRITICAL = "CRITICAL"

# ==========================================
# SHARP-OBJECT DETECTION SETTINGS
# ==========================================

SHARP_OBJECT_MODEL_PATH = str(BASE_DIR / "yolo11n.pt")
SHARP_OBJECT_DEVICE = "cpu"
SHARP_OBJECT_IMGSZ = 640
SHARP_OBJECT_CONF = 0.35
SHARP_OBJECT_IOU = 0.45
SHARP_OBJECT_MIN_AREA_RATIO = 0.0005
SHARP_OBJECT_MAX_AREA_RATIO = 0.35
SHARP_OBJECT_CHECK_INTERVAL = 0.25
SHARP_OBJECT_WINDOW_SECONDS = 2.0
SHARP_OBJECT_CONFIRM_SECONDS = 1.2
SHARP_OBJECT_MIN_HITS = 3
SHARP_OBJECT_MIN_HIT_RATIO = 0.50
SHARP_OBJECT_MAX_GAP_SECONDS = 1.0
SHARP_OBJECT_CLEAR_SECONDS = 3.0

# ==========================================
# SPEECH KEYWORD SETTINGS (VOSK)
# ==========================================

VOSK_MODEL_PATH = str(MODELS_DIR / "vosk-model-small-en-us-0.15")
SPEECH_MIN_CONFIDENCE = 0.45
SPEECH_PARTIAL_HITS = 2
SPEECH_PARTIAL_SECONDS = 0.5
SPEECH_HOLD_SECONDS = 6.0
SPEECH_COOLDOWN_SECONDS = 4.0

# ==========================================
# AUDIO DISTRESS SETTINGS (YAMNET)
# ==========================================

AUDIO_MIN_RMS = 0.003
AUDIO_WINDOW_SECONDS = 1.0
AUDIO_HOP_SECONDS = 0.5
AUDIO_DISTRESS_MODERATE_THRESHOLD = 0.16
AUDIO_DISTRESS_STRONG_THRESHOLD = 0.32
AUDIO_DISTRESS_COMPETITION_MARGIN = 0.15
YAMNET_ONNX_MODEL_PATH = str(MODELS_DIR / "yamnet.onnx")

# ==========================================
# AUDIO HEALTH SETTINGS
# ==========================================

AUDIO_DEAD_RMS_THRESHOLD = 1e-5
AUDIO_CLIP_ABS_THRESHOLD = 0.98
AUDIO_CLIP_RATIO_THRESHOLD = 0.02
AUDIO_HIGH_NOISE_RMS = 0.22
AUDIO_HEALTH_CONFIRM_CHECKS = 3
AUDIO_HEALTH_RECOVERY_TIME = 8.0

# ==========================================
# PERSON TRACKING SETTINGS (YOLO11n + BYTETRACK)
# ==========================================

YOLO_MODEL_PATH = str(BASE_DIR / "yolo11n.pt")
YOLO_TRACK_CONF = 0.20
YOLO_TRACK_IOU = 0.50
YOLO_TRACK_IMGSZ = 416
REID_APPEARANCE_THRESHOLD = 0.40
REID_MEMORY_TIMEOUT = 300.0

# ==========================================
# FACE / CREW RECOGNITION SETTINGS (YUNET + SFACE)
# ==========================================

FACE_DETECTOR_MODEL_PATH = str(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
FACE_RECOGNIZER_MODEL_PATH = str(MODELS_DIR / "face_recognition_sface_2021dec.onnx")
FACE_DATASET_DIR = str(BASE_DIR / "dataset")
FACE_GALLERY_CACHE_PATH = str(MODELS_DIR / "face_gallery_cache.npz")
FACE_DET_SCORE_THRESHOLD = 0.70
FACE_NMS_THRESHOLD = 0.30
FACE_COSINE_THRESHOLD = 0.42
FACE_CHECK_INTERVAL = 0.50
FACE_UNKNOWN_CONFIRM_HITS = 2
FACE_UNKNOWN_CONFIRM_SECONDS = 0.60
FACE_IDENTITY_HOLD_SECONDS = 3.0

# ==========================================
# AUDIBLE COCKPIT ALARM SETTINGS
# ==========================================

ALARM_SOUND_ENABLED = True
ALARM_MIN_LEVEL = "CONFIRM"          # "CONFIRM", "ADVISORY", or "CRITICAL"
ALARM_COOLDOWNS = {
    "CONFIRM": 6.0,
    "ADVISORY": 4.0,
    "CRITICAL": 3.0,
}
ALARM_FEEDBACK_GUARD_SECONDS = 0.45  # Extra tail after tone so mic echo won't re-trigger AI

