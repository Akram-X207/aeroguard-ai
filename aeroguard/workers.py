"""Background capture, audio, AI, and fusion workers for live local monitoring."""
from __future__ import annotations

from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np

import config
from aeroguard.landmark_assoc import associate_hands_to_people, associate_pose_to_people
from aeroguard.overlays import (
    draw_face_with_person_overlay,
    draw_hud_strip,
    draw_label_pill,
    draw_tracking_boxes,
    make_status_jpeg,
)
from modules.alarm import ALARM_LEVEL_RANK
from modules.audio_health import AudioHealthMonitor
from modules.camera_health import CameraHealth, CameraHealthMonitor
from modules.face_recognition import FaceRecognitionResult, FaceRecognizer
from modules.fusion import FusionEngine
from modules.gesture_detection import GestureDetector
from modules.object_detection import SharpObjectDetector, SharpObjectResult, draw_sharp_object_overlay

CAMERA_INDEX = config.CAMERA_INDEX
CAMERA_WIDTH = getattr(config, "CAMERA_WIDTH", 640)
CAMERA_HEIGHT = getattr(config, "CAMERA_HEIGHT", 480)
AUDIO_SAMPLE_RATE = config.AUDIO_SAMPLE_RATE
AUDIO_CHANNELS = config.AUDIO_CHANNELS
AUDIO_BLOCK_SIZE = config.AUDIO_BLOCK_SIZE

AI_INFERENCE_INTERVAL = 0.15
MEDIAPIPE_CHECK_INTERVAL = 0.25
VIDEO_PUBLISH_INTERVAL = 0.066
FUSION_UPDATE_INTERVAL = 0.15
JPEG_QUALITY = 60
OBSTRUCTION_CHECK_INTERVAL = 0.5
MONITOR_LOOP_DELAY = 0.015
AUDIO_RESULT_MAX_AGE = 3.0

FUSION_SEVERITY = {"NORMAL": 0, "CONFIRM": 1, "ADVISORY": 2, "CRITICAL": 3}
ALERT_SEVERITY = {0: "NORMAL", 1: "ADVISORY", 2: "ADVISORY", 3: "CRITICAL"}


def get_combined_alert_level(camera_health: dict, fusion_level: str) -> str:
    camera_level = "NORMAL"
    if camera_health and camera_health.get("alert_active"):
        camera_level = camera_health.get("alert_level", "NORMAL")
    camera_rank = {"NORMAL": 0, "ADVISORY": 1, "CRITICAL": 3}.get(camera_level, 0)
    fusion_rank = FUSION_SEVERITY.get(fusion_level, 0)
    return ALERT_SEVERITY.get(max(camera_rank, fusion_rank), "NORMAL")


def get_effective_alarm_level(camera_health: dict, fusion_level: str) -> str:
    camera_level = "NORMAL"
    if camera_health and camera_health.get("alert_active"):
        camera_level = str(camera_health.get("alert_level", "NORMAL")).upper()
    fusion_norm = str(fusion_level or "NORMAL").upper()
    if ALARM_LEVEL_RANK.get(camera_level, 0) >= ALARM_LEVEL_RANK.get(fusion_norm, 0):
        return camera_level if camera_level in ALARM_LEVEL_RANK else "NORMAL"
    return fusion_norm if fusion_norm in ALARM_LEVEL_RANK else "NORMAL"


def prepare_visual_fusion_data(people):
    return [
        {
            "id": p.get("id"),
            "posture": p.get("posture_data", {}),
            "hands": p.get("hands", []),
        }
        for p in people
    ]


def calculate_audio_level(audio: Optional[np.ndarray]) -> float:
    if audio is None or audio.size == 0:
        return -100.0
    arr = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(arr))))
    return float(20.0 * np.log10(rms + 1e-8))


def _make_audio_callback(state):
    def audio_callback(indata, frames, time_info, status):
        if status:
            print("Audio status:", status)
        chunk = indata.copy()
        # 1) Rolling queue for YAMNet
        try:
            state.audio_queue.put_nowait(chunk)
        except queue.Full:
            try:
                state.audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                state.audio_queue.put_nowait(chunk)
            except queue.Full:
                pass
        # 2) Separate larger queue for Vosk so words are never cut during CPU spikes
        try:
            state.speech_queue.put_nowait(chunk)
        except queue.Full:
            pass
    return audio_callback


def open_camera():
    backends = []
    for name in ("CAP_DSHOW", "CAP_MSMF"):
        if hasattr(cv2, name):
            backends.append((name, getattr(cv2, name)))
    backends.append(("CAP_ANY", cv2.CAP_ANY))
    indices = [CAMERA_INDEX] + [i for i in (0, 1, 2) if i != CAMERA_INDEX]

    for index in indices:
        for backend_name, backend in backends:
            for use_mjpg in (True, False):
                cap = None
                try:
                    cap = cv2.VideoCapture(index, backend)
                    if not cap.isOpened():
                        cap.release()
                        continue
                    if use_mjpg:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        return cap, f"index={index}, {backend_name}, mjpg={use_mjpg}"
                    cap.release()
                except Exception:
                    if cap is not None:
                        cap.release()
    return None, "no working camera device found"


def camera_capture_worker(camera, capture_data, capture_lock, stop_event):
    failures = 0
    fps_count = 0
    fps_start = time.monotonic()
    while not stop_event.is_set():
        ok, frame = camera.read()
        if not ok or frame is None or frame.size == 0:
            failures += 1
            if failures >= 10:
                with capture_lock:
                    capture_data["failed"] = True
                return
            time.sleep(0.05)
            continue
        failures = 0
        fps_count += 1
        elapsed = time.monotonic() - fps_start
        cap_fps = None
        if elapsed >= 1.0:
            cap_fps = round(fps_count / elapsed, 1)
            fps_count = 0
            fps_start = time.monotonic()
        with capture_lock:
            capture_data["frame"] = frame
            capture_data["frame_number"] += 1
            capture_data["failed"] = False
            if cap_fps is not None:
                capture_data["capture_fps"] = cap_fps


def audio_analysis_worker(state, shutdown_event, ai_ready_event=None):
    detector = None
    audio_health_mon = AudioHealthMonitor()
    previous_distress_state = False

    try:
        from modules.audio_detection import AudioDetector

        detector = state.cached_audio_detector
        if detector is None:
            state.set_values(audio_status="LOADING SPEECH")
            model_path = Path(getattr(config, "VOSK_MODEL_PATH", Path(__file__).resolve().parent.parent / "models" / "vosk-model-small-en-us-0.15"))
            detector = AudioDetector(
                vosk_model_path=str(model_path),
                debug=False,
                load_yamnet=False,
            )
            state.cached_audio_detector = detector
        else:
            detector.reset_stream()

        for q in (state.audio_queue, state.speech_queue):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        if detector.yamnet is not None or getattr(detector, "_yamnet_onnx_session", None) is not None:
            state.set_values(audio_status="CONNECTED")
            state.add_event("Audio AI model ready", "INFO", source="audio", persist=False)
        else:
            state.set_values(audio_status="SPEECH ACTIVE")
            state.add_event("Speech keywords active; loading YAMNet in background...", "INFO", source="audio", persist=False)

            def _load_yamnet_bg():
                if ai_ready_event is not None:
                    ai_ready_event.wait(timeout=60.0)
                if shutdown_event.is_set() or state.stop_event.is_set():
                    return
                try:
                    detector.ensure_yamnet_loaded()
                    while True:
                        try:
                            state.audio_queue.get_nowait()
                        except queue.Empty:
                            break
                    if not (shutdown_event.is_set() or state.stop_event.is_set()):
                        backend = "ONNX" if getattr(detector, "_yamnet_onnx_session", None) is not None else "TF"
                        state.add_event(f"YAMNet sound distress model ready ({backend})", "INFO", source="audio", persist=False)
                        state.set_values(audio_status="CONNECTED")
                except Exception as yam_err:
                    state.add_event(f"YAMNet load failed: {yam_err}", "ERROR", source="audio")
                    state.set_values(audio_status=f"AUDIO AI ERROR: {yam_err}")

            threading.Thread(target=_load_yamnet_bg, daemon=True).start()
    except Exception as error:
        state.set_values(audio_status=f"AUDIO AI ERROR: {error}")
        state.add_event(f"Audio AI initialization failed: {error}", "ERROR", source="audio")
        return

    while not shutdown_event.is_set() and not state.stop_event.is_set():
        # Feed any queued speech chunks losslessly to Vosk first.
        speech_chunks = []
        while True:
            try:
                sc = state.speech_queue.get_nowait()
                arr = np.asarray(sc, dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                if arr.size > 0:
                    speech_chunks.append(arr)
            except queue.Empty:
                break

        try:
            first_chunk = state.audio_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        try:
            chunks = [first_chunk]
            while True:
                try:
                    chunks.append(state.audio_queue.get_nowait())
                except queue.Empty:
                    break

            processed_chunks = []
            for item in chunks:
                arr = np.asarray(item, dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                if arr.size > 0:
                    processed_chunks.append(arr)
            if not processed_chunks:
                continue

            if len(processed_chunks) > 2:
                processed_chunks = processed_chunks[-2:]
            audio_data = processed_chunks[0] if len(processed_chunks) == 1 else np.concatenate(processed_chunks)

            audio_level = calculate_audio_level(audio_data)
            state.push_audio_level(audio_level)

            a_health = audio_health_mon.update(audio_data, time.monotonic())
            for msg, lvl in a_health.events:
                state.add_event(msg, lvl, source="audio_health")
            state.set_values(audio_health=a_health.as_dict())

            if state.alarm.should_suppress_audio():
                continue

            # If Vosk got extra buffered chunks beyond audio_data, process earlier ones first.
            if detector.speech_detector is not None and len(speech_chunks) > len(processed_chunks):
                extra = np.concatenate(speech_chunks[: len(speech_chunks) - len(processed_chunks)])
                try:
                    detector.speech_detector.process_chunk(extra, now=time.monotonic(), sensor_healthy=True)
                except Exception:
                    pass

            result = detector.analyze_stream_chunk(audio_data, sample_rate=AUDIO_SAMPLE_RATE, now=time.monotonic())
            if not isinstance(result, dict):
                continue

            result = dict(result)
            result.setdefault("timestamp", time.time())
            state.set_values(audio_result=result)

            distress_detected = bool(
                result.get("distress_detected", False)
                or result.get("screaming_detected", False)
                or result.get("help_keyword_detected", False)
            )
            if distress_detected and not previous_distress_state:
                detected_type = result.get("distress_type") or result.get("detected_class") or "Possible distress sound"
                confidence = float(result.get("confidence", 0.0))
                state.add_event(
                    f"Audio AI: {detected_type} (confidence: {confidence:.2f})",
                    "WARNING",
                    source="audio",
                )
            previous_distress_state = distress_detected
        except Exception as error:
            state.add_event(f"Audio analysis error: {error}", "ERROR", source="audio")
            time.sleep(0.2)


def monitoring_worker(state):
    import sounddevice as sd

    camera = None
    audio_stream = None
    capture_thread = None
    audio_thread = None
    ai_thread = None

    capture_stop_event = threading.Event()
    shutdown_event = threading.Event()
    capture_lock = threading.Lock()
    capture_data = {"frame": None, "frame_number": 0, "failed": False, "capture_fps": 0.0}

    health_monitor = CameraHealthMonitor()
    health = None
    last_reconnect_try = 0.0
    last_obstruction_time = 0.0
    fusion_engine = FusionEngine()
    state.set_values(fusion_engine=fusion_engine)
    last_logged_fusion_alerts = {}

    try:
        state.set_values(camera_status="OPENING")
        camera, camera_info = open_camera()
        if camera is None:
            state.set_values(camera_status="ERROR", alert_level="ADVISORY")
            state.add_event(f"Unable to access webcam: {camera_info}", "ERROR", source="camera")
            return

        state.add_event(f"Camera opened ({camera_info})", "INFO", source="camera", persist=False)
        capture_thread = threading.Thread(
            target=camera_capture_worker,
            args=(camera, capture_data, capture_lock, capture_stop_event),
            daemon=True,
        )
        capture_thread.start()

        ai_ready_event = threading.Event()
        try:
            audio_stream = sd.InputStream(
                samplerate=AUDIO_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                blocksize=AUDIO_BLOCK_SIZE,
                callback=_make_audio_callback(state),
            )
            audio_stream.start()
            state.set_values(audio_status="MIC READY")
            audio_thread = threading.Thread(
                target=audio_analysis_worker,
                args=(state, shutdown_event, ai_ready_event),
                daemon=True,
            )
            audio_thread.start()
        except Exception as audio_error:
            state.set_values(audio_status=f"ERROR: {audio_error}")
            state.add_event(f"Microphone unavailable: {audio_error}", "WARNING", source="audio")

        state.set_values(camera_status="CONNECTED", running=True, ai_status="LOADING AI MODELS")
        state.add_event("AeroGuard AI monitoring started", "INFO", source="system", persist=False)

        ai_lock = threading.Lock()
        ai_result = {"people": [], "sharp_object": SharpObjectResult(), "sharp_low_hints": [], "face_recognition": None}

        def ai_worker():
            latest_sharp_raw = []
            sharp_detector = None
            face_recognizer = None
            try:
                try:
                    face_recognizer = state.cached_face_recognizer
                    if face_recognizer is None:
                        face_recognizer = FaceRecognizer()
                        state.cached_face_recognizer = face_recognizer
                    else:
                        face_recognizer.reset()
                    state.add_event(
                        f"Crew face recognition ready ({len(face_recognizer.gallery)} enrolled)",
                        "INFO", source="face", persist=False,
                    )
                except Exception as face_err:
                    face_recognizer = None
                    state.add_event(f"Face recognition disabled: {face_err}", "WARNING", source="face")

                try:
                    import torch
                    torch.set_num_threads(2)
                except Exception:
                    pass

                from modules.person_tracking import PersonTracker

                tracker = state.cached_tracker
                if tracker is None:
                    tracker = PersonTracker(verbose=False)
                    state.cached_tracker = tracker
                else:
                    tracker.reset()

                sharp_detector = SharpObjectDetector(predict_fn=lambda _frame: list(latest_sharp_raw))
                state.set_values(ai_status="LOADING MEDIAPIPE")
            except Exception as load_error:
                ai_ready_event.set()
                state.set_values(ai_status="YOLO ERROR (camera only)")
                state.add_event(f"Vision AI load failed: {load_error}", "ERROR", source="vision")
                return

            hand_landmarker = None
            pose_landmarker = None
            gesture_detectors = {}
            cached_mp_by_pid = {}
            active_event_keys = set()
            last_number = -1
            last_mp_time = 0.0
            last_mp_ts = 0
            last_sharp_hires_t = time.monotonic()
            last_sharp_res = SharpObjectResult()
            last_sharp_logged_state = False
            last_face_err_t = 0.0
            sharp_hires_interval = max(0.50, float(getattr(config, "SHARP_OBJECT_CHECK_INTERVAL", 0.25)))
            sharp_hires_imgsz = int(getattr(config, "SHARP_OBJECT_IMGSZ", 640))

            try:
                import mediapipe as mp
                from mediapipe.tasks.python import BaseOptions, vision

                model_dir = Path(config.MODELS_DIR)
                hand_model = model_dir / "hand_landmarker.task"
                pose_model = model_dir / "pose_landmarker_lite.task"
                if hand_model.is_file() and pose_model.is_file():
                    hand_landmarker = vision.HandLandmarker.create_from_options(
                        vision.HandLandmarkerOptions(
                            base_options=BaseOptions(model_asset_path=str(hand_model)),
                            running_mode=vision.RunningMode.VIDEO,
                            num_hands=4,
                            min_hand_detection_confidence=0.5,
                            min_hand_presence_confidence=0.5,
                            min_tracking_confidence=0.5,
                        )
                    )
                    pose_landmarker = vision.PoseLandmarker.create_from_options(
                        vision.PoseLandmarkerOptions(
                            base_options=BaseOptions(model_asset_path=str(pose_model)),
                            running_mode=vision.RunningMode.VIDEO,
                            num_poses=2,
                            min_pose_detection_confidence=0.5,
                            min_pose_presence_confidence=0.5,
                            min_tracking_confidence=0.5,
                        )
                    )
                    state.set_values(ai_status="ALL VISION MODELS ACTIVE")
                else:
                    state.set_values(ai_status="YOLO ACTIVE (NO MEDIAPIPE)")
            except Exception as mp_err:
                state.set_values(ai_status="YOLO ACTIVE (NO MEDIAPIPE)")
                state.add_event(f"MediaPipe unavailable: {mp_err}", "WARNING", source="vision")

            mp_enabled = hand_landmarker is not None and pose_landmarker is not None
            first_ai_done = False

            try:
                while not state.stop_event.is_set() and not shutdown_event.is_set():
                    with capture_lock:
                        number = capture_data["frame_number"]
                        ai_frame = capture_data["frame"].copy() if capture_data["frame"] is not None else None
                    if ai_frame is None or number == last_number:
                        time.sleep(0.005)
                        continue
                    last_number = number
                    started = time.monotonic()

                    try:
                        use_sharp_hires = sharp_detector is not None and (started - last_sharp_hires_t) >= sharp_hires_interval
                        yolo_imgsz = sharp_hires_imgsz if use_sharp_hires else int(getattr(config, "YOLO_TRACK_IMGSZ", 416))
                        _, found, latest_sharp_raw = tracker.track_with_objects(
                            ai_frame, extra_classes=(43, 76), draw=False, imgsz=yolo_imgsz
                        )

                        enriched_people = []
                        if mp_enabled and found and (started - last_mp_time) >= MEDIAPIPE_CHECK_INTERVAL:
                            last_mp_time = started
                            mp_small = cv2.resize(ai_frame, (320, 240), interpolation=cv2.INTER_AREA) if ai_frame.shape[1] > 320 else ai_frame
                            rgb_frame = cv2.cvtColor(mp_small, cv2.COLOR_BGR2RGB)
                            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                            last_mp_ts = max(last_mp_ts + 1, int(time.monotonic() * 1000))

                            hand_result = hand_landmarker.detect_for_video(mp_image, last_mp_ts)
                            pose_result = pose_landmarker.detect_for_video(mp_image, last_mp_ts)
                            pose_assignments = associate_pose_to_people(pose_result.pose_landmarks, found, ai_frame.shape)
                            hand_assignments = associate_hands_to_people(hand_result.hand_landmarks, hand_result.handedness, found, ai_frame.shape)

                            current_event_keys = set()
                            for person in found:
                                pid = str(person["id"])
                                gd = gesture_detectors.setdefault(pid, GestureDetector())
                                ah = hand_assignments[pid]
                                ap = pose_assignments[pid]
                                analysis = gd.analyze(
                                    SimpleNamespace(hand_landmarks=ah["hands"], handedness=ah["handedness"]),
                                    SimpleNamespace(pose_landmarks=[ap] if ap is not None else []),
                                )
                                gesture_parts = []
                                for hd in analysis["hands"]:
                                    gesture_parts.append(f"{hd['hand']}:{hd['gesture']}")
                                    if hd["raised"]:
                                        gesture_parts.append("RAISED")
                                    if hd["waving"]:
                                        gesture_parts.append("WAVING")
                                mp_payload = {
                                    "posture": analysis["posture"].get("posture", "UNKNOWN"),
                                    "posture_data": dict(analysis["posture"]),
                                    "hands": [dict(hd) for hd in analysis["hands"]],
                                    "events": list(analysis["events"]),
                                    "gesture_summary": " | ".join(gesture_parts) if gesture_parts else "No hand detected",
                                }
                                cached_mp_by_pid[pid] = mp_payload
                                person_copy = dict(person)
                                person_copy.update(mp_payload)
                                enriched_people.append(person_copy)

                                for ev_name in analysis["events"]:
                                    ev_key = (pid, ev_name)
                                    current_event_keys.add(ev_key)
                                    if ev_key not in active_event_keys:
                                        sev = "ERROR" if any(k in ev_name for k in ("HELP_SIGNAL", "SIGNAL_FOR_HELP", "FALL", "INCAPACITATION")) else "WARNING"
                                        state.add_event(f"Person {pid}: {ev_name}", sev, source="gesture", person_id=pid)

                            active_event_keys = current_event_keys
                            visible_ids = {str(p["id"]) for p in found}
                            for old_id in list(gesture_detectors):
                                if old_id not in visible_ids:
                                    del gesture_detectors[old_id]
                                    cached_mp_by_pid.pop(old_id, None)
                        else:
                            for person in found:
                                pid = str(person["id"])
                                pc = dict(person)
                                cached = cached_mp_by_pid.get(pid)
                                if cached is not None:
                                    pc.update(cached)
                                else:
                                    pc.update({
                                        "posture": "ANALYSING" if mp_enabled else "NO POSE",
                                        "posture_data": {"posture": "ANALYSING", "possible_fall": False},
                                        "hands": [],
                                        "gesture_summary": "No hand detected",
                                        "events": [],
                                    })
                                enriched_people.append(pc)

                        cam_cond = state.get_camera_condition()
                        cam_ok = cam_cond not in ("BLACK", "OBSTRUCTED", "FROZEN", "DISCONNECTED")

                        sharp_res = last_sharp_res
                        if sharp_detector is not None and (use_sharp_hires or not cam_ok):
                            last_sharp_hires_t = started
                            sharp_res = sharp_detector.update(ai_frame, now=time.monotonic(), people=enriched_people, sensor_healthy=cam_ok)
                            last_sharp_res = sharp_res
                            if sharp_res.detected and not last_sharp_logged_state:
                                state.add_event(f"Sharp Object AI: {sharp_res.status_text}", "ERROR", source="object", save_snapshot=True)
                            last_sharp_logged_state = bool(sharp_res.detected)

                        low_conf_hints = [
                            (cid, cf, bx) for cid, cf, bx in latest_sharp_raw
                            if 0.20 <= cf < float(getattr(config, "SHARP_OBJECT_CONF", 0.35))
                        ] if use_sharp_hires else []

                        face_res = FaceRecognitionResult()
                        if face_recognizer is not None:
                            try:
                                face_res = face_recognizer.update(ai_frame, now=time.monotonic(), people=enriched_people, sensor_healthy=cam_ok)
                                match_by_pid = {str(m.person_id): m for m in face_res.matches if m.person_id is not None}
                                for p in enriched_people:
                                    m = match_by_pid.get(str(p.get("id")))
                                    if m is not None:
                                        p["identity"] = m.identity
                                        p["role"] = m.role
                                        p["face_status"] = m.status
                                        p["face_similarity"] = round(m.similarity, 3)
                            except Exception as face_run_err:
                                if (time.monotonic() - last_face_err_t) >= 5.0:
                                    last_face_err_t = time.monotonic()
                                    state.add_event(f"Face recognition error: {face_run_err}", "WARNING", source="face")

                        with ai_lock:
                            ai_result["people"] = enriched_people
                            ai_result["sharp_object"] = sharp_res
                            if use_sharp_hires:
                                ai_result["sharp_low_hints"] = low_conf_hints
                            ai_result["face_recognition"] = face_res

                        state.set_values(
                            detected_people_count=len(enriched_people),
                            detected_people=enriched_people,
                            sharp_object_status=sharp_res.status_text,
                            sharp_object_detected=bool(sharp_res.detected),
                            ai_ms=int((time.monotonic() - started) * 1000),
                        )
                        if not first_ai_done:
                            first_ai_done = True
                            ai_ready_event.set()
                    except Exception as inference_error:
                        state.add_event(f"Vision inference error: {inference_error}", "ERROR", source="vision")
                        time.sleep(0.3)

                    elapsed = time.monotonic() - started
                    time.sleep(max(0.01, AI_INFERENCE_INTERVAL - elapsed))
            finally:
                ai_ready_event.set()
                if hand_landmarker is not None:
                    hand_landmarker.close()
                if pose_landmarker is not None:
                    pose_landmarker.close()

        ai_thread = threading.Thread(target=ai_worker, daemon=True)
        ai_thread.start()

        last_published_number = -1
        last_publish_time = 0.0
        last_fusion_time = 0.0
        recent_fusion_alerts = []
        recent_fusion_alerts_until = 0.0
        fps_count = 0
        fps_start = time.monotonic()

        while not state.stop_event.is_set():
            now = time.monotonic()
            need_health = health is None or (now - last_obstruction_time) >= OBSTRUCTION_CHECK_INTERVAL
            need_publish = (now - last_publish_time) >= VIDEO_PUBLISH_INTERVAL
            need_fusion = (now - last_fusion_time) >= FUSION_UPDATE_INTERVAL

            with capture_lock:
                frame_number = capture_data["frame_number"]
                capture_failed = capture_data["failed"]
                frame = (
                    capture_data["frame"].copy()
                    if (not capture_failed and capture_data["frame"] is not None and frame_number != last_published_number and (need_health or need_publish))
                    else None
                )

            if capture_failed:
                health = health_monitor.update_disconnected(now)
                for msg, lvl in health.events:
                    state.add_event(msg, lvl, source="camera_health")
                state.set_values(
                    camera_condition=health.condition,
                    obstruction_seconds=health.problem_seconds,
                    camera_health=health.as_dict(),
                    camera_status="RECONNECTING",
                    latest_frame=make_status_jpeg("CAMERA DISCONNECTED", "Attempting automatic reconnect...", (60, 60, 255)),
                )
                if now - last_reconnect_try >= 2.0:
                    last_reconnect_try = now
                    capture_stop_event.set()
                    if capture_thread is not None:
                        capture_thread.join(timeout=1.5)
                    camera.release()
                    camera, camera_info = open_camera()
                    if camera is not None:
                        capture_stop_event.clear()
                        with capture_lock:
                            capture_data["frame"] = None
                            capture_data["failed"] = False
                        capture_thread = threading.Thread(target=camera_capture_worker, args=(camera, capture_data, capture_lock, capture_stop_event), daemon=True)
                        capture_thread.start()
                        state.set_values(camera_status="CONNECTED")
                        state.add_event(f"Camera reconnected ({camera_info})", "INFO", source="camera", persist=False)
                else:
                    time.sleep(0.2)
                continue

            if frame is None or frame_number == last_published_number:
                time.sleep(0.008)
                continue
            last_published_number = frame_number

            if need_health:
                health = health_monitor.update(frame, now)
                last_obstruction_time = now
                for msg, lvl in health.events:
                    state.add_event(msg, lvl, source="camera_health")
                state.set_values(
                    camera_condition=health.condition,
                    obstruction_seconds=health.problem_seconds,
                    camera_health=health.as_dict(),
                )

            with ai_lock:
                latest_people = list(ai_result["people"])
                latest_sharp_object = ai_result.get("sharp_object", SharpObjectResult())
                latest_sharp_hints = list(ai_result.get("sharp_low_hints", []))
                latest_face_res = ai_result.get("face_recognition")

            if need_fusion or need_health:
                last_fusion_time = now
                latest_audio = state.get_audio_result()
                fresh_audio = None
                if latest_audio is not None and (time.time() - latest_audio.get("timestamp", 0)) <= AUDIO_RESULT_MAX_AGE:
                    fresh_audio = dict(latest_audio)
                    if fresh_audio.get("person_id") is None and len(latest_people) == 1 and latest_people[0].get("id") is not None:
                        fresh_audio["person_id"] = latest_people[0]["id"]

                cam_cond = health.condition if health is not None else "NORMAL"
                fusion_result = fusion_engine.update(
                    visual_results=prepare_visual_fusion_data(latest_people),
                    audio_result=fresh_audio,
                    face_results=latest_face_res.to_fusion_results() if latest_face_res is not None else [],
                    object_results=latest_sharp_object.to_fusion_results() if latest_sharp_object is not None else [],
                    camera_condition=cam_cond,
                )
                fusion_level = fusion_result.get("system_level", "NORMAL")
                fusion_alerts = fusion_result.get("alerts", [])
                if fusion_alerts:
                    recent_fusion_alerts = list(fusion_alerts)
                    recent_fusion_alerts_until = now + 5.0
                elif now > recent_fusion_alerts_until:
                    recent_fusion_alerts = []

                max_score = max((a.get("risk_score", 0.0) for a in fusion_result.get("assessments", [])), default=0.0)
                state.push_risk_sample(max_score, fusion_level)

                for alert in fusion_alerts:
                    alert_level = alert.get("level", "CONFIRM")
                    alert_key = (str(alert.get("person_id", "SYSTEM")), str(alert.get("message", "")), str(alert_level))
                    if now - last_logged_fusion_alerts.get(alert_key, -1e9) >= 5.0:
                        state.add_event(
                            f"Fusion: {alert.get('message', 'Incident')}",
                            alert_level,
                            source="fusion",
                            person_id=alert.get("person_id"),
                            risk_score=alert.get("risk_score"),
                            signals=alert.get("signals"),
                            save_snapshot=(alert_level in ("ADVISORY", "CRITICAL")),
                        )
                        last_logged_fusion_alerts[alert_key] = now
                if len(last_logged_fusion_alerts) > 200:
                    last_logged_fusion_alerts.clear()

                health_dict = health.as_dict() if health else {}
                combined_level = get_combined_alert_level(health_dict, fusion_level)
                # Single centralized alarm coordinator
                eff_alarm_level = get_effective_alarm_level(health_dict, fusion_level)
                if eff_alarm_level != "NORMAL":
                    reason = f"Camera {cam_cond}" if (health_dict.get("alert_active") and ALARM_LEVEL_RANK.get(str(health_dict.get("alert_level", "NORMAL")), 0) >= ALARM_LEVEL_RANK.get(fusion_level, 0)) else (fusion_alerts[0]["message"] if fusion_alerts else f"Fusion {fusion_level}")
                    state.alarm.trigger(eff_alarm_level, reason, now=now)
                else:
                    state.alarm.reset_level(now=now)

                fusion_for_ui = dict(fusion_result)
                fusion_for_ui["alerts"] = list(recent_fusion_alerts)
                state.set_values(fusion_result=fusion_for_ui, alert_level=combined_level)
            else:
                fusion_level = state.fusion_result.get("system_level", "NORMAL")

            if need_publish:
                last_publish_time = now
                face_drawn = {
                    str(m.person_id) for m in (latest_face_res.matches if latest_face_res else [])
                    if m.status != "no_face" and m.person_id is not None and m.bbox[2] > m.bbox[0]
                }
                display_frame = draw_tracking_boxes(frame, latest_people, skip_header_pids=face_drawn)
                if latest_sharp_object is not None and (latest_sharp_object.detections or latest_sharp_object.detected):
                    display_frame = draw_sharp_object_overlay(display_frame, latest_sharp_object, show_banner=False)
                for cid, cf, bx in latest_sharp_hints:
                    hx1, hy1, hx2, hy2 = [int(round(v)) for v in bx]
                    lbl = "knife" if cid == 43 else "scissors"
                    cv2.rectangle(display_frame, (hx1, hy1), (hx2, hy2), (0, 220, 255), 1)
                    draw_label_pill(display_frame, f"low {lbl} {cf:.2f}", hx1, max(18, hy1 - 6), text_color=(0, 220, 255), font_scale=0.38)
                if latest_face_res is not None and latest_face_res.matches:
                    display_frame = draw_face_with_person_overlay(display_frame, latest_face_res, latest_people)

                with state.lock:
                    cur_ai_status = str(state.ai_status)
                display_frame = draw_hud_strip(
                    display_frame,
                    health.condition if health else "CHECKING",
                    health.severity if health else "ok",
                    fusion_level,
                    len(latest_people),
                    ai_status=cur_ai_status,
                )

                ok, encoded = cv2.imencode(".jpg", display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if ok:
                    jpeg_bytes = encoded.tobytes()
                    state.recorder.push_frame(jpeg_bytes)
                    fps_count += 1
                    fps_elapsed = time.monotonic() - fps_start
                    if fps_elapsed >= 1.0:
                        with capture_lock:
                            cap_fps_val = float(capture_data.get("capture_fps", 0.0))
                        state.set_values(video_fps=round(fps_count / fps_elapsed, 1), capture_fps=cap_fps_val)
                        fps_count = 0
                        fps_start = time.monotonic()
                    state.set_values(latest_frame=jpeg_bytes, frames_published=frame_number)

            time.sleep(MONITOR_LOOP_DELAY)
    except Exception as error:
        state.set_values(alert_level="ADVISORY", ai_status="ERROR")
        state.add_event(f"Monitoring error: {error}", "ERROR", source="system")
    finally:
        shutdown_event.set()
        capture_stop_event.set()
        if capture_thread is not None:
            capture_thread.join(timeout=1.5)
        if ai_thread is not None:
            ai_thread.join(timeout=2.0)
        if audio_thread is not None:
            audio_thread.join(timeout=2.0)
        if camera is not None:
            camera.release()
        if audio_stream is not None:
            try:
                audio_stream.stop()
                audio_stream.close()
            except Exception:
                pass
        was_stopping = state.stop_event.is_set()
        state.set_values(
            running=False,
            camera_status="STOPPED" if was_stopping else state.camera_status,
            audio_status="STOPPED" if was_stopping else state.audio_status,
            ai_status="STOPPED" if was_stopping else state.ai_status,
            detected_people_count=0,
            detected_people=[],
            latest_frame=None,
        )
        if was_stopping:
            state.add_event("Monitoring stopped", "INFO", source="system", persist=False)


def start_monitoring(state) -> None:
    if state.worker is not None and state.worker.is_alive():
        return
    for q in (state.audio_queue, state.speech_queue):
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
    state.stop_event.clear()
    state.set_values(
        running=True,
        camera_status="STARTING",
        audio_status="STARTING",
        ai_status="STARTING",
        alert_level="NORMAL",
        latest_frame=None,
        audio_level=-100.0,
        audio_result=None,
        fusion_result={"system_level": "NORMAL", "assessments": [], "alerts": []},
        detected_people_count=0,
        detected_people=[],
        camera_condition="CHECKING",
        obstruction_seconds=0,
        camera_health=CameraHealth(condition="CHECKING").as_dict(),
    )
    state.worker = threading.Thread(target=monitoring_worker, args=(state,), daemon=True)
    state.worker.start()


def stop_monitoring(state) -> None:
    if state.worker is None or not state.worker.is_alive():
        state.set_values(running=False, camera_status="STOPPED", audio_status="STOPPED", ai_status="STOPPED")
        return
    state.stop_event.set()
    state.set_values(camera_status="STOPPING", audio_status="STOPPING", ai_status="STOPPING")
    state.add_event("Stopping AeroGuard AI monitoring...", "WARNING", source="system", persist=False)

