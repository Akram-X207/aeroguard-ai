"""
AeroGuard AI — Intelligent Cockpit Emergency Detection System.

Revamped, cloud-ready dashboard supporting:
  1. Live Cockpit Monitor (local webcam + microphone)
  2. Analyze Media (browser camera/mic, image, video, and audio upload — cloud ready)
  3. Scenario Simulator (instant interactive demo for online visitors)
  4. Crew Enrollment (browser-based YuNet/SFace profile enrollment)
  5. Black Box (persistent SQLite incident log, snapshots, CSV/JSON export)

Academic/research prototype only. Advisory alerts must not control aircraft systems.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from datetime import datetime
import html
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

cv2.setNumThreads(2)

import config
from aeroguard.media_analyzer import analyze_audio_clip, analyze_image, analyze_video_sample
from aeroguard.simulator import SCENARIOS, run_scenario
from aeroguard.state import MonitorState
from aeroguard.video_server import start_video_server
from aeroguard.workers import get_effective_alarm_level, start_monitoring, stop_monitoring
from face_enrollment.enroll import VALID_ROLES, rebuild_gallery_cache, save_enrolled_image, slugify, update_roster
from modules.alarm import ALARM_LEVEL_RANK, get_alarm_wav_base64
from modules.face_recognition import FaceRecognizer

# ==========================================
# PAGE CONFIG & COCKPIT THEME CSS
# ==========================================

st.set_page_config(
    page_title="AeroGuard AI — Cockpit Safety Monitor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 0.9rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 1480px;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.0rem !important;
    }
    .ag-hero {
        background: linear-gradient(135deg, rgba(0,212,255,0.12) 0%, rgba(19,27,46,0.95) 65%);
        border: 1px solid rgba(0,212,255,0.28);
        border-radius: 12px;
        padding: 0.85rem 1.2rem;
        margin-bottom: 0.7rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .ag-hero-title {
        font-size: 1.6rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: #F2F7FF;
        margin: 0;
    }
    .ag-hero-sub {
        font-size: 0.85rem;
        color: #9BB0CC;
        margin-top: 2px;
    }
    .ag-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        margin-left: 0.35rem;
    }
    .ag-pill-ok { background: rgba(16,185,129,0.18); color: #34D399; border: 1px solid rgba(52,211,153,0.4); }
    .ag-pill-info { background: rgba(0,212,255,0.16); color: #38BDF8; border: 1px solid rgba(56,189,248,0.4); }
    .ag-pill-warn { background: rgba(245,158,11,0.18); color: #FBBF24; border: 1px solid rgba(251,191,36,0.45); }
    .ag-pill-crit { background: rgba(239,68,68,0.22); color: #F87171; border: 1px solid rgba(248,113,113,0.55); }
    @keyframes ag-pulse { 0%, 100% { opacity: 1.0; } 50% { opacity: 0.68; } }
    .ag-alarm-banner {
        padding: 0.65rem 1rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 0.96rem;
        margin-bottom: 0.6rem;
        letter-spacing: 0.02em;
    }
    .ag-alarm-critical {
        background: linear-gradient(90deg, #991B1B, #DC2626);
        color: #FFFFFF;
        border: 1px solid #FCA5A5;
        animation: ag-pulse 1.0s ease-in-out infinite;
    }
    .ag-alarm-advisory {
        background: linear-gradient(90deg, #92400E, #D97706);
        color: #FFFFFF;
        border: 1px solid #FDE68A;
    }
    .ag-alarm-confirm {
        background: rgba(161,98,7,0.85);
        color: #FEF9C3;
        border: 1px solid #FDE047;
    }
    div[data-testid="stMetric"] {
        background: #131B2E;
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 10px;
        padding: 0.55rem 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# CACHED RESOURCES
# ==========================================

@st.cache_resource
def get_monitor() -> MonitorState:
    return MonitorState()


@st.cache_resource
def get_video_port(_state: MonitorState):
    return start_video_server(_state)


@st.cache_resource
def get_shared_tracker():
    from modules.person_tracking import PersonTracker
    return PersonTracker(verbose=False)


@st.cache_resource
def get_shared_face_recognizer():
    return FaceRecognizer()


@st.cache_resource
def get_shared_audio_detector():
    from modules.audio_detection import AudioDetector
    return AudioDetector(
        vosk_model_path=str(config.VOSK_MODEL_PATH),
        debug=False,
        load_yamnet=True,
    )


def detect_model_availability() -> dict:
    models_dir = Path(config.MODELS_DIR)
    return {
        "YOLO11n": Path(config.YOLO_MODEL_PATH).is_file() or Path("yolo11n.pt").is_file(),
        "MediaPipe Hands": (models_dir / "hand_landmarker.task").is_file(),
        "MediaPipe Pose": (models_dir / "pose_landmarker_lite.task").is_file(),
        "YuNet Face": Path(config.FACE_DETECTOR_MODEL_PATH).is_file(),
        "SFace ID": Path(config.FACE_RECOGNIZER_MODEL_PATH).is_file(),
        "Vosk ASR": Path(config.VOSK_MODEL_PATH).is_dir(),
        "YAMNet ONNX": Path(getattr(config, "YAMNET_ONNX_MODEL_PATH", models_dir / "yamnet.onnx")).is_file(),
        "YAMNet TF": (models_dir / "yamnet" / "saved_model.pb").is_file(),
        "Distress Head": (models_dir / "yamnet_distress_head.npz").is_file(),
    }


def render_browser_alarm(level: str) -> None:
    if level not in ("CONFIRM", "ADVISORY", "CRITICAL"):
        return
    b64 = get_alarm_wav_base64(level)
    st.markdown(
        f'<audio autoplay style="display:none"><source src="data:audio/wav;base64,{b64}" type="audio/wav"></audio>',
        unsafe_allow_html=True,
    )


def make_risk_gauge(score: float, level: str) -> go.Figure:
    color = {"NORMAL": "#10B981", "CONFIRM": "#FACC15", "ADVISORY": "#F97316", "CRITICAL": "#EF4444"}.get(level, "#00D4FF")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(score) * 100, 1),
            number={"suffix": "%", "font": {"color": "#F2F7FF", "size": 30}},
            title={"text": f"Risk Score · {level}", "font": {"color": "#9BB0CC", "size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748B"},
                "bar": {"color": color, "thickness": 0.35},
                "bgcolor": "#0F172A",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(16,185,129,0.18)"},
                    {"range": [30, 60], "color": "rgba(250,204,21,0.18)"},
                    {"range": [60, 90], "color": "rgba(249,115,22,0.22)"},
                    {"range": [90, 100], "color": "rgba(239,68,68,0.26)"},
                ],
                "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.85, "value": float(score) * 100},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=42, b=10),
        height=230,
    )
    return fig


def make_sparkline(values, title: str, y_label: str, color: str = "#00D4FF", y_range=None) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            y=list(values),
            mode="lines",
            line={"color": color, "width": 2},
            fill="tozeroy",
            fillcolor="rgba(0,212,255,0.10)" if color == "#00D4FF" else "rgba(249,115,22,0.14)",
        )
    )
    fig.update_layout(
        title={"text": title, "font": {"size": 12, "color": "#9BB0CC"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,27,46,0.55)",
        margin=dict(l=32, r=10, t=28, b=20),
        height=145,
        xaxis={"showgrid": False, "showticklabels": False},
        yaxis={"title": y_label, "gridcolor": "rgba(148,163,184,0.12)", "range": y_range},
        showlegend=False,
    )
    return fig


def _render_banner(level: str, message: str) -> None:
    if level == "CRITICAL":
        cls, prefix = "ag-alarm-critical", "MASTER WARNING — CRITICAL"
    elif level == "ADVISORY":
        cls, prefix = "ag-alarm-advisory", "MASTER CAUTION — ADVISORY"
    elif level == "CONFIRM":
        cls, prefix = "ag-alarm-confirm", "ATTENTION — CONFIRM SIGNAL"
    else:
        return
    st.markdown(
        f'<div class="ag-alarm-banner {cls}">🚨 {prefix}: {html.escape(str(message))}</div>',
        unsafe_allow_html=True,
    )


monitor = get_monitor()
video_port = get_video_port(monitor)
IS_CLOUD = os.environ.get("AEROGUARD_CLOUD_MODE", "0") == "1" or (
    not Path("/dev/video0").exists() and sys.platform != "win32"
)

# ==========================================
# HEADER
# ==========================================

snap_top = monitor.snapshot()
cur_level = snap_top["alert_level"]
pill_cls = {"NORMAL": "ag-pill-ok", "CONFIRM": "ag-pill-warn", "ADVISORY": "ag-pill-warn", "CRITICAL": "ag-pill-crit"}.get(cur_level, "ag-pill-info")
env_label = "CLOUD DEMO READY" if IS_CLOUD else "LOCAL + CLOUD READY"

st.markdown(
    f"""
    <div class="ag-hero">
      <div>
        <div class="ag-hero-title">✈️ AEROGUARD AI</div>
        <div class="ag-hero-sub">Multimodal Cockpit Emergency Detection &amp; Advisory Risk Assessment</div>
      </div>
      <div>
        <span class="ag-pill ag-pill-info">{env_label}</span>
        <span class="ag-pill {pill_cls}">STATUS: {html.escape(cur_level)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# SIDEBAR CONTROLS
# ==========================================

with st.sidebar:
    st.markdown("### 🎛️ Cockpit Controls")
    c1, c2 = st.columns(2)
    with c1:
        start_btn = st.button("▶ Start", width="stretch", disabled=snap_top["running"] or IS_CLOUD)
    with c2:
        stop_btn = st.button("■ Stop", width="stretch", disabled=not snap_top["running"])
    if start_btn:
        start_monitoring(monitor)
        st.rerun()
    if stop_btn:
        stop_monitoring(monitor)
        st.rerun()
    if IS_CLOUD:
        st.caption("Cloud mode detected: local webcam capture disabled. Use **Analyze Media** or **Scenario Simulator**.")

    st.divider()
    st.markdown("### 🔊 Audible Alarm")
    _alarm_snap = snap_top.get("alarm_status", {})
    _level_opts = ["CONFIRM", "ADVISORY", "CRITICAL"]
    _cur_min = str(_alarm_snap.get("min_level", getattr(config, "ALARM_MIN_LEVEL", "CONFIRM")))
    _min_idx = _level_opts.index(_cur_min) if _cur_min in _level_opts else 0

    alarm_enabled = st.toggle("Enable Alarm", value=bool(_alarm_snap.get("enabled", True)))
    alarm_min_level = st.selectbox("Trigger At", _level_opts, index=_min_idx)
    monitor.alarm.set_config(enabled=alarm_enabled, min_level=alarm_min_level)
    if st.button("🔔 Test Alarm Tone", width="stretch"):
        monitor.alarm.trigger(alarm_min_level, "Manual test", force=True)
        render_browser_alarm(alarm_min_level)

    st.divider()
    st.markdown("### 🧠 Model Stack")
    avail = detect_model_availability()
    for name, ok in avail.items():
        st.write(f"{'🟢' if ok else '⚪'} {name}")

    st.divider()
    rec_counts = monitor.recorder.summary_counts()
    st.caption(f"Black Box: **{rec_counts.get('TOTAL', 0)}** logged · **{rec_counts.get('UNACKNOWLEDGED', 0)}** unack")
    st.caption("Advisory research prototype only. Not certified for aviation control.")

# ==========================================
# MAIN NAVIGATION TABS
# ==========================================

if IS_CLOUD:
    tab_sim, tab_media, tab_enroll, tab_log, tab_live = st.tabs([
        "🎮 Scenario Simulator",
        "🧪 Analyze Media",
        "🧑‍✈️ Crew Enrollment",
        "🗄️ Black Box",
        "📡 Live Cockpit (Local)",
    ])
else:
    tab_live, tab_media, tab_sim, tab_enroll, tab_log = st.tabs([
        "📡 Live Cockpit",
        "🧪 Analyze Media",
        "🎮 Scenario Simulator",
        "🧑‍✈️ Crew Enrollment",
        "🗄️ Black Box",
    ])

# ------------------------------------------
# TAB 1: LIVE COCKPIT MONITOR
# ------------------------------------------
with tab_live:
    cam_col, evt_col = st.columns([3, 2], gap="medium")
    with cam_col:
        st.subheader("Live Camera Feed")
        if IS_CLOUD:
            st.info(
                "This instance is hosted online without a local hardware webcam. "
                "Switch to **🧪 Analyze Media** to test with your browser camera/mic or file uploads, "
                "or **🎮 Scenario Simulator** to trigger live multimodal cockpit alerts instantly!"
            )
        elif video_port is None:
            st.error("Video server unavailable (ports 8765–8774 busy).")
        else:
            st.markdown(
                f'<img src="http://127.0.0.1:{video_port}/video" '
                f'style="width:100%;max-height:440px;object-fit:contain;border-radius:10px;'
                f'background:#090D16;border:1px solid rgba(0,212,255,0.22);" alt="Live cockpit feed">',
                unsafe_allow_html=True,
            )

    @st.fragment(run_every=1.5)
    def live_events_fragment():
        data = monitor.snapshot()
        st.subheader("Live Event Feed")
        st.caption(f"{len(data['events'])} recent · refreshed {datetime.now().strftime('%H:%M:%S')}")
        if data["events"]:
            st.dataframe(data["events"], width="stretch", hide_index=True, height=370)
        else:
            st.info("No live events recorded yet.")

    with evt_col:
        live_events_fragment()

    @st.fragment(run_every=2.0)
    def live_telemetry_fragment():
        data = monitor.snapshot()
        fusion = data.get("fusion_result", {})
        fusion_lvl = fusion.get("system_level", "NORMAL")
        cam_h = data.get("camera_health", {})
        aud_h = data.get("audio_health", {})
        eff_level = get_effective_alarm_level(cam_h, fusion_lvl)

        if eff_level != "NORMAL":
            alerts = fusion.get("alerts", [])
            msg = cam_h.get("message") if cam_h.get("alert_active") else (
                alerts[0].get("message", f"Active {fusion_lvl}") if alerts else f"Active {fusion_lvl}"
            )
            bc1, bc2 = st.columns([5, 1])
            with bc1:
                _render_banner(eff_level, msg)
            with bc2:
                if st.button("✅ Acknowledge", key="ack_live_btn", width="stretch"):
                    monitor.acknowledge_active("SYSTEM", eff_level)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Camera", data["camera_status"])
        m2.metric("Mic", data["audio_status"])
        m3.metric("Risk Level", fusion_lvl)
        m4.metric("Occupants", data["detected_people_count"])
        m5.metric("AI Latency", f"{data['ai_ms']} ms")

        g1, g2, g3 = st.columns([1.2, 1.4, 1.4])
        assessments = fusion.get("assessments", [])
        top_score = max((a.get("risk_score", 0.0) for a in assessments), default=0.0)
        with g1:
            st.plotly_chart(make_risk_gauge(top_score, fusion_lvl), width="stretch")
        with g2:
            st.plotly_chart(
                make_sparkline(
                    data.get("audio_level_history") or [-80.0],
                    "Microphone Level (dBFS)", "dBFS", color="#00D4FF", y_range=[-90, 0],
                ),
                width="stretch",
            )
        with g3:
            r_vals = [x["score"] * 100 for x in data.get("risk_history", [])] or [0.0]
            st.plotly_chart(
                make_sparkline(r_vals, "Fusion Risk Timeline (%)", "%", color="#F97316", y_range=[0, 100]),
                width="stretch",
            )

        hc1, hc2 = st.columns(2)
        with hc1:
            st.markdown(f"**Camera Health:** `{cam_h.get('condition', 'NOT CHECKED')}` · Sharp Object: `{data.get('sharp_object_status', 'NONE')}`")
            st.caption(f"FPS: {data['video_fps']} out / {data['capture_fps']} cam · Problem timer: {cam_h.get('problem_seconds', 0)}s")
        with hc2:
            audio = data.get("audio_result") or {}
            st.markdown(f"**Audio Health:** `{aud_h.get('condition', 'NOT CHECKED')}` · Level: `{data['audio_level']:.1f} dBFS`")
            st.caption(
                f"YAMNet: {audio.get('best_class') or '—'} ({float(audio.get('best_class_confidence', 0)):.2f}) · "
                f"Vosk: {repr(audio.get('speech_transcript') or audio.get('speech_partial') or '')}"
            )

        people = data.get("detected_people", [])
        if people:
            rows = [
                {
                    "ID": f"P{p.get('id')}",
                    "Crew Identity": f"{p.get('identity', 'NO_FACE')} ({p.get('role', 'unverified')})",
                    "Posture": p.get("posture", "N/A"),
                    "Gesture": p.get("gesture_summary", "N/A"),
                    "Events": ", ".join(p.get("events", [])) or "None",
                }
                for p in people
            ]
            st.dataframe(rows, width="stretch", hide_index=True)

    live_telemetry_fragment()

# ------------------------------------------
# TAB 2: ANALYZE MEDIA (CLOUD & BROWSER READY)
# ------------------------------------------
with tab_media:
    st.subheader("Browser Capture & File Analysis")
    st.caption("Works anywhere — online or offline — with zero local webcam/mic drivers needed.")
    mode = st.radio(
        "Choose input source",
        ["📸 Browser Camera Snapshot", "🖼️ Upload Image", "🎬 Upload Video Clip", "🎙️ Upload / Record Audio"],
        horizontal=True,
    )

    if mode == "📸 Browser Camera Snapshot":
        cam_img = st.camera_input("Capture a cockpit / desk frame")
        if cam_img is not None:
            file_bytes = np.asarray(bytearray(cam_img.getvalue()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            with st.spinner("Running YOLO11n + Sharp-Object + YuNet/SFace + Camera Health..."):
                res = analyze_image(img_bgr, tracker=get_shared_tracker(), face_recognizer=get_shared_face_recognizer())
            col_l, col_r = st.columns([3, 2])
            with col_l:
                st.image(cv2.cvtColor(res["annotated_bgr"], cv2.COLOR_BGR2RGB), width="stretch")
            with col_r:
                lvl = res["fusion_result"]["system_level"]
                _render_banner(lvl, f"Detected {len(res['people'])} occupant(s), camera {res['camera_condition']}")
                st.metric("Fusion Level", lvl)
                st.metric("Inference Time", f"{res['elapsed_ms']} ms")
                st.json({"camera": res["camera_condition"], "sharp_object": res["sharp_object"]["status_text"], "faces": res["face_result"]["status_text"], "fusion": res["fusion_result"]})

    elif mode == "🖼️ Upload Image":
        up_img = st.file_uploader("Upload JPG/PNG/WEBP", type=["jpg", "jpeg", "png", "webp"])
        if up_img is not None:
            file_bytes = np.asarray(bytearray(up_img.getvalue()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            with st.spinner("Analyzing image..."):
                res = analyze_image(img_bgr, tracker=get_shared_tracker(), face_recognizer=get_shared_face_recognizer())
            c1, c2 = st.columns([3, 2])
            with c1:
                st.image(cv2.cvtColor(res["annotated_bgr"], cv2.COLOR_BGR2RGB), width="stretch")
            with c2:
                st.metric("Occupants Detected", len(res["people"]))
                st.metric("Camera Health", res["camera_condition"])
                st.metric("Latency", f"{res['elapsed_ms']} ms")
                st.json(res["fusion_result"])

    elif mode == "🎬 Upload Video Clip":
        up_vid = st.file_uploader("Upload MP4/AVI/MOV/MKV", type=["mp4", "avi", "mov", "mkv", "webm"])
        max_f = st.slider("Sampled frames", 4, 24, 10)
        if up_vid is not None and st.button("▶ Analyze Video", type="primary"):
            with st.spinner(f"Sampling {max_f} frames across video..."):
                vrep = analyze_video_sample(
                    up_vid.getvalue(), up_vid.name,
                    tracker=get_shared_tracker(),
                    face_recognizer=get_shared_face_recognizer(),
                    max_frames=max_f,
                )
            st.metric("Peak Risk Level", vrep["peak_level"])
            st.caption(f"Duration: {vrep['duration_seconds']} s · Analyzed: {vrep['frames_analyzed']} frames")
            st.dataframe(vrep["timeline"], width="stretch", hide_index=True)
            if vrep["thumbnails_bgr"]:
                cols = st.columns(min(3, len(vrep["thumbnails_bgr"])))
                for i, thumb in enumerate(vrep["thumbnails_bgr"]):
                    cols[i % 3].image(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB), width="stretch")

    elif mode == "🎙️ Upload / Record Audio":
        ac1, ac2 = st.columns(2)
        with ac1:
            rec_audio = st.audio_input("Record from browser microphone")
        with ac2:
            up_audio = st.file_uploader("Or upload WAV/MP3/OGG/FLAC", type=["wav", "mp3", "ogg", "flac", "m4a"])
        chosen = rec_audio or up_audio
        if chosen is not None and st.button("▶ Analyze Audio", type="primary"):
            with st.spinner("Running Vosk keywords + YAMNet distress detection..."):
                try:
                    aud_det = get_shared_audio_detector()
                    arep = analyze_audio_clip(chosen.getvalue(), getattr(chosen, "name", "mic.wav"), aud_det)
                    lvl = arep["fusion_result"]["system_level"]
                    if lvl != "NORMAL":
                        _render_banner(lvl, f"Audio distress: {arep['audio_result'].get('distress_type')}")
                        if alarm_enabled:
                            render_browser_alarm(lvl)
                    a1, a2, a3 = st.columns(3)
                    a1.metric("Duration", f"{arep['duration_seconds']} s")
                    a2.metric("Level", f"{arep['metrics']['dbfs']:.1f} dBFS")
                    a3.metric("Fusion Level", lvl)
                    if arep["waveform_preview"]:
                        st.plotly_chart(
                            make_sparkline(arep["waveform_preview"], "Audio Waveform", "Amp", color="#00D4FF"),
                            width="stretch",
                        )
                    st.json(arep["audio_result"])
                except Exception as exc:
                    st.error(f"Audio model unavailable in this environment: {exc}")

# ------------------------------------------
# TAB 3: INTERACTIVE SCENARIO SIMULATOR
# ------------------------------------------
with tab_sim:
    st.subheader("Interactive Cockpit Emergency Simulator")
    st.caption(
        "Test AeroGuard AI's real `FusionEngine`, reliability weighting, multi-person audio propagation, "
        "audible warnings, and Black Box persistence with one click."
    )
    sc_ids = list(SCENARIOS.keys())
    selected_id = st.selectbox(
        "Select Emergency Scenario",
        sc_ids,
        format_func=lambda k: f"{SCENARIOS[k].title} (expected: {SCENARIOS[k].expected_level})",
    )
    spec = SCENARIOS[selected_id]
    st.info(f"**{spec.title}** — {spec.subtitle}  \nCamera condition: `{spec.camera_condition}`")

    sc_btn1, sc_btn2 = st.columns([1, 3])
    log_to_bb = sc_btn2.checkbox("Record alerts to Black Box SQLite DB", value=True)
    if sc_btn1.button("🚨 Run Scenario", type="primary", width="stretch"):
        out = run_scenario(selected_id, recorder=monitor.recorder if log_to_bb else None)
        res = out["result"]
        lvl = res["system_level"]
        if lvl != "NORMAL":
            _render_banner(lvl, res["alerts"][0]["message"] if res["alerts"] else spec.title)
            if alarm_enabled and ALARM_LEVEL_RANK.get(lvl, 0) >= ALARM_LEVEL_RANK.get(alarm_min_level, 1):
                render_browser_alarm(lvl)
        else:
            st.success("All clear — cockpit status NORMAL.")

        sg1, sg2 = st.columns([1.2, 2])
        top_score = max((a.get("risk_score", 0.0) for a in res.get("assessments", [])), default=0.0)
        with sg1:
            st.plotly_chart(make_risk_gauge(top_score, lvl), width="stretch")
        with sg2:
            if res["assessments"]:
                sig_rows = []
                for a in res["assessments"]:
                    for sig in a["signals"]:
                        sig_rows.append({
                            "Person": str(a["person_id"]),
                            "Signal": sig["name"],
                            "Source": sig["source"],
                            "Weight": sig["weight"],
                        })
                df_sig = pd.DataFrame(sig_rows)
                st.dataframe(df_sig, width="stretch", hide_index=True)
                bar_fig = go.Figure(
                    go.Bar(x=df_sig["Signal"], y=df_sig["Weight"], marker_color="#00D4FF")
                )
                bar_fig.update_layout(
                    title="Contributing Signal Weights",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(19,27,46,0.55)",
                    height=200,
                    margin=dict(l=30, r=10, t=35, b=20),
                )
                st.plotly_chart(bar_fig, width="stretch")
            else:
                st.caption("No risk signals emitted in this scenario.")

# ------------------------------------------
# TAB 4: CREW ENROLLMENT (BROWSER + LOCAL)
# ------------------------------------------
with tab_enroll:
    st.subheader("Authorized Crew Face Enrollment (YuNet + SFace)")
    st.caption(
        "Enroll pilot/crew profiles directly from your browser camera or uploaded photos. "
        "Rebuilds `models/face_gallery_cache.npz` automatically."
    )
    ec1, ec2 = st.columns([1.2, 1])
    with ec1:
        crew_name = st.text_input("Full Name", placeholder="e.g., Capt. Alex Rivera")
        crew_role = st.selectbox("Crew Role", list(VALID_ROLES))
        enroll_cam = st.camera_input("Capture enrollment photo (optional)")
        enroll_files = st.file_uploader("Or upload 1+ clear face photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
        if st.button("💾 Save Profile & Rebuild Gallery", type="primary"):
            if not crew_name.strip():
                st.warning("Enter a crew member name first.")
            else:
                dataset_dir = Path(config.FACE_DATASET_DIR)
                saved = 0
                raw_imgs = []
                if enroll_cam is not None:
                    raw_imgs.append(("cam", enroll_cam.getvalue()))
                for f in enroll_files or []:
                    raw_imgs.append((Path(f.name).stem, f.getvalue()))
                if not raw_imgs:
                    st.warning("Capture or upload at least one photo.")
                else:
                    fr = get_shared_face_recognizer()
                    for tag, b in raw_imgs:
                        arr = np.asarray(bytearray(b), dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is None:
                            continue
                        faces = fr.extract_faces_and_features(img)
                        if len(faces) == 1:
                            save_enrolled_image(img, crew_name, crew_role, dataset_dir, tag=tag)
                            saved += 1
                        else:
                            st.warning(f"Skipped `{tag}`: detected {len(faces)} face(s) (need exactly 1).")
                    if saved > 0:
                        update_roster(dataset_dir, crew_name, crew_role, saved)
                        count = rebuild_gallery_cache(dataset_dir)
                        get_shared_face_recognizer.clear()
                        st.success(f"Enrolled **{crew_name}** ({saved} valid photo(s)). Total profiles: **{count}**.")

    with ec2:
        st.markdown("**Current Enrolled Roster**")
        roster_path = Path(config.FACE_DATASET_DIR) / "enrolment_roster.json"
        if roster_path.exists():
            try:
                roster = json.loads(roster_path.read_text(encoding="utf-8"))
                st.dataframe(roster, width="stretch", hide_index=True)
                del_names = [f"{r['role']}/{slugify(r['name'])}" for r in roster]
                if del_names:
                    to_del = st.selectbox("Remove profile", del_names)
                    if st.button("🗑️ Delete Selected Profile"):
                        target = Path(config.FACE_DATASET_DIR) / to_del
                        if target.exists():
                            shutil.rmtree(target, ignore_errors=True)
                        new_roster = [r for r in roster if f"{r['role']}/{slugify(r['name'])}" != to_del]
                        roster_path.write_text(json.dumps(new_roster, indent=2), encoding="utf-8")
                        rebuild_gallery_cache(Path(config.FACE_DATASET_DIR))
                        get_shared_face_recognizer.clear()
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not read roster: {exc}")
        else:
            st.info("No crew profiles enrolled yet. While empty, face recognition stays in UNCONFIGURED mode (no false intruder alarms).")

# ------------------------------------------
# TAB 5: BLACK BOX (INCIDENT LOG & EXPORTS)
# ------------------------------------------
with tab_log:
    st.subheader("Black Box — Persistent Incident Recorder")
    counts = monitor.recorder.summary_counts()
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Total Incidents", counts.get("TOTAL", 0))
    b2.metric("Critical / Error", counts.get("CRITICAL", 0) + counts.get("ERROR", 0))
    b3.metric("Advisory / Warn", counts.get("ADVISORY", 0) + counts.get("WARNING", 0))
    b4.metric("Unacknowledged", counts.get("UNACKNOWLEDGED", 0))

    fc1, fc2, fc3 = st.columns([2, 1, 1])
    lvl_filter = fc1.multiselect("Filter levels", ["CRITICAL", "ADVISORY", "CONFIRM", "ERROR", "WARNING", "INFO"], default=[])
    unack_only = fc2.checkbox("Unacknowledged only", value=False)
    limit_rows = fc3.number_input("Limit", min_value=10, max_value=1000, value=100, step=10)

    items = monitor.recorder.list_incidents(
        limit=int(limit_rows),
        levels=lvl_filter or None,
        unacknowledged_only=unack_only,
    )
    if items:
        st.dataframe(
            [
                {
                    "ID": it["id"],
                    "UTC": it["timestamp_utc"],
                    "Level": it["level"],
                    "Source": it["source"],
                    "Person": it["person_id"] or "—",
                    "Score": it["risk_score"] if it["risk_score"] is not None else "—",
                    "Message": it["message"],
                    "Ack": "✅" if it["acknowledged"] else "⏳",
                }
                for it in items
            ],
            width="stretch",
            hide_index=True,
        )
        ac_l, ac_r = st.columns([1, 2])
        ack_id = ac_l.number_input("Incident ID to acknowledge", min_value=1, value=int(items[0]["id"]), step=1)
        if ac_r.button("✅ Mark Acknowledged"):
            if monitor.recorder.acknowledge(int(ack_id)):
                st.success(f"Incident #{int(ack_id)} acknowledged.")
                st.rerun()

        snaps = [it["snapshot_path"] for it in items if it.get("snapshot_path") and Path(it["snapshot_path"]).is_file()]
        if snaps:
            st.markdown("**Captured Incident Snapshots**")
            scols = st.columns(min(4, len(snaps[:4])))
            for i, sp in enumerate(snaps[:4]):
                scols[i].image(sp, caption=Path(sp).name, width="stretch")
    else:
        st.info("No incidents logged yet. Trigger a scenario in **Scenario Simulator** or start live monitoring.")

    ex1, ex2, ex3 = st.columns(3)
    ex1.download_button("⬇️ Export CSV", data=monitor.recorder.export_csv(), file_name="aeroguard_incidents.csv", mime="text/csv", width="stretch")
    ex2.download_button("⬇️ Export JSON", data=monitor.recorder.export_json(), file_name="aeroguard_incidents.json", mime="application/json", width="stretch")
    if ex3.button("🧹 Clear Log", width="stretch"):
        monitor.recorder.clear_all()
        st.rerun()

st.divider()
st.caption(
    "AeroGuard AI · Revamped Open-Source Cockpit Safety Prototype · "
    "Advisory research tool only — not certified for aviation operations or flight controls."
)
