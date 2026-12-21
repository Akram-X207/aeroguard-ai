"""
AeroGuard AI — Gradio Cloud Frontend (Hugging Face ZeroGPU Ready).

Wraps the exact same `aeroguard/` engine and `modules/` detectors as `main.py`
in a dark aviation HUD Gradio interface for free ZeroGPU hosting.

Advisory research prototype only — not certified for aviation safety or control.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from functools import lru_cache
import html
import json
from pathlib import Path
import tempfile
from typing import Optional

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

cv2.setNumThreads(2)

try:
    import spaces  # Hugging Face ZeroGPU decorator (optional locally)
except ImportError:
    spaces = None

import config
from aeroguard.media_analyzer import analyze_audio_clip, analyze_image, analyze_video_sample
from aeroguard.simulator import SCENARIOS, run_scenario
from modules.alarm import get_alarm_wav_base64
from modules.face_recognition import FaceRecognizer
from modules.incident_recorder import IncidentRecorder

recorder = IncidentRecorder()


# ------------------------------------------------------------------
# LAZY CACHED MODELS
# ------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_tracker():
    from modules.person_tracking import PersonTracker
    return PersonTracker(verbose=False)


@lru_cache(maxsize=1)
def get_face_recognizer():
    return FaceRecognizer()


@lru_cache(maxsize=1)
def get_audio_detector():
    from modules.audio_detection import AudioDetector
    return AudioDetector(
        vosk_model_path=str(config.VOSK_MODEL_PATH),
        debug=False,
        load_yamnet=True,
    )


def _gpu_wrap(fn):
    if spaces is not None:
        return spaces.GPU(fn)
    return fn


# ------------------------------------------------------------------
# UI VISUAL HELPERS
# ------------------------------------------------------------------

def _banner_html(level: str, message: str, with_audio: bool = False) -> str:
    level = str(level or "NORMAL").upper()
    colors = {
        "NORMAL": ("#064E3B", "#10B981", "#ECFDF5", "ALL CLEAR — NORMAL"),
        "CONFIRM": ("#713F12", "#FACC15", "#FEF9C3", "ATTENTION — CONFIRM SIGNAL"),
        "ADVISORY": ("#7C2D12", "#F97316", "#FFF7ED", "MASTER CAUTION — ADVISORY"),
        "CRITICAL": ("#7F1D1D", "#EF4444", "#FEF2F2", "MASTER WARNING — CRITICAL"),
    }
    bg, border, fg, prefix = colors.get(level, colors["NORMAL"])
    audio_tag = ""
    if with_audio and level in ("CONFIRM", "ADVISORY", "CRITICAL"):
        b64 = get_alarm_wav_base64(level)
        audio_tag = (
            f'<audio controls autoplay style="height:28px;margin-top:8px;">'
            f'<source src="data:audio/wav;base64,{b64}" type="audio/wav"></audio>'
        )
    return (
        f'<div style="background:{bg};border:1px solid {border};border-radius:10px;'
        f'padding:12px 16px;color:{fg};font-family:system-ui,sans-serif;">'
        f'<div style="font-weight:800;letter-spacing:0.04em;font-size:15px;">{prefix}</div>'
        f'<div style="font-size:13px;opacity:0.92;margin-top:3px;">{html.escape(str(message))}</div>'
        f'{audio_tag}</div>'
    )


def _make_risk_gauge(score: float, level: str) -> go.Figure:
    color = {
        "NORMAL": "#10B981",
        "CONFIRM": "#FACC15",
        "ADVISORY": "#F97316",
        "CRITICAL": "#EF4444",
    }.get(level, "#00D4FF")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(score) * 100.0, 1),
            number={"suffix": "%", "font": {"color": "#F2F7FF", "size": 32}},
            title={"text": f"Fusion Risk · {level}", "font": {"color": "#9BB0CC", "size": 14}},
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
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#0B1020",
        plot_bgcolor="#0B1020",
        margin=dict(l=20, r=20, t=42, b=10),
        height=240,
    )
    return fig


def _make_signal_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not df.empty:
        fig.add_trace(
            go.Bar(
                x=df["Signal"],
                y=df["Weight"],
                marker_color="#00D4FF",
                text=df["Source"],
                textposition="auto",
            )
        )
    fig.update_layout(
        title={"text": "Contributing Signal Weights", "font": {"color": "#9BB0CC", "size": 13}},
        paper_bgcolor="#0B1020",
        plot_bgcolor="#131B2E",
        font={"color": "#E6EEF8"},
        margin=dict(l=32, r=14, t=38, b=28),
        height=240,
        yaxis={"range": [0, 0.5]},
    )
    return fig


def _make_waveform_chart(values, title: str = "Audio Waveform") -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            y=list(values),
            mode="lines",
            line={"color": "#00D4FF", "width": 1.8},
            fill="tozeroy",
            fillcolor="rgba(0,212,255,0.12)",
        )
    )
    fig.update_layout(
        title={"text": title, "font": {"color": "#9BB0CC", "size": 13}},
        paper_bgcolor="#0B1020",
        plot_bgcolor="#131B2E",
        font={"color": "#E6EEF8"},
        margin=dict(l=32, r=12, t=34, b=22),
        height=190,
        xaxis={"showgrid": False, "showticklabels": False},
    )
    return fig


# ------------------------------------------------------------------
# CALLBACKS
# ------------------------------------------------------------------

SCENARIO_CHOICES = [
    (f"{spec.title} ({spec.expected_level})", sid)
    for sid, spec in SCENARIOS.items()
]


def on_run_scenario(scenario_id: str, log_to_bb: bool, play_alarm: bool):
    out = run_scenario(scenario_id, recorder=recorder if log_to_bb else None)
    spec = out["scenario"]
    res = out["result"]
    lvl = res["system_level"]
    msg = res["alerts"][0]["message"] if res["alerts"] else spec.subtitle
    top_score = max((a.get("risk_score", 0.0) for a in res.get("assessments", [])), default=0.0)

    rows = []
    for a in res.get("assessments", []):
        for sig in a.get("signals", []):
            rows.append({
                "Person": str(a["person_id"]),
                "Signal": sig["name"],
                "Source": sig["source"],
                "Weight": sig["weight"],
            })
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Person", "Signal", "Source", "Weight"])
    return (
        _banner_html(lvl, msg, with_audio=play_alarm),
        _make_risk_gauge(top_score, lvl),
        _make_signal_chart(df),
        df,
        json.dumps(res, indent=2),
    )


@_gpu_wrap
def on_analyze_image(img_rgb: Optional[np.ndarray]):
    if img_rgb is None:
        return None, _banner_html("NORMAL", "Upload or capture an image to analyze."), {}, _make_risk_gauge(0.0, "NORMAL")
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    rep = analyze_image(img_bgr, tracker=get_tracker(), face_recognizer=get_face_recognizer())
    ann_rgb = cv2.cvtColor(rep["annotated_bgr"], cv2.COLOR_BGR2RGB)
    fusion = rep["fusion_result"]
    lvl = fusion["system_level"]
    top_score = max((a.get("risk_score", 0.0) for a in fusion.get("assessments", [])), default=0.0)
    msg = f"Occupants: {len(rep['people'])} | Camera: {rep['camera_condition']} | Latency: {rep['elapsed_ms']} ms"
    details = {
        "camera_condition": rep["camera_condition"],
        "occupants": len(rep["people"]),
        "sharp_object": rep["sharp_object"]["status_text"],
        "face_verification": rep["face_result"]["status_text"],
        "elapsed_ms": rep["elapsed_ms"],
        "fusion": fusion,
    }
    return ann_rgb, _banner_html(lvl, msg), details, _make_risk_gauge(top_score, lvl)


def on_analyze_audio(audio_path: Optional[str], play_alarm: bool):
    if not audio_path:
        return _banner_html("NORMAL", "Record or upload an audio clip first."), _make_waveform_chart([0.0]), {}
    data = Path(audio_path).read_bytes()
    det = get_audio_detector()
    arep = analyze_audio_clip(data, Path(audio_path).name, det)
    fusion = arep["fusion_result"]
    lvl = fusion["system_level"]
    ar = arep["audio_result"]
    msg = (
        f"Duration: {arep['duration_seconds']}s | Level: {arep['metrics']['dbfs']:.1f} dBFS | "
        f"Top sound: {ar.get('best_class') or '—'} | Type: {ar.get('distress_type') or 'None'}"
    )
    wave = arep["waveform_preview"] or [0.0]
    return _banner_html(lvl, msg, with_audio=play_alarm), _make_waveform_chart(wave), arep["audio_result"]


@_gpu_wrap
def on_analyze_video(video_path: Optional[str], max_frames: int):
    if not video_path:
        return _banner_html("NORMAL", "Upload a video clip to analyze."), pd.DataFrame(), []
    data = Path(video_path).read_bytes()
    vrep = analyze_video_sample(
        data, Path(video_path).name,
        tracker=get_tracker(),
        face_recognizer=get_face_recognizer(),
        max_frames=int(max_frames),
    )
    lvl = vrep["peak_level"]
    msg = f"Duration: {vrep['duration_seconds']}s | Analyzed: {vrep['frames_analyzed']} frames | Peak Risk: {lvl}"
    df = pd.DataFrame(vrep["timeline"])
    gallery = [cv2.cvtColor(th, cv2.COLOR_BGR2RGB) for th in vrep["thumbnails_bgr"]]
    return _banner_html(lvl, msg), df, gallery


def _black_box_table():
    items = recorder.list_incidents(limit=100)
    if not items:
        return pd.DataFrame(columns=["ID", "UTC", "Level", "Source", "Person", "Score", "Message", "Ack"])
    return pd.DataFrame([
        {
            "ID": it["id"],
            "UTC": it["timestamp_utc"],
            "Level": it["level"],
            "Source": it["source"],
            "Person": it["person_id"] or "—",
            "Score": it["risk_score"] if it["risk_score"] is not None else "—",
            "Message": it["message"],
            "Ack": "YES" if it["acknowledged"] else "NO",
        }
        for it in items
    ])


def _summary_md():
    c = recorder.summary_counts()
    return (
        f"**Total Logged:** `{c.get('TOTAL', 0)}` &nbsp;|&nbsp; "
        f"**Critical/Error:** `{c.get('CRITICAL', 0) + c.get('ERROR', 0)}` &nbsp;|&nbsp; "
        f"**Advisory/Warn:** `{c.get('ADVISORY', 0) + c.get('WARNING', 0)}` &nbsp;|&nbsp; "
        f"**Unacknowledged:** `{c.get('UNACKNOWLEDGED', 0)}`"
    )


def on_ack(incident_id):
    if incident_id is not None:
        recorder.acknowledge(int(incident_id), "Acknowledged via web HUD")
    return _summary_md(), _black_box_table()


def on_clear_log():
    recorder.clear_all()
    return _summary_md(), _black_box_table()


def on_export(fmt: str):
    suffix = ".csv" if fmt == "csv" else ".json"
    content = recorder.export_csv() if fmt == "csv" else recorder.export_json()
    out = Path(tempfile.gettempdir()) / f"aeroguard_incidents{suffix}"
    out.write_text(content, encoding="utf-8")
    return str(out)


# ------------------------------------------------------------------
# BUILD DARK AVIATION HUD
# ------------------------------------------------------------------

CUSTOM_CSS = """
.gradio-container { max-width: 1400px !important; }
.ag-hero {
    background: linear-gradient(135deg, rgba(0,212,255,0.14) 0%, rgba(19,27,46,0.96) 70%);
    border: 1px solid rgba(0,212,255,0.32);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 12px;
}
"""

with gr.Blocks(title="AeroGuard AI — Cockpit Safety Monitor") as demo:
    gr.HTML(
        """
        <div class="ag-hero">
          <div style="font-size:24px;font-weight:800;letter-spacing:0.04em;color:#F2F7FF;">
            ✈️ AEROGUARD AI
          </div>
          <div style="font-size:13px;color:#9BB0CC;margin-top:3px;">
            Multimodal Cockpit Emergency Detection &amp; Advisory Risk Assessment ·
            YOLO11n · MediaPipe · YuNet/SFace · Vosk · YAMNet ONNX
          </div>
        </div>
        """
    )

    with gr.Tabs():
        # TAB 1: SCENARIO SIMULATOR
        with gr.Tab("🎮 Scenario Simulator"):
            gr.Markdown(
                "Run AeroGuard AI's real `FusionEngine`, multi-person audio propagation, "
                "sensor reliability scaling, and Black Box persistence with one click."
            )
            with gr.Row():
                sc_dropdown = gr.Dropdown(
                    choices=SCENARIO_CHOICES,
                    value="intruder_blade_distress",
                    label="Select Cockpit Emergency Scenario",
                    scale=3,
                )
                sc_log = gr.Checkbox(value=True, label="Log to Black Box", scale=1)
                sc_alarm = gr.Checkbox(value=True, label="Play Alarm Tone", scale=1)
                sc_btn = gr.Button("🚨 Run Scenario", variant="primary", scale=1)

            sc_banner = gr.HTML(_banner_html("NORMAL", "Select a scenario and click Run Scenario."))
            with gr.Row():
                sc_gauge = gr.Plot(_make_risk_gauge(0.0, "NORMAL"))
                sc_chart = gr.Plot(_make_signal_chart(pd.DataFrame()))
            sc_table = gr.Dataframe(label="Contributing Signals", interactive=False)
            with gr.Accordion("Raw FusionEngine JSON Output", open=False):
                sc_json = gr.JSON()

            sc_btn.click(
                on_run_scenario,
                inputs=[sc_dropdown, sc_log, sc_alarm],
                outputs=[sc_banner, sc_gauge, sc_chart, sc_table, sc_json],
            )

        # TAB 2: IMAGE / WEBCAM
        with gr.Tab("🖼️ Analyze Image / Webcam"):
            gr.Markdown("Upload an image or snap from your webcam for YOLO11n person + sharp-object + face + camera-health analysis.")
            with gr.Row():
                img_in = gr.Image(sources=["upload", "webcam"], type="numpy", label="Input Frame")
                img_out = gr.Image(type="numpy", label="HUD Annotated Output")
            img_btn = gr.Button("▶ Analyze Frame", variant="primary")
            img_banner = gr.HTML(_banner_html("NORMAL", "Waiting for image..."))
            with gr.Row():
                img_gauge = gr.Plot(_make_risk_gauge(0.0, "NORMAL"))
                img_json = gr.JSON(label="Detection Report")
            img_btn.click(
                on_analyze_image,
                inputs=[img_in],
                outputs=[img_out, img_banner, img_json, img_gauge],
            )

        # TAB 3: AUDIO / MIC
        with gr.Tab("🎙️ Analyze Audio / Mic"):
            gr.Markdown("Record from your browser microphone or upload WAV/MP3/OGG/FLAC. Runs offline **Vosk keywords** + **YAMNet ONNX** + trained distress head.")
            with gr.Row():
                aud_in = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Input Audio")
                aud_alarm = gr.Checkbox(value=True, label="Play Alarm on Distress")
            aud_btn = gr.Button("▶ Analyze Audio", variant="primary")
            aud_banner = gr.HTML(_banner_html("NORMAL", "Waiting for audio..."))
            aud_plot = gr.Plot(_make_waveform_chart([0.0]))
            aud_json = gr.JSON(label="Audio AI Report")
            aud_btn.click(
                on_analyze_audio,
                inputs=[aud_in, aud_alarm],
                outputs=[aud_banner, aud_plot, aud_json],
            )

        # TAB 4: VIDEO
        with gr.Tab("🎬 Analyze Video"):
            with gr.Row():
                vid_in = gr.Video(label="Upload Video Clip (MP4 / AVI / MOV)")
                vid_frames = gr.Slider(minimum=4, maximum=20, value=8, step=1, label="Frames to Sample")
            vid_btn = gr.Button("▶ Analyze Video", variant="primary")
            vid_banner = gr.HTML(_banner_html("NORMAL", "Waiting for video..."))
            vid_table = gr.Dataframe(label="Timeline Report", interactive=False)
            vid_gallery = gr.Gallery(label="Annotated Keyframes", columns=3, height="auto")
            vid_btn.click(
                on_analyze_video,
                inputs=[vid_in, vid_frames],
                outputs=[vid_banner, vid_table, vid_gallery],
            )

        # TAB 5: BLACK BOX
        with gr.Tab("🗄️ Black Box"):
            bb_summary = gr.Markdown(_summary_md())
            bb_table = gr.Dataframe(value=_black_box_table(), label="Incident Log (SQLite)", interactive=False)
            with gr.Row():
                bb_refresh = gr.Button("🔄 Refresh")
                bb_ack_id = gr.Number(label="Incident ID to Acknowledge", precision=0, value=1)
                bb_ack_btn = gr.Button("✅ Acknowledge", variant="primary")
                bb_clear_btn = gr.Button("🧹 Clear Log")
            with gr.Row():
                bb_csv_btn = gr.Button("⬇️ Generate CSV")
                bb_json_btn = gr.Button("⬇️ Generate JSON")
                bb_file = gr.File(label="Download Export")

            bb_refresh.click(lambda: (_summary_md(), _black_box_table()), outputs=[bb_summary, bb_table])
            bb_ack_btn.click(on_ack, inputs=[bb_ack_id], outputs=[bb_summary, bb_table])
            bb_clear_btn.click(on_clear_log, outputs=[bb_summary, bb_table])
            bb_csv_btn.click(lambda: on_export("csv"), outputs=[bb_file])
            bb_json_btn.click(lambda: on_export("json"), outputs=[bb_file])

    gr.Markdown(
        "---\n"
        "*AeroGuard AI · Revamped Open-Source Prototype · Advisory research tool only — "
        "not certified for aviation operations or flight-critical controls.*"
    )


if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate"),
        css=CUSTOM_CSS,
    )
