"""Aviation HUD-style OpenCV overlays for AeroGuard AI."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

SEVERITY_COLORS = {
    "ok": (72, 235, 130),
    "warn": (40, 185, 255),
    "alert": (60, 60, 255),
}

LEVEL_COLORS = {
    "NORMAL": (72, 235, 130),
    "CONFIRM": (40, 220, 255),
    "ADVISORY": (0, 165, 255),
    "CRITICAL": (50, 50, 255),
}


def draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    text_color: Tuple[int, int, int] = (245, 248, 255),
    bg_color: Tuple[int, int, int] = (14, 18, 26),
    font_scale: float = 0.45,
    thickness: int = 1,
    alpha: float = 0.78,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    h, w = img.shape[:2]
    px = max(2, min(int(x), max(2, w - tw - 10)))
    py = max(th + 5, min(int(y), max(th + 5, h - baseline - 4)))
    rx1, ry1 = max(0, px - 4), max(0, py - th - 4)
    rx2, ry2 = min(w, px + tw + 6), min(h, py + baseline + 4)

    roi = img[ry1:ry2, rx1:rx2]
    if roi.size > 0:
        overlay = roi.copy()
        overlay[:] = bg_color
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)
    cv2.putText(img, text, (px, py), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_corner_box(
    img: np.ndarray,
    bbox: Sequence[int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    corner_len: int = 18,
) -> None:
    """Clean tactical HUD corner brackets + faint outline."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cl = max(8, min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3))
    for (cx, cy, dx, dy) in (
        (x1, y1, cl, cl),
        (x2, y1, -cl, cl),
        (x1, y2, cl, -cl),
        (x2, y2, -cl, -cl),
    ):
        cv2.line(img, (cx, cy), (cx + dx, cy), color, thickness, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy), color, thickness, cv2.LINE_AA)


def format_event_short(event_name: str) -> str:
    upper = str(event_name).upper()
    if "SIGNAL_FOR_HELP" in upper:
        return "SIGNAL FOR HELP"
    if "POSSIBLE_HELP_SIGNAL" in upper:
        return "HELP SIGNAL"
    if "POSSIBLE_FALL" in upper:
        return "FALL/COLLAPSE"
    if "INCAPACITATION" in upper:
        return "INCAPACITATION"
    if "WAVING" in upper:
        return "WAVING"
    if "HAND_RAISED" in upper:
        return "HAND RAISED"
    if "CLOSED_FIST" in upper:
        return "FIST"
    if "OPEN_PALM" in upper:
        return "OPEN PALM"
    return event_name


def draw_tracking_boxes(
    frame: np.ndarray,
    people: Sequence[dict],
    skip_header_pids: Optional[Set[str]] = None,
) -> np.ndarray:
    output = frame.copy()
    skip_header_pids = skip_header_pids or set()

    for person in people:
        bbox = person.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        pid = person.get("id", "?")
        posture = str(person.get("posture", "ANALYSING"))
        events = list(person.get("events", []))
        face_status = str(person.get("face_status", "no_face"))

        is_alert = any(
            k in " ".join(events).upper()
            for k in ("HELP_SIGNAL", "SIGNAL_FOR_HELP", "FALL", "INCAPACITATION")
        ) or face_status == "unknown"
        color = (60, 60, 255) if is_alert else ((72, 235, 130) if face_status == "known" else (255, 200, 60))
        draw_corner_box(output, (x1, y1, x2, y2), color, thickness=2)

        if str(pid) not in skip_header_pids:
            identity = person.get("identity", "")
            role = person.get("role", "")
            if identity and identity not in ("NO_FACE", "NO_CREW_ENROLLED"):
                tag = f"P{pid} | {role.upper()}: {identity}"
            else:
                tag = f"P{pid} | {posture}"
            draw_label_pill(output, tag, x1, max(20, y1 - 8), text_color=color)

        # Stack hand gesture & alert tags cleanly inside bottom-left of box
        y_cursor = min(output.shape[0] - 8, y2 - 8)
        short_events = []
        for ev in events:
            short = format_event_short(ev)
            if short not in short_events:
                short_events.append(short)
        for ev_tag in short_events[:3]:
            ev_color = (80, 90, 255) if any(k in ev_tag for k in ("HELP", "FALL", "INCAP")) else (40, 220, 255)
            draw_label_pill(output, ev_tag, x1 + 4, y_cursor, text_color=ev_color, font_scale=0.40)
            y_cursor -= 18

    return output


def draw_face_with_person_overlay(
    frame: np.ndarray,
    face_result,
    people: Sequence[dict],
) -> np.ndarray:
    if frame is None or face_result is None or not face_result.matches:
        return frame
    person_by_id = {str(p.get("id")): p for p in people}
    vis = frame

    for m in face_result.matches:
        if m.status == "no_face":
            continue
        x1, y1, x2, y2 = m.bbox
        if x2 <= x1 or y2 <= y1:
            continue

        if m.status == "known":
            color = (72, 235, 130)
            label = f"{m.role.upper()}: {m.identity} ({m.similarity:.2f})"
        elif m.status == "unknown":
            color = (60, 60, 255)
            label = f"UNVERIFIED ({m.confidence:.2f})"
        elif m.status == "unconfigured":
            color = (180, 200, 220)
            label = "FACE (NO CREW ENROLLED)"
        else:
            color = (40, 220, 255)
            label = "VERIFYING..."

        p = person_by_id.get(str(m.person_id))
        if p is not None:
            posture = p.get("posture", "")
            label = f"{label} | P{m.person_id}" + (f" | {posture}" if posture else "")

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        draw_label_pill(vis, label, x1, max(20, y1 - 8), text_color=color, font_scale=0.43)
    return vis


def draw_hud_strip(
    frame: np.ndarray,
    camera_status_text: str,
    camera_severity: str,
    fusion_level: str,
    people_count: int,
    ai_status: str = "",
) -> np.ndarray:
    h, w = frame.shape[:2]
    # Semi-transparent top telemetry bar
    bar_h = 30
    overlay = frame[0:bar_h, 0:w].copy()
    overlay[:] = (10, 14, 22)
    cv2.addWeighted(overlay, 0.72, frame[0:bar_h, 0:w], 0.28, 0.0, frame[0:bar_h, 0:w])

    cam_col = SEVERITY_COLORS.get(camera_severity, (220, 230, 240))
    fus_col = LEVEL_COLORS.get(fusion_level, (220, 230, 240))

    cv2.putText(frame, "AEROGUARD AI", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"CAM: {camera_status_text[:24]}", (142, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, cam_col, 1, cv2.LINE_AA)
    if "LOADING" in ai_status:
        right_txt = ai_status[:24]
        right_col = (40, 220, 255)
    else:
        right_txt = f"OCC:{people_count}  RISK:{fusion_level}"
        right_col = fus_col
    (tw, _), _ = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(frame, right_txt, (max(360, w - tw - 12), 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, right_col, 1, cv2.LINE_AA)
    return frame


def make_status_jpeg(
    title: str,
    subtitle: str = "",
    color: Tuple[int, int, int] = (140, 180, 220),
    width: int = 640,
    height: int = 480,
) -> bytes:
    img = np.full((height, width, 3), (14, 18, 28), dtype=np.uint8)
    # Subtle grid lines for cockpit radar look
    for gx in range(0, width, 40):
        cv2.line(img, (gx, 0), (gx, height), (24, 32, 46), 1)
    for gy in range(0, height, 40):
        cv2.line(img, (0, gy), (width, gy), (24, 32, 46), 1)
    cv2.rectangle(img, (16, 16), (width - 16, height - 16), (40, 60, 88), 1)

    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    cv2.putText(
        img, title, (max(20, (width - tw) // 2), height // 2 - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA,
    )
    if subtitle:
        (sw, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
        cv2.putText(
            img, subtitle, (max(20, (width - sw) // 2), height // 2 + 26),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 198, 220), 1, cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""

