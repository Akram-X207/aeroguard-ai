"""
AeroGuard AI - Interactive Crew Face Enrollment Utility.

Restores the missing `face_enrollment/enroll.py` workflow referenced in README.
Captures high-quality webcam face samples for authorized crew members, saves
them under `dataset/<role>/<name>/`, updates `dataset/enrolment_roster.json`,
and rebuilds `models/face_gallery_cache.npz` for fast offline startup.

Usage:
    python face_enrollment/enroll.py
    python face_enrollment/enroll.py --name "Alex Rivera" --role pilot --samples 8
    python face_enrollment/enroll.py --rebuild-cache
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from modules.face_recognition import FaceRecognitionConfig, FaceRecognizer  # noqa: E402

VALID_ROLES = ("pilot", "copilot", "cabin_crew", "authorized_staff")


def slugify(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return cleaned or "crew_member"


def update_roster(dataset_dir: Path, name: str, role: str, sample_count: int) -> None:
    roster_path = dataset_dir / "enrolment_roster.json"
    roster = []
    if roster_path.exists():
        try:
            roster = json.loads(roster_path.read_text(encoding="utf-8"))
        except Exception:
            roster = []
    slug = slugify(name)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    roster = [
        item for item in roster
        if not (str(item.get("role", "")).lower() == role and slugify(str(item.get("name", ""))) == slug)
    ]
    roster.append({
        "name": name.strip(),
        "slug": slug,
        "role": role,
        "samples": int(sample_count),
        "updated_utc": now_iso,
    })
    dataset_dir.mkdir(parents=True, exist_ok=True)
    roster_path.write_text(json.dumps(roster, indent=2), encoding="utf-8")


def save_enrolled_image(
    img_bgr: np.ndarray,
    name: str,
    role: str,
    dataset_dir: Path,
    tag: str = "sample",
) -> Path:
    role_norm = role.strip().lower()
    if role_norm not in VALID_ROLES:
        raise ValueError(f"Role must be one of {VALID_ROLES}")
    person_dir = dataset_dir / role_norm / slugify(name)
    person_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out_path = person_dir / f"{tag}_{ts}.jpg"
    cv2.imwrite(str(out_path), img_bgr)
    return out_path


def rebuild_gallery_cache(dataset_dir: Path) -> int:
    cfg = FaceRecognitionConfig.from_config()
    cfg.dataset_dir = str(dataset_dir)
    cache_path = Path(cfg.cache_path)
    if cache_path.exists():
        cache_path.unlink(missing_ok=True)
    recognizer = FaceRecognizer(cfg=cfg, auto_load_gallery=False)
    count = recognizer.load_or_build_gallery(dataset_dir)
    print(f"Gallery cache rebuilt: {count} crew profile(s) -> {cache_path}")
    return count


def run_webcam_enrollment(name: str, role: str, target_samples: int, camera_index: int) -> None:
    dataset_dir = Path(config.FACE_DATASET_DIR)
    cfg = FaceRecognitionConfig.from_config()
    cfg.dataset_dir = str(dataset_dir)
    recognizer = FaceRecognizer(cfg=cfg, auto_load_gallery=False)

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")

    prompts = [
        ("center", "Look straight at the camera"),
        ("left", "Turn head slightly LEFT"),
        ("right", "Turn head slightly RIGHT"),
        ("up", "Tilt head slightly UP"),
        ("down", "Tilt head slightly DOWN"),
    ]

    captured = 0
    print("\nControls: [SPACE] capture sample | [Q] finish & rebuild cache")
    try:
        while captured < target_samples:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            faces = recognizer.extract_faces_and_features(frame)
            display = frame.copy()
            tag, prompt = prompts[captured % len(prompts)]

            face_ok = len(faces) == 1
            for (x1, y1, x2, y2), score, _ in faces:
                color = (40, 220, 80) if face_ok else (0, 140, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    display, f"det={score:.2f}", (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
                )

            status = (
                f"[{captured}/{target_samples}] {prompt}"
                if face_ok
                else f"[{captured}/{target_samples}] Ensure EXACTLY ONE clear face is visible"
            )
            cv2.rectangle(display, (0, 0), (display.shape[1], 42), (18, 22, 30), -1)
            cv2.putText(
                display, status, (12, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (120, 255, 160) if face_ok else (120, 200, 255), 2,
            )
            cv2.imshow("AeroGuard AI - Crew Enrollment", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" ") and face_ok:
                out = save_enrolled_image(frame, name, role, dataset_dir, tag=tag)
                captured += 1
                print(f"Saved sample {captured}/{target_samples}: {out}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if captured > 0:
        update_roster(dataset_dir, name, role, captured)
        rebuild_gallery_cache(dataset_dir)
    else:
        print("No samples captured.")


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroGuard AI crew face enrollment utility")
    parser.add_argument("--name", type=str, help="Crew member full name")
    parser.add_argument("--role", type=str, choices=VALID_ROLES, default="pilot")
    parser.add_argument("--samples", type=int, default=6, help="Number of samples to capture")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--rebuild-cache", action="store_true", help="Rebuild face gallery cache only")
    args = parser.parse_args()

    dataset_dir = Path(config.FACE_DATASET_DIR)
    if args.rebuild_cache:
        rebuild_gallery_cache(dataset_dir)
        return

    name = args.name or input("Enter crew member name: ").strip()
    if not name:
        print("Name cannot be empty.")
        sys.exit(1)
    run_webcam_enrollment(name, args.role, max(1, args.samples), args.camera)


if __name__ == "__main__":
    main()

