import time
import cv2
import numpy as np
import config
from modules.camera_health import frame_metrics

cap = cv2.VideoCapture(config.CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Could not open camera")

for _ in range(15):
    cap.read()

cases = [
    ("NORMAL", "Sit normally in front of the camera"),
    ("HAND_COVER", "Press your hand fully over the webcam lens"),
    ("OPAQUE_COVER", "Cover lens completely with a thick book/card/cloth"),
    ("DIM_ROOM", "Remove cover; dim lights or face a darker area (unobstructed)"),
]

print(f"\n{'CASE':<13} {'mean':>7} {'p50':>7} {'p99':>7} {'std':>7} {'edge':>7} {'sharp':>8} {'d_sharp':>8} {'red_r':>6}")
print("-" * 82)

for name, prompt in cases:
    input(f"\n[{name}] {prompt} -> press Enter when ready...")
    t_end = time.time() + 1.5
    while time.time() < t_end:
        cap.read()  # let webcam auto-exposure settle

    rows = []
    for _ in range(15):
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        m = frame_metrics(frame)
        small = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        den = cv2.GaussianBlur(gray, (5, 5), 0)
        m["p50"] = float(np.median(gray))
        m["d_sharp"] = float(cv2.Laplacian(den, cv2.CV_64F).var())
        bgr_means = small.mean(axis=(0, 1))
        m["red_r"] = float(bgr_means[2] / (bgr_means.sum() + 1e-6))
        rows.append(m)
        time.sleep(0.08)

    med = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    print(
        f"{name:<13} {med['mean']:7.1f} {med['p50']:7.1f} {med['p99']:7.1f} "
        f"{med['std']:7.1f} {med['edge']:7.4f} {med['sharpness']:8.1f} "
        f"{med['d_sharp']:8.1f} {med['red_r']:6.3f}"
    )

cap.release()
