"""
Camera health tool - see the numbers and tune the thresholds for YOUR webcam.

  python camera_health_tool.py               live view: numbers + NORMAL/BLURRED/BLACK
  python camera_health_tool.py --calibrate   guided test, prints values to paste in config.py
  python camera_health_tool.py --selftest    checks the maths with synthetic data (no camera)

Press  q  in the video window to quit.
"""
import argparse
import sys
import time

import cv2

import config
from modules.camera_health import (
    BLACK, BLURRED, NORMAL, HealthConfig, classify_metrics, frame_metrics)

COLORS = {NORMAL: (0, 255, 0), BLURRED: (0, 165, 255), BLACK: (0, 0, 255)}


def open_camera():
    index = getattr(config, "CAMERA_INDEX", 0)
    for backend in (getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY), cv2.CAP_ANY):
        cam = cv2.VideoCapture(index, backend)
        if cam.isOpened():
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, getattr(config, "CAMERA_WIDTH", 640))
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, getattr(config, "CAMERA_HEIGHT", 480))
            for _ in range(15):                       # warm-up
                cam.read()
            return cam
        cam.release()
    sys.exit("Could not open the camera. Close other apps that use it and try again.")


def draw(frame, lines, color):
    out = frame.copy()
    for i, text in enumerate(lines):
        cv2.putText(out, text, (15, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2)
    return out


def live():
    cfg, cam = HealthConfig.from_config(), open_camera()
    print("Live view. Try: cover the lens (BLACK), hold a tissue over it (BLURRED). q = quit")
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        m = frame_metrics(frame)
        state = classify_metrics(m, cfg)
        lines = [f"{state}",
                 f"brightness {m['mean']:.1f}   p99 {m['p99']:.1f}",
                 f"sharpness {m['sharpness']:.1f}   contrast {m['std']:.1f}   edges {m['edge']:.3f}",
                 f"limits: black p99<{cfg.black_p99:g}  blur sharp<{cfg.blur_sharpness:g}"]
        cv2.imshow("camera health", draw(frame, lines, COLORS[state]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------- calibration
def percentile(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, max(0, int(round(p / 100 * (len(v) - 1)))))]


def suggest(normal, blurred, black):
    """Each argument: list of metric dicts recorded in that situation.
    Returns (config_values, warnings)."""
    warnings, out = [], {}

    # BLACK: p99 of black frames must sit clearly below every other frame
    black_hi = percentile([m["p99"] for m in black], 98)
    other_lo = min(percentile([m["p99"] for m in normal], 2),
                   percentile([m["p99"] for m in blurred], 2))
    if black_hi < other_lo:
        out["BLACK_P99"] = round((black_hi + other_lo) / 2, 1)
    else:
        out["BLACK_P99"] = round(max(10.0, other_lo * 0.5), 1)
        warnings.append("BLACK frames were not much darker than the others. Was the "
                        "lens fully covered? Is the room very dark?")

    # BLURRED: sharpness of blurred frames must sit below normal frames (log scale)
    blur_hi = percentile([m["sharpness"] for m in blurred], 98)
    norm_lo = percentile([m["sharpness"] for m in normal], 2)
    if blur_hi < norm_lo:
        out["BLUR_SHARPNESS"] = round((blur_hi * norm_lo) ** 0.5, 1)
    else:
        out["BLUR_SHARPNESS"] = round(max(5.0, norm_lo * 0.6), 1)
        warnings.append("Blurred frames were as sharp as normal ones. Cover the lens "
                        "with a tissue or hold your hand ~2 cm in front of it, and "
                        "sit in front of something with detail (not a blank wall).")
    if norm_lo < 60:
        warnings.append(f"Your normal scene is not very sharp (low end {norm_lo:.0f}); "
                        "blur detection will be less reliable. Add light or point the "
                        "camera at a scene with more detail.")
    return out, warnings


def record(cam, seconds, title, instruction):
    for left in range(4, 0, -1):                      # get ready
        end = time.time() + 1
        while time.time() < end:
            ok, frame = cam.read()
            if ok:
                cv2.imshow("calibration", draw(
                    frame, [title, instruction, f"starting in {left}..."], (0, 255, 255)))
            cv2.waitKey(1)
    samples, end = [], time.time() + seconds
    while time.time() < end:
        ok, frame = cam.read()
        if not ok:
            continue
        samples.append(frame_metrics(frame))
        cv2.imshow("calibration", draw(
            frame, [title, "recording...", f"{end - time.time():.0f}s left"], (0, 255, 0)))
        cv2.waitKey(1)
    return samples


def calibrate():
    cam = open_camera()
    print("Guided calibration: 3 steps, about 30 seconds.")
    normal = record(cam, 6, "1/3 NORMAL", "Sit normally, like during monitoring")
    blurred = record(cam, 6, "2/3 BLURRED", "Hold tissue/hand ~2cm from lens (light still passes)")
    black = record(cam, 6, "3/3 BLACK", "Cover the lens completely with your finger")
    cam.release()
    cv2.destroyAllWindows()

    values, warnings = suggest(normal, blurred, black)
    for name, samples in (("NORMAL", normal), ("BLURRED", blurred), ("BLACK", black)):
        print(f"{name:8s} sharpness {min(m['sharpness'] for m in samples):7.1f}"
              f" .. {max(m['sharpness'] for m in samples):7.1f}   "
              f"p99 {min(m['p99'] for m in samples):6.1f} .. {max(m['p99'] for m in samples):6.1f}")
    print("\nPaste these into config.py:\n")
    for k, v in values.items():
        print(f"{k} = {v}")
    for w in warnings:
        print("\nWARNING:", w)


# ---------------------------------------------------------------- self test
def selftest():
    def mk(sharp, p99):
        return {"sharpness": sharp, "p99": p99}
    import random
    r = random.Random(0)
    normal = [mk(r.uniform(150, 400), r.uniform(150, 230)) for _ in range(50)]
    blurred = [mk(r.uniform(2, 20), r.uniform(120, 220)) for _ in range(50)]
    black = [mk(r.uniform(0.5, 3), r.uniform(3, 15)) for _ in range(50)]
    vals, warns = suggest(normal, blurred, black)
    assert 20 < vals["BLUR_SHARPNESS"] < 150 and 15 < vals["BLACK_P99"] < 120, vals
    assert not [w for w in warns if "not much darker" in w or "as sharp" in w]
    # overlapping data must produce a warning, not silently bad numbers
    _, warns = suggest(normal, normal, black)
    assert any("as sharp" in w for w in warns)
    print("selftest OK:", vals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.calibrate:
        calibrate()
    else:
        live()
