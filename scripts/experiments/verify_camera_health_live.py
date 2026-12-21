"""
Live webcam verification for CameraHealthMonitor (uses exact main.py 0.5 s cadence).
Run: python verify_camera_health_live.py
"""
import time
import cv2
import config
from modules.camera_health import CameraHealthMonitor, HealthConfig, NORMAL

CHECK_INTERVAL = 0.5


def read_fresh(cap):
    ok, frame = cap.read()
    return frame if ok and frame is not None else None


def main():
    cfg = HealthConfig.from_config()
    mon = CameraHealthMonitor(cfg)

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    # Warm up auto-exposure
    for _ in range(15):
        cap.read()

    results = []
    try:
        # 1) Normal baseline (5 s)
        print("\n[1/3] NORMAL BASELINE (5s) - Sit normally in front of the webcam...")
        t0 = time.monotonic()
        false_warns = 0
        while time.monotonic() - t0 < 5.0:
            frame = read_fresh(cap)
            if frame is not None:
                h = mon.update(frame, time.monotonic())
                if h.condition != NORMAL or h.alert_active:
                    false_warns += 1
            time.sleep(CHECK_INTERVAL)
        status = "PASS" if false_warns == 0 else f"FAIL ({false_warns} bad checks)"
        results.append(("Normal (5s)", status, "0.0s", "-"))
        print(f"      -> {status}")

        # 2) Hand-cover -> CRITICAL alert -> Recovery
        input("\n[2/3] Press Enter, then IMMEDIATELY cover the webcam lens fully with your hand...")
        t_start = time.monotonic()
        t_confirm = None
        t_alert = None
        alert_cond = None
        while time.monotonic() - t_start < 25.0:
            frame = read_fresh(cap)
            if frame is None:
                continue
            now = time.monotonic()
            h = mon.update(frame, now)
            m = h.metrics
            elapsed = now - t_start
            print(
                f"  t={elapsed:4.1f}s | raw={h.raw:<10} | cond={h.condition:<10} "
                f"| std={m.get('std',0):4.1f} edge={m.get('edge',0):.4f} "
                f"d_sharp={m.get('d_sharp',0):4.1f} | alert={h.alert_active}"
            )
            if h.condition in ("OBSTRUCTED", "BLACK") and t_confirm is None:
                t_confirm = elapsed
            if h.alert_active and t_alert is None:
                t_alert = elapsed
                alert_cond = h.alert_state
                print(f"\n>>> ALERT FIRED ({h.alert_level}: {alert_cond} -> {' + '.join(h.recipients)}) at {t_alert:.1f}s!")
                print(">>> NOW REMOVE YOUR HAND and wait ~16s for recovery to clear...\n")
                break
            time.sleep(CHECK_INTERVAL)

        if t_alert is None:
            results.append(("Hand Cover", "FAIL (no alert within 25s)", "-", "-"))
        else:
            t_rec_start = time.monotonic()
            t_recovered = None
            while time.monotonic() - t_rec_start < 28.0:
                frame = read_fresh(cap)
                if frame is None:
                    continue
                now = time.monotonic()
                h = mon.update(frame, now)
                rec_elapsed = now - t_rec_start
                print(
                    f"  rec={rec_elapsed:4.1f}s | raw={h.raw:<10} | cond={h.condition:<10} "
                    f"| recovering={h.recovering} rem={h.recovery_remaining}s | alert={h.alert_active}"
                )
                if not h.alert_active and h.condition == NORMAL:
                    t_recovered = rec_elapsed
                    break
                time.sleep(CHECK_INTERVAL)

            rec_str = f"{t_recovered:.1f}s" if t_recovered is not None else "FAIL (>28s)"
            ok_str = "PASS" if t_recovered is not None else "FAIL"
            results.append((
                f"Hand Cover ({alert_cond})",
                ok_str,
                f"confirm={t_confirm:.1f}s, alert={t_alert:.1f}s",
                rec_str,
            ))

        # 3) Live Frozen-Frame test (freezes a real captured frame)
        print("\n[3/3] FROZEN FRAME TEST (automated using your live webcam frame)...")
        mon.reset()
        frozen_frame = read_fresh(cap)
        t_f0 = time.monotonic()
        # Prime 2 normal frames first
        for _ in range(2):
            f = read_fresh(cap)
            if f is not None:
                mon.update(f, time.monotonic())
            time.sleep(CHECK_INTERVAL)

        t_freeze = time.monotonic()
        t_f_alert = None
        while time.monotonic() - t_freeze < 16.0:
            now = time.monotonic()
            h = mon.update(frozen_frame, now)
            if h.alert_active and h.alert_state == "FROZEN":
                t_f_alert = now - t_freeze
                break
            time.sleep(CHECK_INTERVAL)
        f_status = "PASS" if t_f_alert is not None else "FAIL"
        results.append((
            "Frozen Frame (live)",
            f_status,
            f"alert={t_f_alert:.1f}s" if t_f_alert else "FAIL",
            "verified in unit tests",
        ))
        print(f"      -> {f_status} (alert at {t_f_alert:.1f}s)" if t_f_alert else "      -> FAIL")

    finally:
        cap.release()

    print("\n=== Camera Health Live Verification Summary ===")
    print(f"{'Test Case':<25} | {'Result':<10} | {'Detection / Alert Delay':<28} | {'Recovery'}")
    print("-" * 82)
    for case, res, det, rec in results:
        print(f"{case:<25} | {res:<10} | {det:<28} | {rec}")


if __name__ == "__main__":
    main()
