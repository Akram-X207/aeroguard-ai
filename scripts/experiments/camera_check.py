"""Run this first if the camera does not show:  python camera_check.py
Tells you which camera index / backend works on this laptop."""
import cv2, time

backends = [("DSHOW", getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)),
            ("MSMF", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)),
            ("ANY", cv2.CAP_ANY)]
found = False
for index in range(4):
    for name, backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ok = False
        for _ in range(20):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                break
            time.sleep(0.05)
        if ok:
            print(f"WORKS  index={index} backend={name} size={frame.shape[1]}x{frame.shape[0]} "
                  f"brightness={frame.mean():.0f}")
            found = True
        else:
            print(f"opens but gives NO frames: index={index} backend={name}")
        cap.release()
if not found:
    print("No working camera. Close Zoom/Teams/Camera app, and check Windows Settings > "
          "Privacy & security > Camera > allow desktop apps.")
