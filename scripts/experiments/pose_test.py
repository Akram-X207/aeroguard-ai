
import cv2
import time
from ultralytics import YOLO


# Load pretrained YOLO pose model
print("Loading YOLO11 Pose model...")

model = YOLO("yolo11n-pose.pt")

print("Model loaded successfully!")


# Open laptop webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Could not open webcam.")
    exit()


camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

previous_time = time.time()

print("\nAeroGuard AI - Pose Detection Started")
print("Press Q to quit.")


try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        # Run human pose estimation
        results = model.predict(
            frame,
            conf=0.35,
            verbose=False
        )

        result = results[0]

        # Draw detected body keypoints and skeleton
        output_frame = result.plot()

        # Count detected people
        person_count = 0

        if result.keypoints is not None:
            person_count = len(result.keypoints)

        # Calculate FPS
        current_time = time.time()
        fps = 1 / max(current_time - previous_time, 0.001)
        previous_time = current_time

        # Display information
        cv2.putText(
            output_frame,
            f"People Detected: {person_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            output_frame,
            f"FPS: {fps:.1f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            output_frame,
            "AEROGUARD AI - POSE MONITORING",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow("AeroGuard AI - Human Pose Detection", output_frame)

        # Quit when Q is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

    print("Pose detection stopped.")
