
import cv2
from modules.person_tracking import PersonTracker

tracker = PersonTracker()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not available.")
    exit()

print("Person tracking started. Press Q to exit.")

while True:

    success, frame = cap.read()

    if not success:
        break

    output, people = tracker.track(frame)

    print("Tracked people:", people)

    cv2.imshow("AeroGuard AI - Person Tracking", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
