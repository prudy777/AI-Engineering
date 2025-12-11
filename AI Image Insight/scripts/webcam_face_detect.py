# scripts/webcam_face_detect.py
import cv2
from pathlib import Path
import time

def main():
    # Find OpenCV's built-in haarcascade path
    haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not haar_path.exists():
        print(f"[ERROR] Haarcascade not found at {haar_path}")
        return

    face_cascade = cv2.CascadeClassifier(str(haar_path))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    print("[INFO] Webcam opened. Press 'q' to quit.")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # detectMultiScale: simple face detector
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        # Draw boxes
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.rectangle(frame, (x, y - 25), (x + 120, y), (0, 255, 0), -1)
            cv2.putText(
                frame,
                "face",
                (x + 5, y - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        # FPS
        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = 1.0 / dt
            cv2.putText(
                frame,
                f"{fps:.1f} FPS",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("OpenCV Face Detection - Press 'q' to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()
