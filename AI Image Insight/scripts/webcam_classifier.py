# scripts/webcam_classifier.py
from pathlib import Path
import time

import cv2
import numpy as np

from src.runtime.infer_classifier import classify_rgb
from src.utils.paths import cfg_get


def draw_label_box(bgr_frame, text: str, fps: float | None = None):
    """
    Draw a rounded square label at the top-left of the frame.
    """
    h, w = bgr_frame.shape[:2]

    # Font settings
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2

    # Get text size
    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

    # Box padding
    pad_x = 20
    pad_y = 15

    # Box size
    box_w = text_w + pad_x * 2
    box_h = text_h + pad_y * 2

    # Box position
    x1, y1 = 20, 20
    x2, y2 = x1 + box_w, y1 + box_h

    # Rounded rectangle background (semi-transparent)
    overlay = bgr_frame.copy()
    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        (0, 0, 0),   # black
        thickness=-1,
    )
    cv2.addWeighted(overlay, 0.4, bgr_frame, 0.6, 0, bgr_frame)

    # Text position (centered inside box)
    text_x = x1 + pad_x
    text_y = y1 + pad_y + text_h

    cv2.putText(
        bgr_frame,
        text,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),  # white text
        thickness,
        cv2.LINE_AA,
    )

    # OPTIONAL: FPS box on top-right
    if fps is not None:
        fps_text = f"{fps:.1f} FPS"
        (fw, fh), _ = cv2.getTextSize(fps_text, font, font_scale, thickness)

        fx1 = w - fw - pad_x * 2 - 20
        fy1 = 20
        fx2 = fx1 + fw + pad_x * 2
        fy2 = fy1 + fh + pad_y * 2

        overlay = bgr_frame.copy()
        cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, bgr_frame, 0.6, 0, bgr_frame)

        cv2.putText(
            bgr_frame,
            fps_text,
            (fx1 + pad_x, fy1 + pad_y + fh),
            font,
            font_scale,
            (255, 255, 0),
            thickness,
            cv2.LINE_AA,
        )

    return bgr_frame

def main():
    # Open default webcam (0). Change to 1/2 if you have multiple cameras.
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    img_size = int(cfg_get("runtime.img_size_classifier", 224))

    print("[INFO] Webcam opened. Press 'q' to quit.")

    prev_time = time.time()
    fps = None

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                print("[WARN] Failed to read frame from webcam.")
                break

            # Convert BGR -> RGB for classifier
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Optionally resize frame for speed (classifier will resize internally,
            # but we can downscale here too if webcam is large)
            # frame_rgb_small = cv2.resize(frame_rgb, (img_size, img_size))
            frame_rgb_small = frame_rgb  # keep as is; our preprocess will handle size

            # Run classification
            result = classify_rgb(frame_rgb_small)
            label = result["label"]
            prob = result["prob"]

            text = f"{label} ({prob:.3f})"

            # FPS calculation
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 1.0 / dt

            annotated = draw_label_box(frame_bgr.copy(), text, fps=fps)

            cv2.imshow("Webcam classifier - Press 'q' to quit", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam closed.")


if __name__ == "__main__":
    main()
