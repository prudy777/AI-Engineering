# scripts/webcam_detect_tf.py
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

# TF Hub SSD model (hosted by Google, not GitHub)
MODEL_URL = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/fpnlite_320x320/1"

# Minimal COCO label map for common classes we care about
COCO_LABELS = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    5: "airplane",
    6: "bus",
    7: "train",
    8: "truck",
    9: "boat",
    16: "bird",
    17: "cat",
    18: "dog",
    19: "horse",
    20: "sheep",
    21: "cow",
    44: "bottle",
    47: "cup",
    48: "fork",
    49: "knife",
    50: "spoon",
    51: "bowl",
    52: "banana",
    53: "apple",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    61: "dining table",
    62: "toilet",
    63: "tv",
    64: "laptop",
    65: "mouse",
    66: "remote",
    67: "keyboard",
    73: "book",
    74: "clock",
    75: "vase",
    77: "cell phone",
}


def draw_box(frame, box, label_text, color=(0, 255, 0)):
    """
    Draw a box + label on the frame.
    box: (x1, y1, x2, y2) in pixel coordinates.
    """
    x1, y1, x2, y2 = box

    # Rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label background
    label_bg_top = max(0, y1 - 25)
    cv2.rectangle(frame, (x1, label_bg_top), (x1 + 220, y1), color, -1)

    # Text
    cv2.putText(
        frame,
        label_text,
        (x1 + 5, y1 - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def main():
    print("[INFO] Loading TF Hub detector (this may take a few seconds)...")
    detector = hub.load(MODEL_URL)
    detector_fn = detector.signatures["serving_default"]
    print("[INFO] Model loaded.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    print("[INFO] Webcam opened. Press 'q' to quit.")
    prev_time = time.time()

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                print("[WARN] Failed to read frame.")
                break

            h, w = frame_bgr.shape[:2]

            # BGR -> RGB for TF model
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # TF Hub SSD expects uint8 [0, 255] and a keyword arg named input_tensor
            input_tensor = tf.convert_to_tensor(frame_rgb, dtype=tf.uint8)
            input_tensor = tf.expand_dims(input_tensor, 0)  # (1, H, W, 3)

            # Run detector (note the keyword!)
            outputs = detector_fn(input_tensor=input_tensor)

            boxes = outputs["detection_boxes"][0].numpy()  # [N, 4] ymin,xmin,ymax,xmax (0–1)
            classes = outputs["detection_classes"][0].numpy().astype(np.int32)
            scores = outputs["detection_scores"][0].numpy()

            score_thresh = 0.4
            max_detections = 20

            for i in range(min(len(scores), max_detections)):
                score = scores[i]
                if score < score_thresh:
                    continue

                cls_id = classes[i]
                label = COCO_LABELS.get(cls_id, f"class_{cls_id}")
                label_text = f"{label} {score:.2f}"

                ymin, xmin, ymax, xmax = boxes[i]
                x1 = int(xmin * w)
                y1 = int(ymin * h)
                x2 = int(xmax * w)
                y2 = int(ymax * h)

                draw_box(frame_bgr, (x1, y1, x2, y2), label_text)

            # FPS
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 1.0 / dt
                cv2.putText(
                    frame_bgr,
                    f"{fps:.1f} FPS",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("TF Hub SSD Object Detection - Press 'q' to quit", frame_bgr)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
