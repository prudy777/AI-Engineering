# src/runtime/detector.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any

import cv2
import numpy as np
from ultralytics import YOLO

from src.utils.paths import path_from_cfg


@dataclass
class Detection:
    box: List[float]   # [x1, y1, x2, y2]
    cls: int
    score: float


def load_yolo(model_path: str | None = None) -> YOLO:
    """
    Load a YOLOv8 model for inference.

    If model_path is None, uses paths.detector_model from config.
    """
    if model_path is None:
        model_path = str(path_from_cfg("paths.detector_model"))
    model = YOLO(model_path)
    model.fuse()  # small speed-up
    return model


def predict(
    model: YOLO,
    rgb_image: np.ndarray,
    img_size: int = 640,
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
) -> List[Detection]:
    """
    Run YOLO prediction on an RGB image and return a list of Detection objects.

    YOLO expects BGR internally, so we convert.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H,W,3), got {rgb_image.shape}")

    # Convert to BGR for OpenCV/YOLO
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    results = model.predict(
        source=bgr,
        imgsz=img_size,
        conf=conf_thr,
        iou=iou_thr,
        verbose=False,
    )

    detections: List[Detection] = []

    if not results:
        return detections

    r = results[0]
    if r.boxes is None:
        return detections

    boxes_xyxy = r.boxes.xyxy.cpu().numpy()   # (N,4)
    scores = r.boxes.conf.cpu().numpy()       # (N,)
    classes = r.boxes.cls.cpu().numpy().astype(int)  # (N,)

    for box, score, cls_idx in zip(boxes_xyxy, scores, classes):
        detections.append(
            Detection(
                box=box.tolist(),
                cls=int(cls_idx),
                score=float(score),
            )
        )

    return detections


def draw_detections(
    rgb_image: np.ndarray,
    detections: List[Detection],
    class_names: List[str] | None = None,
) -> np.ndarray:
    """
    Draw bounding boxes + labels on an RGB image.

    Returns a new RGB uint8 image with overlays.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H,W,3), got {rgb_image.shape}")

    img = rgb_image.copy()
    h, w, _ = img.shape

    for det in detections:
        x1, y1, x2, y2 = det.box
        # Clamp to image bounds
        x1 = max(0, min(w - 1, int(round(x1))))
        y1 = max(0, min(h - 1, int(round(y1))))
        x2 = max(0, min(w - 1, int(round(x2))))
        y2 = max(0, min(h - 1, int(round(y2))))

        label = str(det.cls)
        if class_names is not None and 0 <= det.cls < len(class_names):
            label = class_names[det.cls]

        # Draw rectangle (BGR in OpenCV)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), thickness=2)

        text = f"{label} {det.score:.2f}"
        ((tw, th), _) = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            bgr,
            (x1, y1 - th - 4),
            (x1 + tw + 2, y1),
            (0, 255, 0),
            thickness=-1,
        )
        cv2.putText(
            bgr,
            text,
            (x1 + 1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            thickness=1,
            lineType=cv2.LINE_AA,
        )
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    return img
