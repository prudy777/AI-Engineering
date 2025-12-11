# src/runtime/infer_detector.py
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.utils.paths import cfg_get
from src.runtime.detector import load_yolo, Detection, draw_detections as _draw_boxes
from src.runtime.preprocess import resize_center_crop, to_batch

@lru_cache(maxsize=1)
def _load_yolo_and_names(model_path: str | None = None):
    """
    Internal cached loader for YOLO model + class names.
    """
    model = load_yolo(model_path)
    # ultralytics models expose class name mapping at model.model.names
    names_map = getattr(model.model, "names", {})
    # names_map is usually {0: "person", 1: "bicycle", ...}
    if isinstance(names_map, dict):
        class_names = [names_map[k] for k in sorted(names_map.keys())]
    else:
        class_names = []
    return model, class_names


def detect_rgb(
    rgb_image: np.ndarray,
    img_size: int | None = None,
    conf_thr: float | None = None,
    iou_thr: float | None = None,
    model_path: str | None = None,
) -> Dict[str, Any]:
    """
    Run YOLO detection on an RGB image and return JSON-friendly output.

    Returns:
      {
        "boxes": [
          {"box": [x1,y1,x2,y2], "label": str, "cls": int, "score": float},
          ...
        ]
      }
    """
    if img_size is None:
        img_size = int(cfg_get("runtime.img_size_detector", 640))
    if conf_thr is None:
        conf_thr = float(cfg_get("runtime.conf_threshold", 0.25))
    if iou_thr is None:
        iou_thr = float(cfg_get("runtime.iou_threshold", 0.45))

    model, class_names = _load_yolo_and_names(model_path)
    from src.runtime.detector import predict  # local import to avoid cycle

    detections: List[Detection] = predict(
        model=model,
        rgb_image=rgb_image,
        img_size=img_size,
        conf_thr=conf_thr,
        iou_thr=iou_thr,
    )

    boxes_out: List[Dict[str, Any]] = []
    for det in detections:
        label = str(det.cls)
        if 0 <= det.cls < len(class_names):
            label = str(class_names[det.cls])
        boxes_out.append(
            {
                "box": det.box,
                "label": label,
                "cls": det.cls,
                "score": det.score,
            }
        )

    return {"boxes": boxes_out}


def detect_path(
    image_path: str | Path,
    img_size: int | None = None,
    conf_thr: float | None = None,
    iou_thr: float | None = None,
    model_path: str | None = None,
) -> Dict[str, Any]:
    """
    Convenience helper: read an image from disk then run detection.
    """
    from src.utils.io import read_image

    rgb = read_image(image_path)
    return detect_rgb(
        rgb_image=rgb,
        img_size=img_size,
        conf_thr=conf_thr,
        iou_thr=iou_thr,
        model_path=model_path,
    )


def draw_detections_rgb(
    rgb_image: np.ndarray,
    detection_result: Dict[str, Any],
) -> np.ndarray:
    """
    Take an RGB image + output from detect_rgb() and draw boxes on it.

    Returns an RGB uint8 image.
    """
    boxes = detection_result.get("boxes", [])
    detections = [
        Detection(
            box=entry["box"],
            cls=int(entry["cls"]),
            score=float(entry["score"]),
        )
        for entry in boxes
    ]
    # We don't need class names here because labels are already rendered in `detection_result`
    # but draw_detections expects names for pretty labels. We'll just pass None so it uses cls index.
    return _draw_boxes(rgb_image, detections, class_names=None)


def _predict_with_model(
    model: keras.Model,
    labels: List[str],
    rgb_image: np.ndarray,
    image_size: int,
    conf_threshold: float | None = None,
) -> Dict[str, Any]:
    """
    Core prediction logic for a single RGB image.
    Returns:
      {
        "label": str,
        "prob": float,
        "probs": List[float],
        "above_threshold": bool
      }
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H,W,3), got {rgb_image.shape}")

    # Resize to square; model's own Lambda handles normalization
    img = resize_center_crop(rgb_image, image_size)
    batch = to_batch(img.astype("float32"))

    preds = model.predict(batch, verbose=0)[0]  # shape (C,)
    preds = preds.astype(float)
    top_idx = int(np.argmax(preds))
    prob = float(preds[top_idx])
    label = labels[top_idx] if 0 <= top_idx < len(labels) else str(top_idx)

    if conf_threshold is None:
        conf_threshold = float(cfg_get("runtime.conf_threshold", 0.0))

    above = prob >= conf_threshold

    return {
        "label": label,
        "prob": prob,
        "probs": preds.tolist(),
        "above_threshold": above,
    }