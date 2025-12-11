# src/runtime/infer_classifier.py
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.utils.paths import cfg_get, path_from_cfg
from src.utils.io import read_image, read_json
from src.pipelines.classifier_train import build_backbone, attach_head

# Cache so we only build/load once
_classifier_cache: Optional[Tuple[keras.Model, List[str]]] = None

def preprocess_for_classifier(rgb_image: np.ndarray, img_size: int) -> np.ndarray:
    """
    Resize an RGB image to (img_size, img_size) and add batch dimension.

    IMPORTANT:
    - We DO NOT divide by 255 here, because the model's Lambda layer
      (imagenet_norm) already does (im / 255.0 - mean) / std.
    - So we just resize + cast to float32 + add batch dim.
    """
    # rgb_image: H x W x 3, uint8
    img = tf.image.resize(rgb_image, (img_size, img_size))  # (H', W', 3)
    img = tf.cast(img, tf.float32)                          # still 0–255 range
    img = tf.expand_dims(img, axis=0)                       # (1, H', W', 3)
    return img.numpy()


def _build_classifier_for_inference(num_classes: int) -> keras.Model:
    """
    Rebuild the classifier architecture exactly as in training.
    """
    img_size = int(cfg_get("runtime.img_size_classifier", 224))
    backbone = build_backbone("efficientnet_b0", img_size)
    model = attach_head(backbone, n_classes=num_classes, dropout=0.2)
    return model


def _get_model_and_labels(bundle_dir: str | Path | None = None) -> Tuple[keras.Model, List[str]]:
    """
    Main loader: rebuilds model + loads weights + caches result.

    - If bundle_dir is None: use paths from configs/serve.yaml
    - Else: expects bundle_dir / "model.weights.h5" and bundle_dir / "labels.json"
    """
    global _classifier_cache
    if _classifier_cache is not None:
        return _classifier_cache

    if bundle_dir is None:
        model_path = path_from_cfg("paths.classifier_model")  # e.g. models/classifier/model.weights.h5
        labels_path = path_from_cfg("paths.labels_path")
    else:
        bundle_dir = Path(bundle_dir)
        model_path = bundle_dir / "model.weights.h5"
        labels_path = bundle_dir / "labels.json"

    labels = read_json(labels_path)
    if not isinstance(labels, list):
        raise ValueError("labels.json must be a list of class names.")

    num_classes = len(labels)

    model = _build_classifier_for_inference(num_classes)
    model.load_weights(str(model_path))

    _classifier_cache = (model, [str(x) for x in labels])
    return _classifier_cache


# ---------- Core classification helpers ----------

def classify_rgb(
    rgb_image: np.ndarray,
    threshold: float | None = None,
    bundle_dir: str | Path | None = None,
) -> dict:
    """
    Classify a single RGB image.

    Returns:
      {
        "label": str,
        "prob": float,
        "probs": List[float],
        "above_threshold": bool
      }
    """
    model, labels = _get_model_and_labels(bundle_dir=bundle_dir)

    img_size = int(cfg_get("runtime.img_size_classifier", 224))
    x = preprocess_for_classifier(rgb_image, img_size)  # (1, H, W, 3)

    preds = model.predict(x, verbose=0)[0]  # (num_classes,)
    idx = int(np.argmax(preds))
    prob = float(preds[idx])
    label = labels[idx]

    if threshold is None:
        above = True
    else:
        above = prob >= float(threshold)

    return {
        "label": label,
        "prob": prob,
        "probs": preds.tolist(),
        "above_threshold": above,
    }


def classify_path(
    image_path: str | Path,
    threshold: float | None = None,
    bundle_dir: str | Path | None = None,
) -> dict:
    """
    Classify an image from disk path.

    Uses read_image() -> RGB ndarray -> classify_rgb().
    """
    image_path = Path(image_path)
    rgb = read_image(image_path)  # RGB uint8 array
    return classify_rgb(rgb, threshold=threshold, bundle_dir=bundle_dir)
