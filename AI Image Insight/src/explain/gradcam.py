# src/explain/gradcam.py
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras


def compute_gradcam_heatmap(
    model: keras.Model,
    preprocessed_image: np.ndarray,
    last_conv_layer_name: str,
    class_index: int | None = None,
) -> np.ndarray:
    """
    Compute Grad-CAM heatmap for a single preprocessed image.

    - preprocessed_image: either (H,W,3) or (1,H,W,3) float32 (already normalized).
    - last_conv_layer_name: name of the final conv layer (e.g., "top_conv").
    - class_index: optional index of target class; if None, uses predicted argmax.

    Returns:
      heatmap: float32 array of shape (Hc, Wc) in [0,1].
    """
    if preprocessed_image.ndim == 3:
        img_array = np.expand_dims(preprocessed_image, axis=0)
    elif preprocessed_image.ndim == 4:
        img_array = preprocessed_image
    else:
        raise ValueError(f"Expected image of shape (H,W,3) or (1,H,W,3), got {preprocessed_image.shape}")

    # Build a model that maps input → (conv outputs, predictions)
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    # Global average pooling over feature map height/width
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]  # remove batch
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    # ReLU + normalize to [0,1]
    heatmap = tf.nn.relu(heatmap)
    max_val = tf.reduce_max(heatmap)
    heatmap = tf.where(max_val > 0, heatmap / max_val, tf.zeros_like(heatmap))

    return heatmap.numpy()


def overlay_heatmap_on_rgb(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.35,
) -> np.ndarray:
    """
    Resize heatmap to image size, apply a colormap, and overlay on RGB image.

    Returns an RGB uint8 image with the heatmap blended on top.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H,W,3), got {rgb_image.shape}")

    h, w, _ = rgb_image.shape

    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Convert to 0-255 uint8
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # Apply color map (returns BGR), convert to RGB
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend with original image
    overlay = cv2.addWeighted(heatmap_color, alpha, rgb_image, 1 - alpha, 0)
    return overlay
