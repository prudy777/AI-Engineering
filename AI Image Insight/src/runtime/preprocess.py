# src/runtime/preprocess.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

# Common ImageNet normalization stats (RGB order)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class LetterboxInfo:
    """Metadata for reversing letterbox transforms if needed."""
    scale: float              # scale factor applied to original image
    pad_x: int                # left padding in pixels
    pad_y: int                # top padding in pixels
    new_shape: Tuple[int, int]  # (height, width) after resize, before pad
    target_size: int          # final square size (height=width=target_size)


def resize_center_crop(rgb_image: np.ndarray, size: int) -> np.ndarray:
    """
    Resize an RGB image so that the shorter side == `size`,
    then take a centered square crop of shape (size, size, 3).

    This keeps aspect ratio, similar to many Keras/Torch pipelines.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H,W,3), got {rgb_image.shape}")

    h, w, _ = rgb_image.shape

    # If already square, just resize.
    if h == w:
        return cv2.resize(rgb_image, (size, size), interpolation=cv2.INTER_AREA)

    # Scale so that min(h, w) == size
    scale = size / min(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Center crop to (size, size)
    top = (new_h - size) // 2
    left = (new_w - size) // 2
    bottom = top + size
    right = left + size

    cropped = resized[top:bottom, left:right, :]
    if cropped.shape[0] != size or cropped.shape[1] != size:
        # Safety check in case of off-by-one rounding
        cropped = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    return cropped


def normalize_imagenet(rgb_image: np.ndarray) -> np.ndarray:
    """
    Convert uint8 RGB image [0,255] to float32, scale to [0,1],
    then normalize with ImageNet mean/std.

    Output shape: same (H, W, 3), dtype float32.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H,W,3), got {rgb_image.shape}")

    img = rgb_image.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img


def to_batch(img: np.ndarray) -> np.ndarray:
    """
    Add a batch dimension at axis=0 for model inference.

    Input: (H, W, C)
    Output: (1, H, W, C)
    """
    if img.ndim != 3:
        raise ValueError(f"Expected 3D image tensor (H,W,C), got shape {img.shape}")
    return np.expand_dims(img, axis=0)


def letterbox_resize(
    rgb_image: np.ndarray,
    size: int,
    pad_color: int = 114,
) -> tuple[np.ndarray, LetterboxInfo]:
    """
    Resize an RGB image to fit inside a square (size x size)
    while keeping aspect ratio, then pad the remaining area.

    This mimics YOLO-style 'letterbox' resizing.

    Returns:
      - padded_image: uint8 RGB image of shape (size, size, 3)
      - LetterboxInfo with scale + padding metadata
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H,W,3), got {rgb_image.shape}")

    h, w, _ = rgb_image.shape

    # Compute scale to fit into square
    scale = min(size / h, size / w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(rgb_image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create padded canvas
    padded = np.full((size, size, 3), pad_color, dtype=np.uint8)

    # Center the resized image
    pad_x = (size - new_w) // 2  # left
    pad_y = (size - new_h) // 2  # top

    padded[pad_y : pad_y + new_h, pad_x : pad_x + new_w, :] = resized

    info = LetterboxInfo(
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        new_shape=(new_h, new_w),
        target_size=size,
    )
    return padded, info


def undo_letterbox_boxes(
    boxes_xyxy: np.ndarray,
    info: LetterboxInfo,
) -> np.ndarray:
    """
    Reverse letterbox transform on bounding boxes.

    Input:
      boxes_xyxy: array of shape (N, 4) in [x1, y1, x2, y2] format,
                  coordinates in the letterboxed image space (size x size).
      info: LetterboxInfo from letterbox_resize.

    Output:
      array of shape (N, 4) with coordinates in the original image space.
    """
    if boxes_xyxy.ndim != 2 or boxes_xyxy.shape[1] != 4:
        raise ValueError(f"Expected (N,4) boxes, got {boxes_xyxy.shape}")

    boxes = boxes_xyxy.astype(np.float32).copy()

    # Remove padding
    boxes[:, [0, 2]] -= info.pad_x  # x1, x2
    boxes[:, [1, 3]] -= info.pad_y  # y1, y3

    # Undo scaling
    boxes /= info.scale

    return boxes
