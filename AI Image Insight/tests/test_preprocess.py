# tests/test_preprocess.py
from pathlib import Path

import numpy as np

from src.runtime.preprocess import (
    resize_center_crop,
    normalize_imagenet,
    to_batch,
    letterbox_resize,
    undo_letterbox_boxes,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def test_resize_center_crop_square():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[..., 1] = 255  # green
    out = resize_center_crop(img, 64)
    assert out.shape == (64, 64, 3)
    # still mostly green
    assert int(out[..., 1].mean()) > 200


def test_resize_center_crop_rectangular():
    img = np.zeros((60, 120, 3), dtype=np.uint8)
    img[..., 2] = 255  # blue
    out = resize_center_crop(img, 80)
    assert out.shape == (80, 80, 3)
    # still mostly blue
    assert int(out[..., 2].mean()) > 200


def test_normalize_imagenet_range():
    # all-ones image (255 -> 1.0 after /255)
    img = np.full((10, 10, 3), 255, dtype=np.uint8)
    norm = normalize_imagenet(img)
    assert norm.shape == (10, 10, 3)
    assert norm.dtype == np.float32

    # check one pixel channel manually
    val = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert np.isclose(norm[0, 0, 0], val, atol=1e-5)


def test_to_batch_adds_dimension():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    batch = to_batch(img)
    assert batch.shape == (1, 32, 32, 3)


def test_letterbox_resize_and_undo_boxes():
    # Create a simple wide image
    h, w = 100, 200
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = 255  # red

    size = 320
    padded, info = letterbox_resize(img, size)
    assert padded.shape == (size, size, 3)

    # Suppose YOLO predicted a box that exactly covers the resized region horizontally
    # and vertically (after letterbox). This is just a synthetic test.
    new_h, new_w = info.new_shape
    x1 = info.pad_x
    y1 = info.pad_y
    x2 = info.pad_x + new_w
    y2 = info.pad_y + new_h

    boxes = np.array([[x1, y1, x2, y2]], dtype=np.float32)
    orig_boxes = undo_letterbox_boxes(boxes, info)

    # After undoing, box should match the original image extent approximately
    assert np.allclose(orig_boxes[0, 0], 0, atol=1e-1)      # x1 ≈ 0
    assert np.allclose(orig_boxes[0, 1], 0, atol=1e-1)      # y1 ≈ 0
    assert np.allclose(orig_boxes[0, 2], w, atol=1e-1)      # x2 ≈ original width
    assert np.allclose(orig_boxes[0, 3], h, atol=1e-1)      # y2 ≈ original height
