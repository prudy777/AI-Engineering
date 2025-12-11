# src/utils/io.py
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Union

import cv2
import numpy as np

__all__ = [
    "read_image",
    "write_image",
    "bgr_to_rgb",
    "rgb_to_bgr",
    "read_json",
    "write_json",
    "encode_image_to_base64",
    "decode_image_from_base64",
]

NdArray = np.ndarray
PathLike = Union[str, Path]
BytesLike = Union[bytes, bytearray, memoryview]


def bgr_to_rgb(arr: NdArray) -> NdArray:
    """Convert BGR (OpenCV) to RGB. Expects HxWx3 uint8."""
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(arr: NdArray) -> NdArray:
    """Convert RGB to BGR (OpenCV). Expects HxWx3 uint8."""
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _imdecode_from_bytes(buf: BytesLike) -> NdArray:
    """
    Decode an image from raw bytes into BGR ndarray using OpenCV.
    Raises ValueError if decoding fails.
    """
    np_buf = np.frombuffer(buf, dtype=np.uint8)
    img_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Failed to decode image from provided bytes.")
    return img_bgr


def read_image(source: Union[PathLike, BytesLike]) -> NdArray:
    """
    Read an image and return **RGB** uint8 array (H, W, 3).

    - If 'source' is a path-like, uses cv2.imread (BGR) then converts to RGB.
    - If 'source' is bytes-like, decodes with cv2.imdecode then converts to RGB.
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {p}")
        return bgr_to_rgb(img_bgr)

    # bytes-like
    return bgr_to_rgb(_imdecode_from_bytes(source))  # type: ignore[arg-type]


def write_image(path: PathLike, rgb_image: NdArray) -> None:
    """
    Save an **RGB** image to disk by converting to BGR for OpenCV.
    Creates parent directories if missing.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    bgr = rgb_to_bgr(rgb_image)
    ok = cv2.imwrite(str(p), bgr)
    if not ok:
        raise IOError(f"Failed to write image to: {p}")


def read_json(path: PathLike) -> Any:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: PathLike, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def encode_image_to_base64(rgb_image: NdArray, ext: str = ".png") -> str:
    """
    Encode an RGB image to a base64 string (no header). Use '.png' or '.jpg'.
    """
    bgr = rgb_to_bgr(rgb_image)
    ok, buf = cv2.imencode(ext, bgr)
    if not ok:
        raise ValueError(f"Failed to encode image as {ext}")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_image_from_base64(b64_str: str) -> NdArray:
    """
    Decode a base64 string (no header) into an **RGB** image.
    """
    raw = base64.b64decode(b64_str.encode("ascii"))
    return bgr_to_rgb(_imdecode_from_bytes(raw))
