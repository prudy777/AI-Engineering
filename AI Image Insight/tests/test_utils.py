# tests/test_utils.py
from pathlib import Path

import numpy as np

from src.utils.paths import (
    get_project_root,
    load_cfg,
    cfg_get,
    path_from_cfg,
    ensure_dir,
)
from src.utils.io import (
    read_image,
    write_image,
    rgb_to_bgr,
    bgr_to_rgb,
    write_json,
    read_json,
)


def test_paths_and_config():
    root = get_project_root()
    assert (root / "configs").exists()

    cfg = load_cfg()
    assert isinstance(cfg, dict)
    assert cfg_get("runtime.img_size_classifier") is not None

    model_path = path_from_cfg("paths.classifier_model")
    # Path resolves even if file doesn't exist yet
    assert isinstance(model_path, Path)


def test_image_roundtrip(tmp_path: Path):
    # create a tiny RGB image
    rgb = np.zeros((10, 12, 3), dtype=np.uint8)
    rgb[..., 0] = 255  # red
    out = tmp_path / "red.png"
    write_image(out, rgb)
    assert out.exists()

    rgb2 = read_image(out)
    assert rgb2.shape == (10, 12, 3)
    # red channel should dominate
    assert int(rgb2[..., 0].mean()) > 200


def test_bgr_rgb_conversions():
    rgb = np.array([[[10, 20, 30]]], dtype=np.uint8)
    bgr = rgb_to_bgr(rgb)
    rgb_back = bgr_to_rgb(bgr)
    assert np.array_equal(rgb, rgb_back)


def test_json_roundtrip(tmp_path: Path):
    data = {"a": 1, "b": [1, 2, 3]}
    p = tmp_path / "x.json"
    write_json(p, data)
    loaded = read_json(p)
    assert loaded == data


def test_ensure_dir(tmp_path: Path):
    f = tmp_path / "sub/dir/file.txt"
    d = ensure_dir(f)
    assert d.exists()
    assert d.is_dir()
