# src/utils/paths.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import yaml

__all__ = [
    "get_project_root",
    "ensure_dir",
    "load_cfg",
    "cfg_get",
    "path_from_cfg",
]

_CFG_CACHE: Dict[str, Any] | None = None
_CFG_PATH: Path | None = None


def get_project_root() -> Path:
    """
    Resolve the repository root dynamically by walking up from this file
    until a directory containing 'configs' is found. Fallback: two levels up.
    """
    here = Path(__file__).resolve()
    for p in [here, *here.parents]:
        if (p / "configs").is_dir():
            return p
    # Fallback to repo_root/src/utils -> repo_root
    return here.parents[2]


def ensure_dir(path: Path | str) -> Path:
    """
    Ensure a directory exists. If 'path' points to a file (has suffix),
    ensure its parent exists. Returns a Path to the directory created/existing.
    """
    p = Path(path)
    target = p if p.suffix == "" else p.parent
    target.mkdir(parents=True, exist_ok=True)
    return target


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _dot_get(d: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def load_cfg(path: Path | None = None) -> Dict[str, Any]:
    """
    Load and cache the main config (YAML or JSON). By default, reads configs/serve.yaml.
    """
    global _CFG_CACHE, _CFG_PATH
    if _CFG_CACHE is not None and (path is None or Path(path) == _CFG_PATH):
        return _CFG_CACHE

    root = get_project_root()
    guess = root / "configs" / "serve.yaml"
    cfg_path = Path(path) if path else guess

    if not cfg_path.exists():
        # Try JSON fallback
        cfg_path = root / "configs" / "serve.json"

    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config file not found. Looked for: {guess} or {root/'configs/serve.json'}"
        )

    if cfg_path.suffix.lower() in {".yml", ".yaml"}:
        cfg = _load_yaml(cfg_path)
    elif cfg_path.suffix.lower() == ".json":
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported config format: {cfg_path.suffix}")

    _CFG_CACHE = cfg
    _CFG_PATH = cfg_path
    return cfg


def cfg_get(key: str, default: Any = None, *, path: Path | None = None) -> Any:
    """
    Get a value from config using dotted paths (e.g., 'runtime.img_size_classifier').
    """
    cfg = load_cfg(path)
    return _dot_get(cfg, key, default)


def path_from_cfg(key: str, *, path: Path | None = None) -> Path:
    """
    Resolve a filesystem path from the config (dotted key) to an absolute Path.
    """
    root = get_project_root()
    val = cfg_get(key, path=path)
    if val is None:
        raise KeyError(f"Missing config key: {key}")
    return (root / str(val)).resolve()
