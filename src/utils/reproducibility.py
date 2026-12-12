"""Seeding, device selection and config loading."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch. `deterministic` trades a little speed for repeatability."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init: derive a distinct but reproducible seed per worker."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """CPU generator used for degradation sampling (noise is always drawn on CPU, then moved)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def get_device(preference: str = "auto") -> torch.device:
    """'auto' picks CUDA when available and falls back to CPU."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preference.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; use --device cpu or auto.")
    return torch.device(preference)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | os.PathLike) -> dict:
    """Load a YAML config. A `_base_: other.yaml` key (relative path) is merged underneath."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    return cfg


def in_channels(cfg: dict) -> int:
    color = cfg["data"]["color"]
    if color not in ("grayscale", "rgb"):
        raise ValueError(f"data.color must be 'grayscale' or 'rgb', got {color!r}")
    return 1 if color == "grayscale" else 3
