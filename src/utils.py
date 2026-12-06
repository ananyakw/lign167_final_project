"""Small shared helpers: config loading, seeding, paths, result folders."""
from __future__ import annotations

import json
import os
import random
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | os.PathLike) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def repo_path(p: str | os.PathLike) -> Path:
    """Resolve a path relative to the repo root (absolute paths pass through)."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(name: str = "auto"):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def results_dir(cfg: dict, sub: str | None = None) -> Path:
    """results/<name>/[sub]/ ; also snapshots the config there for reproducibility."""
    d = repo_path(cfg["analysis"]["results_dir"])
    if sub:
        d = d / sub
    d.mkdir(parents=True, exist_ok=True)
    src = cfg.get("_config_path")
    if src and Path(src).exists():
        shutil.copy(src, d / "config_used.yaml")
    return d


def write_json(obj, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")
