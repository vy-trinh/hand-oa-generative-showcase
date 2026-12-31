"""Small shared helpers: device choice, seeding, JSON output, wall-clock budgets."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import Cfg


def pick_device(cfg: Cfg) -> torch.device:
    """CUDA if present, else Apple MPS, else CPU; or whatever ``cfg.device`` names."""
    name = cfg.device
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    device = torch.device(name)
    if device.type == "cuda" and cfg.gpu_memory_fraction:
        # Keeps a shared machine usable: the process fails instead of taking all the memory.
        torch.cuda.set_per_process_memory_fraction(float(cfg.gpu_memory_fraction))
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def autocast(device: torch.device):
    """Mixed precision on CUDA; a no-op elsewhere (CPU runs stay exact for the tests)."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_jsonable) + "\n")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


class Budget:
    """Stops a loop when its wall-clock allowance is used up (``max_minutes`` may be null)."""

    def __init__(self, max_minutes: float | None) -> None:
        self.start = time.time()
        self.limit = None if max_minutes is None else float(max_minutes) * 60.0

    @property
    def seconds(self) -> float:
        return time.time() - self.start

    def exhausted(self) -> bool:
        return self.limit is not None and self.seconds >= self.limit


def lr_at(step: int, base_lr: float, warmup: int, total: int) -> float:
    """Linear warm-up followed by a cosine decay to 10% of the base rate."""
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def count_parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
