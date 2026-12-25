"""Configuration, deterministic seeding, and hardware detection utilities."""

from __future__ import annotations

import os
import platform
import random
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def detect_device(requested: str = "auto") -> str:
    """Resolve compute device: cpu, mps, or cuda."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_git_commit(repo_root: Path | None = None) -> str:
    """Return current git HEAD commit hash or 'uncommitted' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "uncommitted"


def get_hardware_profile() -> dict[str, Any]:
    """Return a concise snapshot of local compute hardware."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ),
    }


@dataclass
class ExperimentConfig:
    """Canonical configuration for any Tensor World Lab experiment."""

    run_id: str
    experiment_id: str
    mode: str  # "exploratory" | "confirmatory"
    task: str
    model_name: str
    dataset_path: str
    seed: int = 42
    device: str = "cpu"
    hyperparams: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
