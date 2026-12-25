"""Student Exercise 05 — VICReg Variance Floor & Effective Rank."""

from __future__ import annotations

import numpy as np


def variance_floor_loss(z: np.ndarray, target_std: float = 1.0) -> float:
    """Compute mean(max(0, target_std - std(z, axis=0))) to prevent representation collapse."""
    raise NotImplementedError("Implement variance_floor_loss")
