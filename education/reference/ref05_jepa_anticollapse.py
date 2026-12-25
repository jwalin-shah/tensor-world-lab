"""Reference Solution 05."""

from __future__ import annotations

import numpy as np


def variance_floor_loss(z: np.ndarray, target_std: float = 1.0) -> float:
    std = np.sqrt(np.var(z, axis=0) + 1e-4)
    return float(np.mean(np.maximum(0.0, target_std - std)))
