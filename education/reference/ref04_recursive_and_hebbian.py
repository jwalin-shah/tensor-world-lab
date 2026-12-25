"""Reference Solution 04."""

from __future__ import annotations

import numpy as np


def hebbian_synapse_update(
    sigma: np.ndarray, pre: np.ndarray, post: np.ndarray, decay: float = 0.85, rate: float = 0.1
) -> np.ndarray:
    n = max(pre.shape[0], 1)
    return decay * sigma + rate * (pre.T @ post) / n
