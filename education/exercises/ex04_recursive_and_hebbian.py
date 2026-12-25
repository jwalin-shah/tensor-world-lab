"""Student Exercise 04 — Hebbian Plasticity Update."""

from __future__ import annotations

import numpy as np


def hebbian_synapse_update(
    sigma: np.ndarray, pre: np.ndarray, post: np.ndarray, decay: float = 0.85, rate: float = 0.1
) -> np.ndarray:
    """Update fast synaptic matrix: sigma_new = decay * sigma + rate * (pre.T @ post) / N."""
    raise NotImplementedError("Implement hebbian_synapse_update")
