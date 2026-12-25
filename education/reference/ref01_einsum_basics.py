"""Reference Solution 01 — Kept separate from student exercises."""

from __future__ import annotations

import numpy as np


def boolean_compose(rel_a: np.ndarray, rel_b: np.ndarray) -> np.ndarray:
    return (np.einsum("ij,jk->ik", rel_a, rel_b) > 0).astype(np.float32)


def tropical_min_plus(dist_a: np.ndarray, dist_b: np.ndarray) -> np.ndarray:
    return np.min(dist_a[:, :, None] + dist_b[None, :, :], axis=1)


def batched_bilinear(x: np.ndarray, w: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.einsum("bi,ij,bj->b", x, w, y)
