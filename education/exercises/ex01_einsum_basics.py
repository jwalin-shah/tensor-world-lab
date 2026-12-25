"""Student Exercise 01 — Tensor Contractions, Einsum, and Semirings.

Instructions:
    Implement each function below using NumPy. Do NOT look at
    `education/reference/ref01_einsum_basics.py` until your tests pass!

Test with:
    pytest education/tests/test_comprehension.py -k ex01
"""

from __future__ import annotations

import numpy as np


def boolean_compose(rel_a: np.ndarray, rel_b: np.ndarray) -> np.ndarray:
    """Compute Boolean relation composition C(i, k) = exists j: A(i, j) & B(j, k).

    Args:
        rel_a: binary array of shape (N, M)
        rel_b: binary array of shape (M, K)
    Returns:
        float32 array of shape (N, K) with entries strictly in {0.0, 1.0}.
    """
    raise NotImplementedError("Implement boolean_compose using np.einsum and thresholding")


def tropical_min_plus(dist_a: np.ndarray, dist_b: np.ndarray) -> np.ndarray:
    """Compute one tropical (min, +) matrix product: C[i, k] = min_j (A[i, j] + B[j, k]).

    Args:
        dist_a: float array of shape (N, M), np.inf for missing edges
        dist_b: float array of shape (M, K), np.inf for missing edges
    Returns:
        float array of shape (N, K)
    """
    raise NotImplementedError("Implement tropical_min_plus via broadcasting")


def batched_bilinear(x: np.ndarray, w: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute s_b = sum_{i,j} x_{b,i} W_{i,j} y_{b,j} using np.einsum.

    Args:
        x: shape (B, D)
        w: shape (D, D)
        y: shape (B, D)
    Returns:
        shape (B,)
    """
    raise NotImplementedError("Implement batched_bilinear with a single np.einsum call")
