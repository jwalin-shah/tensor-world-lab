"""Reference Solution 02 — Kept separate from student exercises."""

from __future__ import annotations

import numpy as np


def transitive_closure_repeated_squaring(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    reach = ((adj > 0) | np.eye(n, dtype=bool)).astype(np.float32)
    while True:
        next_reach = ((reach + np.einsum("ij,jk->ik", reach, reach)) > 0).astype(np.float32)
        if np.array_equal(next_reach, reach):
            return reach
        reach = next_reach


def verify_z2_invariance_on_basis(
    T: np.ndarray, C: np.ndarray, basis: list[np.ndarray]
) -> bool:
    T_mod = np.asarray(T, dtype=np.int64) % 2
    C_mod = np.asarray(C, dtype=np.int64) % 2
    for b in basis:
        post = (T_mod @ (np.asarray(b, dtype=np.int64) % 2)) % 2
        if np.any((C_mod @ post) % 2 != 0):
            return False
    return True
