"""Student Exercise 02 — Exact Relational Fixpoints & GF(2) Invariants.

Test with:
    pytest education/tests/test_comprehension.py -k ex02
"""

from __future__ import annotations

import numpy as np


def transitive_closure_repeated_squaring(adj: np.ndarray) -> np.ndarray:
    """Compute reflexive transitive closure of adj in O(log N) Boolean matmuls.

    Hint:
        Start with R = (I + adj > 0), then iterate R <- (R + R @ R > 0) until fixpoint.
    """
    raise NotImplementedError("Implement transitive_closure_repeated_squaring")


def verify_z2_invariance_on_basis(
    T: np.ndarray, C: np.ndarray, basis: list[np.ndarray]
) -> bool:
    """Given a basis of ker(C) over GF(2), return True iff C @ (T @ b) == 0 (mod 2) for all b."""
    raise NotImplementedError("Implement verify_z2_invariance_on_basis")
