"""Exact and temperature-relaxed Tensor Logic reasoning engines.

Implements:
1. BooleanTensorLogicEngine: Exact relational deduction via Einstein summation
   over Boolean tensors iterated to fixpoint (Domingos 2025, Tensor Logic).
2. SoftTensorLogicEngine: Differentiable temperature-controlled relaxation.
3. Z2SubspaceProver: Algebraic O(d^3) GF(2) linear subspace invariance prover
   (addresses the O(2^d) scaling bottleneck identified in ~/projects/tensor-logic).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class DeductionTrace:
    """Audit trace for an exact Tensor Logic fixpoint deduction."""

    reach_matrix: np.ndarray
    iterations: int
    converged: bool


class BooleanTensorLogicEngine:
    """Exact relational deduction via Boolean Einstein summation.

    For a directed graph with adjacency matrix E in {0, 1}^{N x N}:
        R^(0) = I | E   (if allow_zero_hop) else E
        R^(t+1) = H(R^(t) + einsum('ij,jk->ik', R^(t), E))
    where H(x) = 1[x > 0] is the Heaviside step function.
    """

    def __init__(self, allow_zero_hop: bool = True) -> None:
        self.allow_zero_hop = allow_zero_hop

    @staticmethod
    def adjacency_from_edges(num_nodes: int, edges: Iterable[Iterable[int]]) -> np.ndarray:
        adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        for u, v in edges:
            adj[int(u), int(v)] = 1.0
        return adj

    def transitive_closure(
        self, adj: np.ndarray, max_steps: int | None = None
    ) -> DeductionTrace:
        n = adj.shape[0]
        limit = max_steps if max_steps is not None else max(n, 1)
        reach = (adj > 0).astype(np.float32)
        if self.allow_zero_hop:
            reach = np.maximum(reach, np.eye(n, dtype=np.float32))

        for step in range(1, limit + 1):
            composed = np.einsum("ij,jk->ik", reach, adj)
            next_reach = ((reach + composed) > 0.0).astype(np.float32)
            if np.array_equal(next_reach, reach):
                return DeductionTrace(
                    reach_matrix=next_reach, iterations=step, converged=True
                )
            reach = next_reach

        return DeductionTrace(reach_matrix=reach, iterations=limit, converged=False)

    def predict_reachability_prob(
        self, num_nodes: int, edges: Iterable[Iterable[int]], source: int, target: int
    ) -> float:
        adj = self.adjacency_from_edges(num_nodes, edges)
        trace = self.transitive_closure(adj)
        return float(trace.reach_matrix[source, target])

    @staticmethod
    def compose_relations(rel_a: np.ndarray, rel_b: np.ndarray) -> np.ndarray:
        """Exact binary relation composition: C(x, z) <- exists y: A(x, y) & B(y, z)."""
        return (np.einsum("ij,jk->ik", rel_a, rel_b) > 0.0).astype(np.float32)


class SoftTensorLogicEngine:
    """Temperature-controlled relaxation of Tensor Logic deduction.

    As temperature T -> 0+, sigmoid((x - threshold) / T) converges to the
    exact Heaviside step function H(x - threshold).
    """

    def __init__(
        self, temperature: float = 0.1, threshold: float = 0.5, allow_zero_hop: bool = True
    ) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be strictly positive")
        self.temperature = temperature
        self.threshold = threshold
        self.allow_zero_hop = allow_zero_hop

    def _soft_step(self, x: np.ndarray) -> np.ndarray:
        z = np.clip((x - self.threshold) / self.temperature, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def transitive_closure(self, adj: np.ndarray, steps: int | None = None) -> np.ndarray:
        n = adj.shape[0]
        num_steps = steps if steps is not None else max(n, 1)
        reach = adj.astype(np.float64).copy()
        if self.allow_zero_hop:
            reach = np.maximum(reach, np.eye(n, dtype=np.float64))
        for _ in range(num_steps):
            composed = np.einsum("ij,jk->ik", reach, adj)
            reach = self._soft_step(reach + composed)
        return reach


@dataclass
class Z2ProofResult:
    """Result of checking T(ker(C)) subseteq ker(C) over GF(2)."""

    passed: bool
    nullspace_dim: int
    counterexample_pre: list[int] | None = None
    counterexample_post: list[int] | None = None
    violated_constraint_row: int | None = None


class Z2SubspaceProver:
    """Algebraic O(d^3) GF(2) linear subspace invariance prover.

    Verifies whether a linear transition matrix T over Z_2 preserves the
    invariant subspace I = ker(C) = {v in Z_2^d : C v = 0 mod 2}.

    Theorem: Since T and C are linear over Z_2, T(ker(C)) <= ker(C) if and
    only if C (T b) = 0 (mod 2) for every basis vector b of ker(C).
    This replaces O(2^d) exhaustive state enumeration with O(d^3) Gaussian
    elimination, scaling past the 20-bit limit of exhaustive checkers.
    """

    @staticmethod
    def nullspace_basis_gf2(C: np.ndarray) -> list[np.ndarray]:
        """Compute a basis for ker(C) over GF(2) via RREF."""
        A = (np.asarray(C, dtype=np.int64) % 2).copy()
        if A.ndim != 2:
            raise ValueError("C must be a 2D matrix")
        m, d = A.shape
        pivot_cols: list[int] = []
        row = 0
        for col in range(d):
            if row >= m:
                break
            pivot = None
            for r in range(row, m):
                if A[r, col] == 1:
                    pivot = r
                    break
            if pivot is None:
                continue
            if pivot != row:
                A[[row, pivot]] = A[[pivot, row]]
            for r in range(m):
                if r != row and A[r, col] == 1:
                    A[r] ^= A[row]
            pivot_cols.append(col)
            row += 1

        pivot_set = set(pivot_cols)
        free_cols = [c for c in range(d) if c not in pivot_set]
        basis: list[np.ndarray] = []
        for free_col in free_cols:
            vec = np.zeros(d, dtype=np.int64)
            vec[free_col] = 1
            for r, pcol in enumerate(pivot_cols):
                if A[r, free_col] == 1:
                    vec[pcol] = 1
            basis.append(vec)
        return basis

    @classmethod
    def prove_invariance(cls, T: np.ndarray, C: np.ndarray) -> Z2ProofResult:
        """Prove or refute that T preserves ker(C) over GF(2)."""
        T_mod = np.asarray(T, dtype=np.int64) % 2
        C_mod = np.asarray(C, dtype=np.int64) % 2
        basis = cls.nullspace_basis_gf2(C_mod)
        for b in basis:
            post = (T_mod @ b) % 2
            residual = (C_mod @ post) % 2
            if np.any(residual != 0):
                violated = int(np.argmax(residual != 0))
                return Z2ProofResult(
                    passed=False,
                    nullspace_dim=len(basis),
                    counterexample_pre=b.tolist(),
                    counterexample_post=post.tolist(),
                    violated_constraint_row=violated,
                )
        return Z2ProofResult(passed=True, nullspace_dim=len(basis))
