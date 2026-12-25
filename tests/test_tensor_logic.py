"""Tests for BooleanTensorLogicEngine, SoftTensorLogicEngine, and Z2SubspaceProver."""

from __future__ import annotations

import numpy as np
import pytest

from twlab.models.tensor_logic import (
    BooleanTensorLogicEngine,
    SoftTensorLogicEngine,
    Z2SubspaceProver,
)


def test_boolean_transitive_closure_chain_and_cycle():
    eng = BooleanTensorLogicEngine(allow_zero_hop=True)
    # 0->1->2->3 and disconnected cycle 4->5->4
    edges = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 4)]
    adj = eng.adjacency_from_edges(6, edges)
    trace = eng.transitive_closure(adj)
    assert trace.converged is True
    assert trace.reach_matrix[0, 3] == 1.0
    assert trace.reach_matrix[3, 0] == 0.0
    assert trace.reach_matrix[4, 5] == 1.0
    assert trace.reach_matrix[5, 4] == 1.0
    assert trace.reach_matrix[0, 4] == 0.0


def test_soft_tensor_logic_converges_to_boolean_at_low_temperature():
    edges = [(0, 1), (1, 2), (2, 3)]
    bool_eng = BooleanTensorLogicEngine(allow_zero_hop=True)
    adj = bool_eng.adjacency_from_edges(4, edges)
    exact = bool_eng.transitive_closure(adj).reach_matrix

    soft_eng = SoftTensorLogicEngine(temperature=0.05, allow_zero_hop=True)
    soft = soft_eng.transitive_closure(adj, steps=4)
    np.testing.assert_allclose(soft, exact, atol=1e-3)


def test_z2_subspace_prover_matches_exhaustive_and_scales_to_32_bits():
    # 4-bit system: constraint x0^x1=0 and x2^x3=0
    C = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int64)
    # Swap (0,1) and swap (2,3) -> preserves ker(C)
    T_valid = np.array(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.int64
    )
    res_ok = Z2SubspaceProver.prove_invariance(T_valid, C)
    assert res_ok.passed is True
    assert res_ok.nullspace_dim == 2

    # Break x0^x1=0 by clearing bit 0
    T_broken = T_valid.copy()
    T_broken[0, :] = 0
    res_bad = Z2SubspaceProver.prove_invariance(T_broken, C)
    assert res_bad.passed is False
    assert res_bad.violated_constraint_row == 0
    assert res_bad.counterexample_pre is not None

    # Scale test: 32-bit system (2^32 = 4.29B states, impossible for exhaustive loop)
    d = 32
    C32 = np.zeros((16, d), dtype=np.int64)
    T32 = np.eye(d, dtype=np.int64)
    for i in range(16):
        C32[i, 2 * i] = 1
        C32[i, 2 * i + 1] = 1
    res32 = Z2SubspaceProver.prove_invariance(T32, C32)
    assert res32.passed is True
    assert res32.nullspace_dim == 16
