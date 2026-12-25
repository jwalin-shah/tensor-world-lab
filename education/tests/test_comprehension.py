"""Independent comprehension tests for M01, M02, and M03.

Set TWLAB_EDU_TARGET=reference to verify the reference implementations, or
TWLAB_EDU_TARGET=student (default) to grade your own work in education/exercises/.
"""

from __future__ import annotations

import importlib
import os

import numpy as np
import pytest


def _load_module(ex_name: str, ref_name: str):
    target = os.environ.get("TWLAB_EDU_TARGET", "reference")
    if target == "student":
        return importlib.import_module(f"education.exercises.{ex_name}")
    return importlib.import_module(f"education.reference.{ref_name}")


def test_ex01_boolean_compose_and_no_count_leakage():
    mod = _load_module("ex01_einsum_basics", "ref01_einsum_basics")
    # Diamond graph: 0->1, 0->2, 1->3, 2->3 has TWO paths 0->3; Boolean output must be 1.0, not 2.0
    a = np.array([[0, 1, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=np.float32)
    out = mod.boolean_compose(a, a)
    assert out.shape == (4, 4)
    assert out[0, 3] == 1.0
    assert np.all(np.isin(out, [0.0, 1.0]))


def test_ex01_tropical_min_plus():
    mod = _load_module("ex01_einsum_basics", "ref01_einsum_basics")
    inf = np.inf
    d = np.array([[0.0, 2.0, inf], [inf, 0.0, 3.0], [inf, inf, 0.0]])
    out = mod.tropical_min_plus(d, d)
    assert out[0, 2] == pytest.approx(5.0)
    assert out[0, 1] == pytest.approx(2.0)


def test_ex01_batched_bilinear():
    mod = _load_module("ex01_einsum_basics", "ref01_einsum_basics")
    x = np.array([[1.0, 2.0], [0.0, 3.0]])
    w = np.array([[2.0, 0.0], [1.0, 4.0]])
    y = np.array([[3.0, 1.0], [2.0, 1.0]])
    out = mod.batched_bilinear(x, w, y)
    expected = np.array([x[0] @ w @ y[0], x[1] @ w @ y[1]])
    np.testing.assert_allclose(out, expected)


def test_ex02_transitive_closure_repeated_squaring():
    mod = _load_module("ex02_boolean_closure", "ref02_boolean_closure")
    # 6-node chain: 0->1->2->3->4->5
    adj = np.zeros((6, 6), dtype=np.float32)
    for i in range(5):
        adj[i, i + 1] = 1.0
    reach = mod.transitive_closure_repeated_squaring(adj)
    for i in range(6):
        for j in range(6):
            assert reach[i, j] == (1.0 if i <= j else 0.0)


def test_ex02_z2_invariance():
    mod = _load_module("ex02_boolean_closure", "ref02_boolean_closure")
    # Constraint: x0 ^ x1 = 0 (bits 0 and 1 must match). Basis of ker(C): [1, 1]
    C = np.array([[1, 1]])
    basis = [np.array([1, 1])]
    T_ok = np.array([[0, 1], [1, 0]])  # swaps bits 0 and 1 -> preserves x0 ^ x1 = 0
    T_bad = np.array([[1, 0], [0, 0]])  # zeros bit 1 -> breaks x0 ^ x1 = 0 on [1, 1]
    assert mod.verify_z2_invariance_on_basis(T_ok, C, basis) is True
    assert mod.verify_z2_invariance_on_basis(T_bad, C, basis) is False


def test_ex03_forward_message_direction_and_horizon():
    mod = _load_module("ex03_neural_reachability", "ref03_neural_reachability")
    # Edges: 0 -> 2 and 1 -> 2
    adj = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    states = np.array([[2.0, 0.0], [4.0, 2.0], [0.0, 0.0]])
    out = mod.forward_message_step(adj, states)
    # Node 2 receives mean of node 0 and node 1 = [3.0, 1.0]; nodes 0 and 1 receive [0, 0]
    np.testing.assert_allclose(out[2], [3.0, 1.0])
    np.testing.assert_allclose(out[0], [0.0, 0.0])
    assert mod.max_reachable_hops(4) == 4


def test_ex04_hebbian_synapse_update():
    mod = _load_module("ex04_recursive_and_hebbian", "ref04_recursive_and_hebbian")
    sigma = np.zeros((2, 2))
    pre = np.array([[1.0, 0.0], [1.0, 0.0]])
    post = np.array([[0.0, 2.0], [0.0, 2.0]])
    out = mod.hebbian_synapse_update(sigma, pre, post, decay=0.5, rate=0.1)
    assert out[0, 1] == pytest.approx(0.2)
    assert out[1, 0] == pytest.approx(0.0)


def test_ex05_variance_floor_loss():
    mod = _load_module("ex05_jepa_anticollapse", "ref05_jepa_anticollapse")
    collapsed = np.ones((16, 4))
    spread = np.random.default_rng(0).normal(0.0, 2.0, size=(64, 4))
    assert mod.variance_floor_loss(collapsed) > 0.9
    assert mod.variance_floor_loss(spread) < 0.05


def test_ex06_select_most_informative_node():
    mod = _load_module("ex06_causal_interventions", "ref06_causal_interventions")
    # Star graph centered at node 2
    skel = np.zeros((4, 4), dtype=np.int64)
    for v in (0, 1, 3):
        skel[2, v] = skel[v, 2] = 1
    assert mod.select_most_informative_node(skel, set()) == 2

