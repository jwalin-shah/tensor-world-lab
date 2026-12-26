"""Tests for E12 Operator Mechanics (100K/1M Conventional vs Recurrent-Depth +/- External Retrieval)."""

from __future__ import annotations

from twlab.experiments.operator_mechanics_exp import (
    VOCAB,
    OperatorTransformer,
    generate_operator_dataset,
)


def test_operator_dataset_disjoint_entities_and_model_scales():
    tr = generate_operator_dataset(num_samples=25, seed=42, entity_range=(0, 30), value_range=(0, 30), include_ood_3hop=False)
    te = generate_operator_dataset(num_samples=30, seed=99, entity_range=(30, 60), value_range=(30, 60), include_ood_3hop=True)
    assert all(s.level != "OOD_three_hop" for s in tr)
    assert any(s.level == "OOD_three_hop" for s in te)
    m100k = OperatorTransformer(len(VOCAB), d=64, n_layers=4, n_heads=4, d_ff=160, loops=1)
    m1m = OperatorTransformer(len(VOCAB), d=192, n_layers=4, n_heads=6, d_ff=512, loops=1)
    assert 100_000 <= m100k.param_count() <= 250_000
    assert 1_000_000 <= m1m.param_count() <= 2_000_000
