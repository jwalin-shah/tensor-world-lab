"""Tests for procedural graph dataset generation and independent grader."""

from __future__ import annotations

from twlab.data.graph_reasoning import generate_reachability_dataset
from twlab.eval.grader import evaluate_predictor
from twlab.models.tensor_logic import BooleanTensorLogicEngine


def test_dataset_determinism_and_version_hash():
    ds1 = generate_reachability_dataset(seed=7, n_train=20, n_val=10, n_test_id=10, n_ood=12)
    ds2 = generate_reachability_dataset(seed=7, n_train=20, n_val=10, n_test_id=10, n_ood=12)
    assert ds1["dataset_version"] == ds2["dataset_version"]
    assert ds1["examples"] == ds2["examples"]


def test_exact_tensor_logic_achieves_100_percent_on_id_and_ood():
    ds = generate_reachability_dataset(seed=42, n_train=20, n_val=10, n_test_id=40, n_ood=40)
    engine = BooleanTensorLogicEngine(allow_zero_hop=True)

    id_ex = [ex for ex in ds["examples"] if ex["split"] == "test-id"]
    ood_ex = [ex for ex in ds["examples"] if ex["split"] == "unseen-structures"]

    id_res = evaluate_predictor(id_ex, engine.predict_reachability_prob, "test-id")
    ood_res = evaluate_predictor(ood_ex, engine.predict_reachability_prob, "unseen-structures")

    assert id_res.accuracy == 1.0
    assert ood_res.accuracy == 1.0
    assert id_res.failures == []
    assert ood_res.failures == []
