"""Smoke tests for RecurrentGraphReasoner training and inference."""

from __future__ import annotations

from twlab.core.config import set_global_seed
from twlab.data.graph_reasoning import generate_reachability_dataset
from twlab.eval.grader import evaluate_predictor
from twlab.models.recurrent_gnn import train_recurrent_reasoner


def test_recurrent_gnn_trains_and_beats_chance_in_distribution():
    set_global_seed(42)
    ds = generate_reachability_dataset(seed=42, n_train=120, n_val=30, n_test_id=40, n_ood=30)
    train_ex = [ex for ex in ds["examples"] if ex["split"] == "train"]
    val_ex = [ex for ex in ds["examples"] if ex["split"] == "val"]
    test_ex = [ex for ex in ds["examples"] if ex["split"] == "test-id"]

    model, summary = train_recurrent_reasoner(
        train_ex, val_ex, hidden_dim=24, num_steps=4, epochs=15, lr=5e-3, device="cpu"
    )
    assert summary.parameter_count > 0
    res = evaluate_predictor(
        test_ex,
        lambda n, e, s, t: model.predict_prob(n, e, s, t, device="cpu"),
        "test-id",
    )
    assert res.accuracy >= 0.70
