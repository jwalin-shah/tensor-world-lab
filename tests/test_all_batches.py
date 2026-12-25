"""Comprehensive automated tests for Batch 2, Batch 3, and Batch 4 (WP-011..WP-020)."""

from __future__ import annotations

from twlab.benchmarks.associative_memory import run_associative_memory_benchmark
from twlab.benchmarks.causal_discovery import run_causal_discovery_benchmark
from twlab.benchmarks.digital_diagnosis import run_digital_diagnosis_benchmark
from twlab.benchmarks.jepa_world_model import run_jepa_vs_pixel_benchmark
from twlab.benchmarks.physical_control import run_physical_control_benchmark
from twlab.benchmarks.sciknow import (
    generate_sciknow_dataset,
    grade_sciknow_prediction,
    memorized_textbook_baseline,
    symbolic_science_solver,
)
from twlab.benchmarks.world_representations import run_representation_benchmark
from twlab.core.config import set_global_seed
from twlab.data.graph_reasoning import generate_reachability_dataset
from twlab.eval.grader import evaluate_predictor
from twlab.models.soft_tensor_logic import train_soft_tensor_logic


def test_wp011_soft_tensor_logic_recovers_ood_reachability():
    set_global_seed(42)
    ds = generate_reachability_dataset(seed=42, n_train=100, n_val=20, n_test_id=30, n_ood=30)
    train_ex = [ex for ex in ds["examples"] if ex["split"] == "train"]
    ood_ex = [ex for ex in ds["examples"] if ex["split"] == "unseen-structures"]
    model, _ = train_soft_tensor_logic(train_ex, epochs=18, lr=0.25)
    ood = evaluate_predictor(ood_ex, model.predict_prob, "unseen-structures")
    assert ood.accuracy >= 0.90


def test_wp013_associative_memory_benchmark():
    res = {r.mechanism: r for r in run_associative_memory_benchmark(seed=42)}
    assert res["external-kv-store"].clean_recall_acc == 1.0
    assert res["external-kv-store"].post_update_adaptability == 1.0
    assert res["modern-hopfield"].noisy_recall_acc >= 0.85


def test_wp014_sciknow_twl_v1_symbolic_vs_memorized():
    ds = generate_sciknow_dataset(seed=42, per_domain=50)
    assert ds["total_items"] == 200
    # Symbolic solver gets 100% across all splits
    for item in ds["items"]:
        pv, pu = symbolic_science_solver(item)
        ok, reason = grade_sciknow_prediction(item, pv, pu)
        assert ok, f"Symbolic solver failed {item['item_id']}: {reason}"
    # Memorized baseline fails on counterfactual-law split
    cf_items = [it for it in ds["items"] if it["split"] == "counterfactual-law"]
    cf_hits = sum(
        int(grade_sciknow_prediction(it, *memorized_textbook_baseline(it))[0]) for it in cf_items
    )
    assert cf_hits / len(cf_items) < 0.25
    # Dimension mismatch trap caught
    ok_bad, reason_bad = grade_sciknow_prediction(ds["items"][0], 10.0, "mol")
    assert not ok_bad and "dimension_mismatch" in reason_bad


def test_wp015_world_representations():
    res = {r.representation: r for r in run_representation_benchmark(seed=42)}
    assert res["dense-tensor"].hop3_acc == 1.0
    assert res["sparse-edge-graph"].hop3_acc == 1.0
    assert res["sparse-edge-graph"].memory_bytes < res["dense-tensor"].memory_bytes


def test_wp016_jepa_world_model_no_collapse():
    res = {r.model_name: r for r in run_jepa_vs_pixel_benchmark(seed=42, epochs=20)}
    assert res["mini-jepa-vicreg"].effective_rank >= 4.0
    assert res["mini-jepa-vicreg"].step1_probe_acc >= 0.30


def test_wp017_wp018_causal_active_beats_passive_and_uses_fewer_interventions():
    res = {r.strategy: r for r in run_causal_discovery_benchmark(num_trials=8, d=5, seed=42)}
    assert res["active-info-gain"].exact_dag_recovery_rate >= res["passive-observational"].exact_dag_recovery_rate
    assert res["active-info-gain"].mean_interventions_used <= res["random-interventional"].mean_interventions_used


def test_wp019_digital_diagnosis_zero_side_effects():
    res = {r.agent: r for r in run_digital_diagnosis_benchmark()}
    assert res["hypothesis-test-verify"].success_rate == 1.0
    assert res["hypothesis-test-verify"].side_effect_violations == 0
    assert res["open-loop-heuristic"].success_rate < 1.0


def test_wp020_physical_dynamics_energy_conservation():
    res = {r.model_name: r for r in run_physical_control_benchmark(seed=42, epochs=40)}
    assert res["physics-informed-symplectic"].ood_rollout20_mse < res["unconstrained-mlp-dynamics"].ood_rollout20_mse
    assert res["physics-informed-symplectic"].ood_energy_drift_pct < 15.0
