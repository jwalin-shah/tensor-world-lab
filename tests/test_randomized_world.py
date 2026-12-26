"""Tests for Randomized External-Knowledge 4-Kind Separation Environment."""

from __future__ import annotations

from pathlib import Path

from twlab.experiments.randomized_world_knowledge import run_randomized_world_experiment


def test_randomized_world_knowledge_separation(tmp_path: Path):
    res = run_randomized_world_experiment(out_dir=tmp_path, seed=42)
    by_sys = {r["system"]: r for r in res["results"]}
    # Parametric memorization fails on re-randomized worlds
    assert by_sys["parametric-only-neural"]["overall_acc"] < 0.35
    # Retrieval without epistemic verification solves facts & 2-hop, but fails missing/conflict traps (50%)
    assert by_sys["neural-plus-external-retrieval-unverified"]["by_kind"]["direct_fact"] == 1.0
    assert by_sys["neural-plus-external-retrieval-unverified"]["by_kind"]["two_hop_procedural"] == 1.0
    assert by_sys["neural-plus-external-retrieval-unverified"]["by_kind"]["epistemic_missing"] == 0.0
    assert by_sys["neural-plus-external-retrieval-unverified"]["by_kind"]["epistemic_contradiction"] == 0.0
    # Retrieval + Epistemic Verification solves 100% across all 4 knowledge kinds!
    assert by_sys["retrieval-plus-epistemic-verification"]["overall_acc"] == 1.0
