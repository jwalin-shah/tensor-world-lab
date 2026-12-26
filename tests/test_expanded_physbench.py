"""Tests for E14 Expanded 6-Mechanism Physical Intelligence Dataset & Visual Object Permanence."""

from twlab.robotics.expanded_physbench import (
    _fast_slide_dataset,
    collect_collision_and_elasticity_datasets,
)


def test_curated_slide_dataset_excludes_table_falls() -> None:
    rows = _fast_slide_dataset(40, mus=[0.08, 0.40, 0.95], gs=[3.71, 9.81], seed=7)
    assert len(rows) == 40
    # Every curated on-table slide must stay strictly within table width (< 1.25m)
    assert all(0.0 < r["d_final"] < 1.25 for r in rows)


def test_two_body_collision_mass_inference_and_elasticity() -> None:
    res = collect_collision_and_elasticity_datasets(seed=7)
    assert res["collision_mass_inference"]["analytical_momentum_mass_mae_kg"] < 0.08
    assert res["collision_mass_inference"]["mlp_mass_mae_kg"] < 0.08
    assert res["elasticity_bounce_prediction"]["ood_peak_bounce_mae_m"] < 0.02
