"""Automated unit tests for Track A (Composable) and Track D (Alternative Architectures)."""

from __future__ import annotations

from pathlib import Path

from twlab.experiments.composable_intelligence import (
    ExplicitTensorMemoryStateTracker,
    deterministic_router,
    run_atomic_rule_discovery_and_composition,
)
from twlab.experiments.jepa_sweep_and_pusht import PushTEnv


def test_track_a_explicit_state_tracker_and_composition():
    st = ExplicitTensorMemoryStateTracker()
    assert st.solve("x=2; x=x*3; x=x+4; x=x-1. Final x:") == "9"
    assert st.solve("a=1; b=2; a,b=b,a+b; a,b=b,a+b; a,b=b,a+b. Final b:") == "8"
    assert deterministic_router("Compute: 12 + 34 =") == "arithmetic"
    assert deterministic_router("a=1; b=2; a,b=b,a+b. Final b:") == "state_tracking"
    comp = run_atomic_rule_discovery_and_composition(seed=42)
    assert comp["atomic_classification_acc"] == 1.0
    assert comp["depth4_compositional_transfer_acc"] == 1.0


def test_track_b_pusht_physics_contact():
    import numpy as np

    env = PushTEnv(distractor_dims=8)
    s0 = np.array([-0.25, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    s1 = env.step_physics(s0, np.array([0.15, 0.0], dtype=np.float32))
    assert s1[2] > s0[2]  # pusher moves block in +x direction
    obs = env.observe(s1, np.random.default_rng(0))
    assert obs.shape == (13,)
