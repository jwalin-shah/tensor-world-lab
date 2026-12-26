"""Tests for Tensor World Lab x Cyberwave local MuJoCo robotics pipeline."""

from pathlib import Path
import numpy as np

from twlab.robotics.modular_agent import (
    GoalInterpreter,
    OutcomeVerifier,
    analytical_friction_from_slide,
    execute_calibrated_push,
    execute_gravity_drop_test,
    plan_launch_speed,
)
from twlab.robotics.mujoco_env import PhysicsParams, TabletopMuJoCoEnv


def test_mujoco_snapshot_determinism_and_counterfactual() -> None:
    env = TabletopMuJoCoEnv()
    env.reset(obj_pos=(0.24, 0.0, 0.025), physics=PhysicsParams(gravity=9.81, friction=0.35, mass=0.25))
    snap = env.snapshot_state()
    env.set_action((0.35, 0.0, 0.028))
    o1 = env.step(30)
    env.restore_state(snap)
    env.set_action((0.35, 0.0, 0.028))
    o2 = env.step(30)
    assert np.allclose(o1.obj_pos, o2.obj_pos, atol=1e-9)
    env.close()


def test_gravity_drop_identification_and_active_friction_recovery() -> None:
    env = TabletopMuJoCoEnv()
    # 1. Gravity identification on Mars (3.71 m/s^2)
    env.set_physics(PhysicsParams(gravity=3.71, friction=0.40, mass=0.25))
    drop = execute_gravity_drop_test(env, drop_height=0.24)
    assert abs(drop["est_g"] - 3.71) < 0.15

    # 2. Unexpected ice friction (mu=0.10): nominal fails, active probe adapts and recovers!
    goal = GoalInterpreter.parse("Slide cube to target", default_target=(0.48, 0.0))
    phys = PhysicsParams(gravity=9.81, friction=0.10, mass=0.25)
    start = (0.16, 0.0, 0.025)
    dist = goal.target_xy[0] - start[0]

    env.reset(obj_pos=start, target_pos=(goal.target_xy[0], 0.0, 0.025), physics=phys)
    v_nom = plan_launch_speed(dist, mu_hat=0.40, g_hat=9.81)
    obs1, info1 = execute_calibrated_push(env, goal.target_xy, v_nom)
    ver1 = OutcomeVerifier.verify_slide(start[:2], obs1.obj_pos, goal.target_xy)
    assert not ver1.success
    assert ver1.failure_mode == "OVERSHOOT_LOW_FRICTION"

    # Active diagnostic probe (gentle tap stays on table) -> exact friction identification!
    env.reset(obj_pos=start, target_pos=(goal.target_xy[0], 0.0, 0.025), physics=phys)
    _, probe_info = execute_calibrated_push(env, goal.target_xy, 0.52)
    mu_hat = analytical_friction_from_slide(probe_info["launch_speed"], probe_info["slide_distance_m"], g_hat=9.81)
    assert abs(mu_hat - 0.10) < 0.02

    env.reset(obj_pos=start, target_pos=(goal.target_xy[0], 0.0, 0.025), physics=phys)
    v_adapt = plan_launch_speed(dist, mu_hat=mu_hat, g_hat=9.81)
    obs2, _ = execute_calibrated_push(env, goal.target_xy, v_adapt)
    ver2 = OutcomeVerifier.verify_slide(start[:2], obs2.obj_pos, goal.target_xy)
    assert ver2.success
    env.close()
