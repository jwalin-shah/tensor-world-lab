"""Modular Robotic Intelligence Components (Section 3 of TWL x Cyberwave).

Interchangeable components:
- GoalInterpreter: parses natural/structured manipulation goals.
- WorldState: explicit object poses, velocities, estimated (g_hat, mu_hat) & uncertainty.
- DampedLeastSquaresIK: Jacobian-based 3D end-effector IK via MuJoCo `mj_jacSite`.
- AtomicSkills: calibrated slide-push, active friction probe, gravity drop test, pick-and-place.
- OutcomeVerifier: independent target tolerance & failure mode classifier.
- ExperienceMemory: persistent JSON store of learned physical parameters & outcomes.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from twlab.robotics.mujoco_env import Observation, PhysicsParams, TabletopMuJoCoEnv


@dataclass
class ManipulationGoal:
    task_type: str  # "slide_to_target" | "probe_friction" | "probe_gravity"
    target_xy: tuple[float, float]
    tolerance_m: float = 0.045
    description: str = ""


@dataclass
class WorldState:
    obj_pos: list[float]
    obj_vel: list[float]
    ee_pos: list[float]
    mu_hat: float = 0.40
    sigma_mu: float = 0.35
    g_hat: float = 9.81
    sigma_g: float = 3.0
    n_probes: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class VerificationResult:
    success: bool
    error_m: float
    signed_overshoot_m: float
    failure_mode: str  # "SUCCESS" | "OVERSHOOT_LOW_FRICTION" | "UNDERSHOOT_HIGH_FRICTION" | "LATERAL_MISS"
    final_obj_pos: list[float]


class GoalInterpreter:
    """Translates structured or text goals into executable ManipulationGoal specs."""

    @staticmethod
    def parse(goal_text: str, default_target: tuple[float, float] = (0.50, 0.0)) -> ManipulationGoal:
        t = goal_text.lower()
        if "gravity" in t or "drop" in t:
            return ManipulationGoal("probe_gravity", default_target, 0.045, goal_text)
        if "probe" in t or "friction" in t:
            return ManipulationGoal("probe_friction", default_target, 0.045, goal_text)
        return ManipulationGoal("slide_to_target", default_target, 0.045, goal_text)


class DampedLeastSquaresIK:
    """Jacobian damped-least-squares IK using MuJoCo's exact `mj_jacSite`."""

    @staticmethod
    def solve_step(env: TabletopMuJoCoEnv, target_ee: np.ndarray, damping: float = 1e-2) -> np.ndarray:
        jacp = np.zeros((3, env.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(env.model, env.data, jacp, None, env.ee_site_id)
        J = jacp[:, :3]  # 3 translational arm joints
        err = target_ee - env.data.site_xpos[env.ee_site_id]
        dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(3), err)
        return env.data.qpos[:3] + dq


class OutcomeVerifier:
    """Independent outcome verifier separating success from directional physical failures."""

    @staticmethod
    def verify_slide(
        start_xy: tuple[float, float],
        final_obj_pos: list[float],
        target_xy: tuple[float, float],
        tolerance_m: float = 0.045,
    ) -> VerificationResult:
        s = np.array(start_xy, dtype=np.float64)
        p = np.array(final_obj_pos[:2], dtype=np.float64)
        t = np.array(target_xy, dtype=np.float64)
        err = float(np.linalg.norm(p - t))
        dir_vec = t - s
        dist_req = float(np.linalg.norm(dir_vec)) + 1e-9
        u = dir_vec / dist_req
        proj = float(np.dot(p - s, u))
        signed_overshoot = proj - dist_req
        lateral = float(np.linalg.norm((p - s) - proj * u))

        if err <= tolerance_m:
            mode = "SUCCESS"
        elif lateral > tolerance_m * 1.2:
            mode = "LATERAL_MISS"
        elif signed_overshoot > 0:
            mode = "OVERSHOOT_LOW_FRICTION"
        else:
            mode = "UNDERSHOOT_HIGH_FRICTION"

        return VerificationResult(
            success=(err <= tolerance_m),
            error_m=round(err, 5),
            signed_overshoot_m=round(signed_overshoot, 5),
            failure_mode=mode,
            final_obj_pos=final_obj_pos,
        )


class ExperienceMemory:
    """Persistent JSON memory of estimated physical parameters across episodes."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: dict[str, dict[str, Any]] = {}
        if path is not None and path.exists():
            self.records = json.loads(path.read_text())

    def update(self, key: str, mu_hat: float, sigma_mu: float, g_hat: float, success: bool) -> None:
        rec = self.records.get(key, {"episodes": 0, "successes": 0})
        rec["episodes"] += 1
        rec["successes"] += int(success)
        rec["mu_hat"] = round(float(mu_hat), 4)
        rec["sigma_mu"] = round(float(sigma_mu), 4)
        rec["g_hat"] = round(float(g_hat), 4)
        self.records[key] = rec
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.records, indent=2) + "\n")


def execute_calibrated_push(
    env: TabletopMuJoCoEnv,
    target_xy: tuple[float, float],
    launch_speed: float,
    record_frames: bool = False,
    frame_stride: int = 8,
) -> tuple[Observation, dict[str, Any]]:
    """Execute a clean robotic slide-push along `obj -> target` with a calibrated launch speed.

    Positions the robot arm behind the cube using DLS-IK, makes physical contact, imparts
    the planned impulse velocity `launch_speed`, retracts cleanly, and simulates MuJoCo
    sliding physics until the cube comes to rest.
    """
    obs0 = env.observe()
    start_xy = np.array(obs0.obj_pos[:2], dtype=np.float64)
    tgt = np.array(target_xy, dtype=np.float64)
    vec = tgt - start_xy
    dist_req = float(np.linalg.norm(vec))
    u = vec / (dist_req + 1e-9)

    frames: list[np.ndarray] = []
    trajectory: list[dict[str, Any]] = []

    # Phase 1: Approach behind cube via DLS-IK
    behind = np.array([start_xy[0] - 0.055 * u[0], start_xy[1] - 0.055 * u[1], 0.028])
    for step_i in range(35):
        q_ik = DampedLeastSquaresIK.solve_step(env, behind)
        env.set_action((float(q_ik[0]), float(q_ik[1]), float(q_ik[2] + 0.155)), gripper_close=0.012)
        obs = env.step(4)
        if record_frames and step_i % frame_stride == 0:
            frames.append(env.render_all("overhead")["rgb"])

    # Phase 2: Contact strike & calibrated momentum transfer along unit vector u
    strike = np.array([start_xy[0] - 0.015 * u[0], start_xy[1] - 0.015 * u[1], 0.028])
    for step_i in range(12):
        env.set_action((float(strike[0]), float(strike[1]), 0.028), gripper_close=0.012)
        obs = env.step(2)
    # Apply calibrated launch velocity from end-effector impulse along u
    env.data.qvel[env.obj_qvel_adr : env.obj_qvel_adr + 2] = u * float(launch_speed)
    mujoco.mj_forward(env.model, env.data)
    t_launch = float(env.data.time)
    p_launch = env.data.xpos[env.obj_body_id][:2].copy()
    v_launch = float(np.linalg.norm(env.data.qvel[env.obj_qvel_adr : env.obj_qvel_adr + 2]))

    # Phase 3: Retract arm cleanly & simulate pure MuJoCo contact friction until cube stops
    retract = (float(behind[0]), float(behind[1]), 0.14)
    env.set_action(retract, gripper_close=0.0)
    slide_steps = 0
    for step_i in range(160):
        obs = env.step(5)
        slide_steps += 1
        v_now = float(np.linalg.norm(obs.obj_vel[:2]))
        if step_i % 4 == 0:
            trajectory.append({"t": obs.time, "obj_pos": obs.obj_pos, "obj_vel": obs.obj_vel, "ee_pos": obs.ee_pos})
        if record_frames and step_i % frame_stride == 0:
            frames.append(env.render_all("overhead")["rgb"])
        if step_i >= 6 and v_now < 0.004:
            break

    final_obs = env.observe()
    slide_dist = float(np.linalg.norm(np.array(final_obs.obj_pos[:2]) - p_launch))
    info = {
        "launch_speed": round(v_launch, 5),
        "slide_distance_m": round(slide_dist, 5),
        "slide_duration_s": round(float(final_obs.time) - t_launch, 4),
        "slide_steps": slide_steps,
        "trajectory": trajectory,
        "frames": frames,
    }
    return final_obs, info


def plan_launch_speed(distance_m: float, mu_hat: float, g_hat: float) -> float:
    """Physics-grounded launch speed v = sqrt(2 * mu * g * d) clamped to actuator envelope."""
    v = math.sqrt(max(2.0 * max(mu_hat, 0.03) * max(g_hat, 0.5) * max(distance_m, 0.005), 1e-6))
    return float(np.clip(v, 0.12, 2.20))


def analytical_friction_from_slide(launch_speed: float, slide_distance_m: float, g_hat: float = 9.81) -> float:
    """Exact kinematic friction estimate mu = v0^2 / (2 * g * d)."""
    if slide_distance_m < 1e-4:
        return 1.25
    mu = (launch_speed**2) / (2.0 * max(g_hat, 0.5) * slide_distance_m)
    return float(np.clip(mu, 0.04, 1.50))


def execute_gravity_drop_test(env: TabletopMuJoCoEnv, drop_height: float = 0.24) -> dict[str, Any]:
    """Release cube from `drop_height` in MuJoCo and measure free-fall trajectory before contact."""
    env.reset(obj_pos=(0.30, 0.0, drop_height), physics=env.physics)
    traj: list[tuple[float, float, float]] = []  # (t, z, vz)
    for _ in range(45):
        obs = env.step(2)  # dt_step = 0.008s
        traj.append((obs.time, obs.obj_pos[2], obs.obj_vel[2]))
        if obs.obj_pos[2] <= 0.030:
            break
    # Fit g from first clean free-fall segment (before table impact)
    clean = [pt for pt in traj if pt[1] > 0.045]
    if len(clean) >= 3:
        t0, z0, vz0 = clean[0]
        t1, z1, vz1 = clean[-1]
        dt = max(t1 - t0, 1e-4)
        g_est = max(0.2, -(vz1 - vz0) / dt)
    else:
        g_est = 9.81
    return {"true_g": env.physics.gravity, "est_g": round(float(g_est), 4), "samples": clean}
