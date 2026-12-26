"""Atomic Physical Intelligence Experiments (Section 4: Gravity, Friction & JEPA Ablations).

Runs controlled MuJoCo experiments for:
1. Gravity identification & OOD generalization (g in [1.62, 3.71, 6.5, 9.81, 14.5] -> OOD [2.2, 12.0]).
2. Friction identification & OOD generalization (mu in [0.08, 0.20, 0.40, 0.70, 1.10] -> OOD [0.12, 0.90]).
3. Mechanism comparison across 1, 2, 5, 10, 50, 100 episodes:
   - AnalyticalSysID (supplied physical prior)
   - MLP_Predictor (direct state-action regression)
   - Recurrent_GRU_Predictor (online hidden-parameter inference from history)
   - JEPA_WorldModel (decomposed into Encoder, Action-Conditioned Predictor, SIGReg/Isotropic
     Gaussian Regularizer [LeWorldModel], and Multi-step Semigroup Rollout [Semigroup-JEPA])
4. Exploration comparison for friction identification:
   - Random vs. Scripted vs. Information-Directed Active Probing (ASID / Fisher sensitivity).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from twlab.robotics.modular_agent import (
    analytical_friction_from_slide,
    execute_calibrated_push,
    execute_gravity_drop_test,
)
from twlab.robotics.mujoco_env import PhysicsParams, TabletopMuJoCoEnv


# ---------------------------------------------------------------------------
# Neural Models: MLP, Recurrent GRU, and Decomposed JEPA (with Ablations)
# ---------------------------------------------------------------------------

class MLPDynamics(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RecurrentHistoryPredictor(nn.Module):
    """Infers latent physics implicitly from a sequence of (state, action) transitions."""

    def __init__(self, step_dim: int, out_dim: int, hidden: int = 48) -> None:
        super().__init__()
        self.gru = nn.GRU(step_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(seq)
        return self.head(out[:, -1, :])


class DecomposedJEPA(nn.Module):
    """Decomposed JEPA World Model supporting controlled ablations:
    - encoder: maps state -> latent z (dim d_z)
    - predictor: predicts next latent z' from (z, action/context)
    - readout: lightweight linear probe from latent z -> physical observable (slide distance / next z)
    - reg_weight: SIGReg-style isotropic Gaussian covariance + variance regularization (LeWorldModel)
    - use_action_cond: whether predictor receives action/control conditioning
    """

    def __init__(self, state_dim: int, act_dim: int, d_z: int = 24, use_action_cond: bool = True) -> None:
        super().__init__()
        self.use_action_cond = use_action_cond
        self.d_z = d_z
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.SiLU(),
            nn.Linear(64, d_z),
        )
        p_in = d_z + (act_dim if use_action_cond else 0)
        self.predictor = nn.Sequential(
            nn.Linear(p_in, 64),
            nn.SiLU(),
            nn.Linear(64, d_z),
        )
        self.readout = nn.Linear(d_z, state_dim)

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return self.encoder(s)

    def predict_next_latent(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([z, a], dim=-1) if self.use_action_cond else z
        return z + self.predictor(inp)

    @staticmethod
    def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
        """Isotropic Gaussian regularization (LeWorldModel / VICReg covariance+variance)."""
        if z.shape[0] < 4:
            return torch.tensor(0.0, device=z.device)
        z_c = z - z.mean(dim=0, keepdim=True)
        cov = (z_c.T @ z_c) / max(z.shape[0] - 1, 1)
        eye = torch.eye(z.shape[1], device=z.device)
        return F.mse_loss(cov, eye) + 0.1 * (z.mean(dim=0) ** 2).mean()


def _param_count(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


# ---------------------------------------------------------------------------
# Dataset Generators (Real MuJoCo Physics)
# ---------------------------------------------------------------------------

def collect_friction_episodes(
    mus: list[float], episodes_per_mu: int, seed: int = 42
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    env = TabletopMuJoCoEnv()
    rows: list[dict[str, float]] = []
    for mu in mus:
        for _ in range(episodes_per_mu):
            v0 = float(rng.uniform(0.25, 1.35))
            env.reset(obj_pos=(0.14, 0.0, 0.025), physics=PhysicsParams(gravity=9.81, friction=mu, mass=0.25))
            _, info = execute_calibrated_push(env, target_xy=(0.68, 0.0), launch_speed=v0)
            # Extract 3-step trajectory prefix for recurrent/JEPA rollout
            traj = info["trajectory"]
            x1 = traj[1]["obj_pos"][0] - 0.14 if len(traj) > 1 else info["slide_distance_m"]
            v1 = traj[1]["obj_vel"][0] if len(traj) > 1 else 0.0
            x2 = traj[2]["obj_pos"][0] - 0.14 if len(traj) > 2 else info["slide_distance_m"]
            v2 = traj[2]["obj_vel"][0] if len(traj) > 2 else 0.0
            rows.append(
                {
                    "mu": float(mu),
                    "g": 9.81,
                    "v0": float(info["launch_speed"]),
                    "x1": float(x1),
                    "v1": float(v1),
                    "x2": float(x2),
                    "v2": float(v2),
                    "d_final": float(info["slide_distance_m"]),
                    "dur": float(info["slide_duration_s"]),
                }
            )
    env.close()
    return rows


def collect_gravity_episodes(
    gs: list[float], episodes_per_g: int, seed: int = 42
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    env = TabletopMuJoCoEnv()
    rows: list[dict[str, float]] = []
    for g in gs:
        for _ in range(episodes_per_g):
            h0 = float(rng.uniform(0.18, 0.34))
            env.set_physics(PhysicsParams(gravity=g, friction=0.40, mass=0.25))
            res = execute_gravity_drop_test(env, drop_height=h0)
            s = res["samples"]
            if len(s) < 4:
                continue
            rows.append(
                {
                    "g": float(g),
                    "z0": float(s[0][1]),
                    "vz0": float(s[0][2]),
                    "z1": float(s[1][1]),
                    "vz1": float(s[1][2]),
                    "z2": float(s[2][1]),
                    "vz2": float(s[2][2]),
                    "z3": float(s[3][1]),
                    "vz3": float(s[3][2]),
                    "est_g": float(res["est_g"]),
                }
            )
    env.close()
    return rows


# ---------------------------------------------------------------------------
# Controlled Training & Evaluation (1, 2, 5, 10, 50, 100 Episodes + Ablations)
# ---------------------------------------------------------------------------

def _eval_friction_models(
    train_rows: list[dict[str, float]],
    ood_rows: list[dict[str, float]],
    n_episodes: int,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_rows), size=min(n_episodes, len(train_rows)), replace=False)
    sub = [train_rows[int(i)] for i in idx]

    # Features: observed initial push + 1st probe step (v0, x1, v1) -> predict final slide distance d_final
    X_tr = torch.tensor([[r["v0"], r["x1"], r["v1"]] for r in sub], dtype=torch.float32)
    y_tr = torch.tensor([[r["d_final"]] for r in sub], dtype=torch.float32)
    X_te = torch.tensor([[r["v0"], r["x1"], r["v1"]] for r in ood_rows], dtype=torch.float32)
    y_te = torch.tensor([[r["d_final"]] for r in ood_rows], dtype=torch.float32)

    # 1. Analytical SysID (supplied physics prior: estimate mu from step-1 deceleration, predict v0^2/(2*mu*g))
    ana_preds = []
    for r in ood_rows:
        # Step-1 deceleration over 20 substeps (4*5*0.004 = 0.08s) -> mu_hat = (v0 - v1)/(g * dt)
        dt = 0.08
        mu_est = max(0.05, min(1.5, (r["v0"] - r["v1"]) / (9.81 * dt)))
        d_pred = min(0.55, (r["v0"] ** 2) / (2.0 * mu_est * 9.81))
        ana_preds.append(d_pred)
    ana_mae = float(np.mean(np.abs(np.array(ana_preds) - y_te.numpy().ravel())))

    # 2. MLP Predictor
    mlp = MLPDynamics(3, 1, hidden=48)
    opt = torch.optim.AdamW(mlp.parameters(), lr=8e-3, weight_decay=1e-3)
    for _ in range(180):
        opt.zero_grad()
        loss = F.mse_loss(mlp(X_tr), y_tr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        mlp_mae = float(F.l1_loss(mlp(X_te), y_te).item())

    # 3. Recurrent GRU Predictor over 2-step sequence [(0, v0), (x1, v1)]
    seq_tr = torch.tensor([[[0.0, r["v0"]], [r["x1"], r["v1"]]] for r in sub], dtype=torch.float32)
    seq_te = torch.tensor([[[0.0, r["v0"]], [r["x1"], r["v1"]]] for r in ood_rows], dtype=torch.float32)
    gru = RecurrentHistoryPredictor(2, 1, hidden=32)
    opt_g = torch.optim.AdamW(gru.parameters(), lr=8e-3, weight_decay=1e-3)
    for _ in range(180):
        opt_g.zero_grad()
        loss = F.mse_loss(gru(seq_tr), y_tr)
        loss.backward()
        opt_g.step()
    with torch.no_grad():
        gru_mae = float(F.l1_loss(gru(seq_te), y_te).item())

    # 4. JEPA World Model (full: Encoder + Action-Cond Predictor + SIGReg + 2-step Semigroup Rollout)
    # State s_t = [x_t, v_t]; action/context a = [v0, v0 - v1 (friction cue)]
    def _train_jepa(reg_w: float, multi_step: bool, action_cond: bool) -> float:
        torch.manual_seed(seed)
        jepa = DecomposedJEPA(state_dim=2, act_dim=2, d_z=16, use_action_cond=action_cond)
        opt_j = torch.optim.AdamW(jepa.parameters(), lr=8e-3, weight_decay=1e-3)
        s0_tr = torch.tensor([[0.0, r["v0"]] for r in sub], dtype=torch.float32)
        s1_tr = torch.tensor([[r["x1"], r["v1"]] for r in sub], dtype=torch.float32)
        s2_tr = torch.tensor([[r["d_final"], 0.0] for r in sub], dtype=torch.float32)
        a_tr = torch.tensor([[r["v0"], max(0.0, r["v0"] - r["v1"])] for r in sub], dtype=torch.float32)

        s0_te = torch.tensor([[0.0, r["v0"]] for r in ood_rows], dtype=torch.float32)
        a_te = torch.tensor([[r["v0"], max(0.0, r["v0"] - r["v1"])] for r in ood_rows], dtype=torch.float32)

        for _ in range(200):
            opt_j.zero_grad()
            z0 = jepa.encode(s0_tr)
            z1_true = jepa.encode(s1_tr)
            z2_true = jepa.encode(s2_tr)
            z1_pred = jepa.predict_next_latent(z0, a_tr)
            z2_pred = jepa.predict_next_latent(z1_pred, a_tr) if multi_step else jepa.predict_next_latent(z1_true.detach(), a_tr)
            loss = F.mse_loss(z1_pred, z1_true.detach()) + F.mse_loss(z2_pred, z2_true.detach())
            loss = loss + F.mse_loss(jepa.readout(z2_pred)[:, :1], y_tr)
            if reg_w > 0:
                loss = loss + reg_w * jepa.sigreg_loss(torch.cat([z0, z1_true, z2_true], dim=0))
            loss.backward()
            opt_j.step()
        with torch.no_grad():
            z0e = jepa.encode(s0_te)
            z1e = jepa.predict_next_latent(z0e, a_te)
            z2e = jepa.predict_next_latent(z1e, a_te)
            pred_d = jepa.readout(z2e)[:, :1]
            return float(F.l1_loss(pred_d, y_te).item())

    jepa_full_mae = _eval_val = _train_jepa(reg_w=0.15, multi_step=True, action_cond=True)
    result = {
        "episodes": n_episodes,
        "ood_mae_m": {
            "AnalyticalSysID": round(ana_mae, 4),
            "MLP_Predictor": round(mlp_mae, 4),
            "Recurrent_GRU": round(gru_mae, 4),
            "JEPA_Full_Semigroup_SIGReg": round(jepa_full_mae, 4),
        },
        "params": {
            "AnalyticalSysID": 0,
            "MLP_Predictor": _param_count(mlp),
            "Recurrent_GRU": _param_count(gru),
            "JEPA_Full": _param_count(DecomposedJEPA(2, 2, 16, True)),
        },
    }
    if n_episodes == 50:
        result["jepa_ablations_ood_mae_m"] = {
            "full_semigroup_sigreg": round(jepa_full_mae, 4),
            "no_sigreg": round(_train_jepa(reg_w=0.0, multi_step=True, action_cond=True), 4),
            "no_multistep_semigroup": round(_train_jepa(reg_w=0.15, multi_step=False, action_cond=True), 4),
            "no_action_conditioning": round(_train_jepa(reg_w=0.15, multi_step=True, action_cond=False), 4),
        }
    return result


def run_exploration_comparison(seed: int = 42) -> dict[str, Any]:
    """Compare Random vs. Scripted vs. Information-Directed (ASID) probing for unknown friction."""
    rng = np.random.default_rng(seed)
    env = TabletopMuJoCoEnv()
    test_mus = [0.08, 0.15, 0.35, 0.70, 1.05]
    strategies = ["random_probe", "scripted_fixed_probe", "info_directed_asid"]
    out: dict[str, Any] = {}

    for strat in strategies:
        errs_1: list[float] = []
        errs_2: list[float] = []
        for mu_true in test_mus:
            estimates: list[float] = []
            for probe_i in range(2):
                env.reset(obj_pos=(0.14, 0.0, 0.025), physics=PhysicsParams(gravity=9.81, friction=mu_true, mass=0.25))
                if strat == "random_probe":
                    v_probe = float(rng.uniform(0.10, 1.80))
                elif strat == "scripted_fixed_probe":
                    v_probe = 0.65
                else:
                    # ASID / Fisher-information active probing:
                    # First probe at safe mid-range v=0.80; second probe adapts to put slide distance
                    # squarely at 0.25m (maximizing SNR without hitting workspace bounds).
                    if probe_i == 0:
                        v_probe = 0.80
                    else:
                        mu_prev = estimates[-1]
                        v_probe = float(np.clip(math.sqrt(2.0 * mu_prev * 9.81 * 0.25), 0.22, 1.50))
                _, info = execute_calibrated_push(env, target_xy=(0.68, 0.0), launch_speed=v_probe)
                mu_hat = analytical_friction_from_slide(info["launch_speed"], info["slide_distance_m"], g_hat=9.81)
                estimates.append(mu_hat)
            errs_1.append(abs(estimates[0] - mu_true))
            errs_2.append(abs(float(np.mean(estimates)) - mu_true))
        out[strat] = {
            "mae_after_1_probe": round(float(np.mean(errs_1)), 4),
            "mae_after_2_probes": round(float(np.mean(errs_2)), 4),
        }
    env.close()
    return out


def run_atomic_physical_experiments(
    out_dir: Path = Path("runs/cyberwave_physical_learning"), seed: int = 42
) -> dict[str, Any]:
    """Run controlled Gravity & Friction experiments across 1..100 episodes + JEPA ablations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Gravity benchmark (ID: Moon/Mars/Earth/Super-Earth -> OOD: 2.2, 12.0 m/s^2)
    g_train = collect_gravity_episodes([1.62, 3.71, 6.5, 9.81, 14.5], episodes_per_g=20, seed=seed)
    g_ood = collect_gravity_episodes([2.20, 12.0], episodes_per_g=10, seed=seed + 100)
    ana_g_mae = float(np.mean([abs(r["est_g"] - r["g"]) for r in g_ood]))

    # Train MLP vs JEPA on gravity next-step z3 prediction
    torch.manual_seed(seed)
    Xg_tr = torch.tensor([[r["z0"], r["vz0"], r["z1"], r["vz1"]] for r in g_train], dtype=torch.float32)
    yg_tr = torch.tensor([[r["z3"], r["vz3"]] for r in g_train], dtype=torch.float32)
    Xg_te = torch.tensor([[r["z0"], r["vz0"], r["z1"], r["vz1"]] for r in g_ood], dtype=torch.float32)
    yg_te = torch.tensor([[r["z3"], r["vz3"]] for r in g_ood], dtype=torch.float32)
    g_mlp = MLPDynamics(4, 2, hidden=48)
    opt = torch.optim.AdamW(g_mlp.parameters(), lr=8e-3)
    for _ in range(200):
        opt.zero_grad()
        F.mse_loss(g_mlp(Xg_tr), yg_tr).backward()
        opt.step()
    with torch.no_grad():
        g_mlp_z_mae = float(F.l1_loss(g_mlp(Xg_te)[:, :1], yg_te[:, :1]).item())
    # Analytical z3 from estimated g
    ana_z3_errs = []
    for r in g_ood:
        dt = 0.016  # 2 steps after s1
        z3_hat = r["z1"] + r["vz1"] * dt - 0.5 * r["est_g"] * (dt**2)
        ana_z3_errs.append(abs(z3_hat - r["z3"]))
    g_ana_z_mae = float(np.mean(ana_z3_errs))

    # 2. Friction learning curve (1, 2, 5, 10, 50, 100 episodes) + JEPA ablations
    f_train = collect_friction_episodes([0.08, 0.20, 0.40, 0.70, 1.10], episodes_per_mu=20, seed=seed)
    f_ood = collect_friction_episodes([0.12, 0.90], episodes_per_mu=12, seed=seed + 200)
    friction_curve = [
        _eval_friction_models(f_train, f_ood, n_ep, seed=seed)
        for n_ep in [1, 2, 5, 10, 50, 100]
    ]

    # 3. Exploration strategy comparison
    exploration = run_exploration_comparison(seed=seed)

    report = {
        "experiment": "TWL_Cyberwave_Atomic_Physical_Intelligence",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gravity_ood": {
            "ood_gravities": [2.2, 12.0],
            "analytical_g_mae_ms2": round(ana_g_mae, 4),
            "analytical_z3_mae_m": round(g_ana_z_mae, 5),
            "mlp_z3_mae_m": round(g_mlp_z_mae, 5),
        },
        "friction_ood_learning_curve": friction_curve,
        "friction_exploration_comparison": exploration,
    }
    (out_dir / "PHYSICAL_LEARNING_RESULTS.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
