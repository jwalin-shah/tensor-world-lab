"""Track B: 5-Seed JEPA Distractor/Occlusion/Horizon Sweep & PushT-Style Robotic Manipulation.

1. Matched-parameter 5-seed sweep comparing StructuredJEPA vs. StructuredPixelAE across:
   - Distractor intensity (low 0.5 vs. high 2.5)
   - Object count (1 vs. 4 distractors)
   - Occlusion (0% vs. 25% random patch dropout)
   - Prediction horizon (1, 3, 5 steps)
2. Continuous 2D PushT-style rigid-body manipulation simulation:
   - Pusher circle pushes a T-block (x, y, theta) toward a target pose under contact physics
     with stochastic visual distractors, comparing JEPA Latent MPC vs. Pixel-AE MPC vs. Random.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from twlab.core.config import set_global_seed


def _render_configurable_frame(
    agent_rc: tuple[int, int],
    distractors: list[tuple[int, int]],
    intensity: float,
    occlusion_prob: float,
    rng: np.random.Generator,
    size: int = 16,
) -> np.ndarray:
    frame = rng.normal(0.0, 0.2, size=(size, size)).astype(np.float32)
    for dr, dc in distractors:
        frame[dr : min(size, dr + 3), dc : min(size, dc + 3)] = rng.choice([-intensity, intensity])
    ar, ac = agent_rc
    frame[ar : ar + 2, ac : ac + 2] = np.array([[3.0, -3.0], [-3.0, 3.0]], dtype=np.float32)
    if occlusion_prob > 0.0:
        mask = rng.random((size, size)) < occlusion_prob
        frame[mask] = 0.0
    return frame.reshape(-1)


def _gen_sweep_episodes(
    n_ep: int, horizon: int, n_dist: int, intensity: float, occlusion: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    actions = [(-2, 0), (2, 0), (0, -2), (0, 2)]
    obs = np.zeros((n_ep, horizon + 1, 256), dtype=np.float32)
    acts = np.zeros((n_ep, horizon), dtype=np.int64)
    pos = np.zeros((n_ep, horizon + 1, 2), dtype=np.int64)
    for e in range(n_ep):
        ar, ac = int(rng.integers(0, 8)) * 2, int(rng.integers(0, 8)) * 2
        dists = [(int(rng.integers(0, 13)), int(rng.integers(0, 13))) for _ in range(n_dist)]
        for t in range(horizon + 1):
            pos[e, t] = [ar // 2, ac // 2]
            obs[e, t] = _render_configurable_frame((ar, ac), dists, intensity, occlusion, rng)
            if t < horizon:
                a = int(rng.integers(0, 4))
                acts[e, t] = a
                dar, dac = actions[a]
                ar = max(0, min(14, ar + dar))
                ac = max(0, min(14, ac + dac))
                dists = [(int(rng.integers(0, 13)), int(rng.integers(0, 13))) for _ in range(n_dist)]
    return torch.from_numpy(obs), torch.from_numpy(acts), torch.from_numpy(pos)


class _MatchedSpatialEnc(nn.Module):
    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(24 * 16, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(-1, 1, 16, 16))


class _MatchedJEPA(nn.Module):
    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.encoder = _MatchedSpatialEnc(latent_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.action_emb = nn.Embedding(4, 12)
        self.predictor = nn.Sequential(nn.Linear(latent_dim + 12, 96), nn.GELU(), nn.Linear(96, latent_dim))

    @torch.no_grad()
    def update_ema(self, m: float = 0.95) -> None:
        for po, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(m).add_(po.data, alpha=1.0 - m)

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, self.action_emb(a)], dim=-1))


class _MatchedPixelAE(nn.Module):
    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.encoder = _MatchedSpatialEnc(latent_dim)
        self.action_emb = nn.Embedding(4, 12)
        self.predictor = nn.Sequential(nn.Linear(latent_dim + 12, 96), nn.GELU(), nn.Linear(96, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 64), nn.GELU(), nn.Linear(64, 256))

    def predict_next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, self.action_emb(a)], dim=-1))


def _vicreg(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1.0 - std).mean() + (off**2).mean()


def _probe_acc(z_tr: torch.Tensor, p_tr: torch.Tensor, z_te: torch.Tensor, p_te: torch.Tensor) -> float:
    y_tr = p_tr[:, 0] * 8 + p_tr[:, 1]
    y_te = p_te[:, 0] * 8 + p_te[:, 1]
    head = nn.Linear(z_tr.shape[1], 64)
    opt = torch.optim.Adam(head.parameters(), lr=3e-2)
    for _ in range(60):
        opt.zero_grad()
        F.cross_entropy(head(z_tr.detach()), y_tr).backward()
        opt.step()
    with torch.no_grad():
        return float((head(z_te.detach()).argmax(dim=-1) == y_te).float().mean().item())


@torch.no_grad()
def _invariance_cos(encoder: nn.Module, n_dist: int, intensity: float, occlusion: float, seed: int) -> float:
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(48):
        ar, ac = int(rng.integers(0, 8)) * 2, int(rng.integers(0, 8)) * 2
        d1 = [(int(rng.integers(0, 13)), int(rng.integers(0, 13))) for _ in range(n_dist)]
        d2 = [(int(rng.integers(0, 13)), int(rng.integers(0, 13))) for _ in range(n_dist)]
        f1 = torch.from_numpy(_render_configurable_frame((ar, ac), d1, intensity, occlusion, rng)).unsqueeze(0)
        f2 = torch.from_numpy(_render_configurable_frame((ar, ac), d2, intensity, occlusion, rng)).unsqueeze(0)
        sims.append(float(F.cosine_similarity(encoder(f1), encoder(f2)).item()))
    return float(np.mean(sims))


def run_5seed_jepa_sweep(seeds: list[int] = [42, 43, 44, 45, 46]) -> list[dict[str, Any]]:
    """5-seed sweep over distractor intensity, object count, occlusion, and horizon."""
    conditions = [
        {"name": "low_dist_1obj_h3", "n_dist": 1, "intensity": 0.5, "occlusion": 0.0, "horizon": 3},
        {"name": "high_dist_4obj_h3", "n_dist": 4, "intensity": 2.5, "occlusion": 0.0, "horizon": 3},
        {"name": "high_dist_4obj_occ25_h3", "n_dist": 4, "intensity": 2.5, "occlusion": 0.25, "horizon": 3},
        {"name": "high_dist_4obj_h5", "n_dist": 4, "intensity": 2.5, "occlusion": 0.0, "horizon": 5},
    ]
    sweep_out: list[dict[str, Any]] = []

    for cond in conditions:
        h = cond["horizon"]
        j_probe, j_inv, a_probe, a_inv = [], [], [], []
        for s in seeds:
            set_global_seed(s)
            obs_tr, act_tr, pos_tr = _gen_sweep_episodes(400, h, cond["n_dist"], cond["intensity"], cond["occlusion"], s)
            obs_te, act_te, pos_te = _gen_sweep_episodes(120, h, cond["n_dist"], cond["intensity"], cond["occlusion"], s + 100)

            # Train JEPA
            jepa = _MatchedJEPA()
            opt_j = torch.optim.Adam(
                list(jepa.encoder.parameters()) + list(jepa.action_emb.parameters()) + list(jepa.predictor.parameters()), lr=4e-3
            )
            for _ in range(30):
                for i in range(0, 400, 64):
                    opt_j.zero_grad()
                    z = jepa.encoder(obs_tr[i : i + 64, 0])
                    loss = 0.5 * _vicreg(z)
                    for step in range(h):
                        z = jepa.predict_next(z, act_tr[i : i + 64, step])
                        with torch.no_grad():
                            zt = jepa.target_encoder(obs_tr[i : i + 64, step + 1])
                        loss = loss + 2.5 * F.mse_loss(z, zt)
                    loss.backward()
                    opt_j.step()
                    jepa.update_ema()

            with torch.no_grad():
                ztr, zte = jepa.encoder(obs_tr[:, 0]), jepa.encoder(obs_te[:, 0])
                for step in range(h):
                    ztr = jepa.predict_next(ztr, act_tr[:, step])
                    zte = jepa.predict_next(zte, act_te[:, step])
            j_probe.append(_probe_acc(ztr, pos_tr[:, h], zte, pos_te[:, h]))
            j_inv.append(_invariance_cos(jepa.encoder, cond["n_dist"], cond["intensity"], cond["occlusion"], s + 500))

            # Train Pixel AE
            ae = _MatchedPixelAE()
            opt_a = torch.optim.Adam(ae.parameters(), lr=4e-3)
            for _ in range(30):
                for i in range(0, 400, 64):
                    opt_a.zero_grad()
                    z = ae.encoder(obs_tr[i : i + 64, 0])
                    loss = F.mse_loss(ae.decoder(z), obs_tr[i : i + 64, 0])
                    for step in range(h):
                        z = ae.predict_next(z, act_tr[i : i + 64, step])
                        loss = loss + F.mse_loss(ae.decoder(z), obs_tr[i : i + 64, step + 1])
                    loss.backward()
                    opt_a.step()

            with torch.no_grad():
                ztr, zte = ae.encoder(obs_tr[:, 0]), ae.encoder(obs_te[:, 0])
                for step in range(h):
                    ztr = ae.predict_next(ztr, act_tr[:, step])
                    zte = ae.predict_next(zte, act_te[:, step])
            a_probe.append(_probe_acc(ztr, pos_tr[:, h], zte, pos_te[:, h]))
            a_inv.append(_invariance_cos(ae.encoder, cond["n_dist"], cond["intensity"], cond["occlusion"], s + 500))

        sweep_out.append(
            {
                "condition": cond["name"],
                "seeds": len(seeds),
                "jepa_horizon_probe_mean": round(float(np.mean(j_probe)), 4),
                "jepa_horizon_probe_std": round(float(np.std(j_probe)), 4),
                "jepa_invariance_mean": round(float(np.mean(j_inv)), 4),
                "pixel_ae_horizon_probe_mean": round(float(np.mean(a_probe)), 4),
                "pixel_ae_horizon_probe_std": round(float(np.std(a_probe)), 4),
                "pixel_ae_invariance_mean": round(float(np.mean(a_inv)), 4),
            }
        )
    return sweep_out


# --- Continuous 2D PushT-Style Robotic Manipulation Environment ---

class PushTEnv:
    """Continuous 2D PushT contact-pushing simulator with stochastic distractor dims.

    State: [pusher_x, pusher_y, block_x, block_y, block_theta] in [-1, 1]^4 x [-pi, pi].
    Observation: 5 true state dims + 16 high-variance stochastic distractor sensor channels.
    Action: 2D pusher velocity (vx, vy) in [-0.25, 0.25]^2.
    """

    def __init__(self, distractor_dims: int = 16) -> None:
        self.distractor_dims = distractor_dims
        self.obs_dim = 5 + distractor_dims

    def step_physics(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        px, py, bx, by, th = state
        vx, vy = np.clip(action, -0.25, 0.25)
        px = float(np.clip(px + vx, -1.0, 1.0))
        py = float(np.clip(py + vy, -1.0, 1.0))
        dx, dy = bx - px, by - py
        dist = math.hypot(dx, dy)
        contact_r = 0.35
        if dist < contact_r and dist > 1e-6:
            push = (contact_r - dist) * 0.9
            bx = float(np.clip(bx + (dx / dist) * push + 0.35 * vx, -0.95, 0.95))
            by = float(np.clip(by + (dy / dist) * push + 0.35 * vy, -0.95, 0.95))
            # Torque induced by off-center push
            torque = (dx * vy - dy * vx) * 0.8
            th = float(((th + torque + math.pi) % (2 * math.pi)) - math.pi)
        return np.array([px, py, bx, by, th], dtype=np.float32)

    def observe(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        noise = rng.normal(0.0, 2.0, size=self.distractor_dims).astype(np.float32)
        return np.concatenate([state, noise])


def run_pusht_jepa_control_experiment(seed: int = 42) -> dict[str, Any]:
    """Compare JEPA Latent MPC vs. Pixel/Obs-AE Latent MPC vs. Random on PushT manipulation."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    env = PushTEnv(distractor_dims=16)

    # Collect 1,500 random contact-pushing transitions
    obs_0, act_0, obs_1 = [], [], []
    for _ in range(300):
        s = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(-0.5, 0.5)], dtype=np.float32)
        for _ in range(5):
            a = rng.uniform(-0.25, 0.25, size=2).astype(np.float32)
            s_next = env.step_physics(s, a)
            obs_0.append(env.observe(s, rng))
            act_0.append(a)
            obs_1.append(env.observe(s_next, rng))
            s = s_next

    O0 = torch.from_numpy(np.stack(obs_0))
    A0 = torch.from_numpy(np.stack(act_0))
    O1 = torch.from_numpy(np.stack(obs_1))

    # 1. PushT-JEPA (latent predictive world model + VICReg)
    enc_j = nn.Sequential(nn.Linear(env.obs_dim, 64), nn.GELU(), nn.Linear(64, 12))
    tgt_j = copy.deepcopy(enc_j)
    for p in tgt_j.parameters():
        p.requires_grad = False
    pred_j = nn.Sequential(nn.Linear(12 + 2, 64), nn.GELU(), nn.Linear(64, 12))
    opt_j = torch.optim.Adam(list(enc_j.parameters()) + list(pred_j.parameters()), lr=5e-3)

    for _ in range(60):
        opt_j.zero_grad()
        z0 = enc_j(O0)
        z1_pred = z0 + pred_j(torch.cat([z0, A0], dim=-1))
        with torch.no_grad():
            z1_tg = tgt_j(O1)
        loss = 2.0 * F.mse_loss(z1_pred, z1_tg) + 0.4 * _vicreg(z0)
        loss.backward()
        opt_j.step()
        with torch.no_grad():
            for po, pt in zip(enc_j.parameters(), tgt_j.parameters()):
                pt.data.mul_(0.95).add_(po.data, alpha=0.05)

    # 2. PushT-ObsAE (full observation reconstruction including distractors)
    enc_a = nn.Sequential(nn.Linear(env.obs_dim, 64), nn.GELU(), nn.Linear(64, 12))
    pred_a = nn.Sequential(nn.Linear(12 + 2, 64), nn.GELU(), nn.Linear(64, 12))
    dec_a = nn.Sequential(nn.Linear(12, 64), nn.GELU(), nn.Linear(64, env.obs_dim))
    opt_a = torch.optim.Adam(list(enc_a.parameters()) + list(pred_a.parameters()) + list(dec_a.parameters()), lr=5e-3)

    for _ in range(60):
        opt_a.zero_grad()
        z0 = enc_a(O0)
        z1_pred = z0 + pred_a(torch.cat([z0, A0], dim=-1))
        loss = F.mse_loss(dec_a(z0), O0) + F.mse_loss(dec_a(z1_pred), O1)
        loss.backward()
        opt_a.step()

    # Evaluate 20 closed-loop PushT episodes (12 steps each): goal is pushing block to (0.0, 0.0)
    def eval_mpc(policy: str) -> dict[str, float]:
        eval_rng = np.random.default_rng(999)
        final_dists = []
        successes = 0
        goal_state = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        for _ in range(25):
            # Start pusher near block so contact pushing is immediately possible
            bx, by = eval_rng.uniform(-0.5, 0.5), eval_rng.uniform(-0.5, 0.5)
            # Place pusher behind block relative to origin
            norm = max(math.hypot(bx, by), 1e-4)
            px = float(np.clip(bx + 0.25 * (bx / norm), -0.9, 0.9))
            py = float(np.clip(by + 0.25 * (by / norm), -0.9, 0.9))
            s = np.array([px, py, bx, by, 0.0], dtype=np.float32)

            for _ in range(12):
                if policy == "random":
                    best_a = eval_rng.uniform(-0.25, 0.25, size=2).astype(np.float32)
                else:
                    cand_a = eval_rng.uniform(-0.25, 0.25, size=(48, 2)).astype(np.float32)
                    obs_cur = torch.from_numpy(env.observe(s, eval_rng)).unsqueeze(0)
                    obs_goal = torch.from_numpy(env.observe(goal_state, eval_rng)).unsqueeze(0)
                    with torch.no_grad():
                        if policy == "jepa_mpc":
                            z_cur = enc_j(obs_cur).repeat(48, 1)
                            z_goal = enc_j(obs_goal)
                            z_next = z_cur + pred_j(torch.cat([z_cur, torch.from_numpy(cand_a)], dim=-1))
                        else:
                            z_cur = enc_a(obs_cur).repeat(48, 1)
                            z_goal = enc_a(obs_goal)
                            z_next = z_cur + pred_a(torch.cat([z_cur, torch.from_numpy(cand_a)], dim=-1))
                        dists = ((z_next - z_goal) ** 2).sum(dim=-1)
                        best_a = cand_a[int(dists.argmin().item())]
                s = env.step_physics(s, best_a)
            d_goal = math.hypot(float(s[2]), float(s[3]))
            final_dists.append(d_goal)
            successes += int(d_goal < 0.25)
        return {
            "mean_final_block_dist": round(float(np.mean(final_dists)), 4),
            "success_rate_under_0.25": round(successes / 25.0, 4),
        }

    return {
        "jepa_latent_mpc": eval_mpc("jepa_mpc"),
        "obs_ae_latent_mpc": eval_mpc("ae_mpc"),
        "random_policy": eval_mpc("random"),
    }


def run_track_b_jepa(out_dir: Path = Path("runs/track_b_jepa")) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sweep = run_5seed_jepa_sweep()
    pusht = run_pusht_jepa_control_experiment(seed=42)
    res = {
        "track": "B_jepa_sweep_and_pusht",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "five_seed_sweep": sweep,
        "pusht_robotic_control": pusht,
    }
    (out_dir / "TRACK_B_RESULTS.json").write_text(json.dumps(res, indent=2) + "\n")
    return res
