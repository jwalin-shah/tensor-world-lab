"""WP-016: Minimal Action-Conditioned JEPA vs. Pixel-Reconstruction World Model (WS06, Family 8).

Environment: 6x6 2D gridworld with an agent moving via 4 actions (N, S, E, W)
rendered onto a 6x6 observation grid PLUS high-variance stochastic visual distractors
on non-agent cells.

Hypothesis (H-WS06-1): Predicting in latent space (MiniJEPA with EMA target encoder
and VICReg variance/covariance anti-collapse) yields cleaner latent state probing
and multi-step rollout accuracy than a pixel-reconstruction autoencoder forced to
spend capacity on unpredictable distractor noise.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from twlab.core.config import set_global_seed

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # N, S, W, E


def generate_gridworld_rollouts(
    num_episodes: int = 500,
    horizon: int = 4,
    grid_size: int = 6,
    distractor_scale: float = 0.45,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (obs_seq [E, T+1, G*G], action_seq [E, T], pos_seq [E, T+1, 2])."""
    rng = np.random.default_rng(seed)
    obs = np.zeros((num_episodes, horizon + 1, grid_size * grid_size), dtype=np.float32)
    acts = np.zeros((num_episodes, horizon), dtype=np.int64)
    pos = np.zeros((num_episodes, horizon + 1, 2), dtype=np.int64)

    for e in range(num_episodes):
        r, c = int(rng.integers(0, grid_size)), int(rng.integers(0, grid_size))
        for t in range(horizon + 1):
            pos[e, t] = [r, c]
            frame = rng.uniform(-distractor_scale, distractor_scale, size=(grid_size, grid_size)).astype(np.float32)
            frame[r, c] = 3.0  # agent marker
            obs[e, t] = frame.reshape(-1)
            if t < horizon:
                a = int(rng.integers(0, 4))
                acts[e, t] = a
                dr, dc = ACTIONS[a]
                r = max(0, min(grid_size - 1, r + dr))
                c = max(0, min(grid_size - 1, c + dc))

    return torch.from_numpy(obs), torch.from_numpy(acts), torch.from_numpy(pos)


class MiniJEPA(nn.Module):
    """Action-conditioned JEPA with EMA target encoder and VICReg anti-collapse."""

    def __init__(self, obs_dim: int = 36, latent_dim: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.action_emb = nn.Embedding(4, 8)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 8, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.96) -> None:
        for p_on, p_tg in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tg.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, self.action_emb(action)], dim=-1))

    @staticmethod
    def vicreg_anti_collapse(z: torch.Tensor) -> torch.Tensor:
        # Variance floor + off-diagonal covariance penalty
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        z_c = z - z.mean(dim=0, keepdim=True)
        cov = (z_c.T @ z_c) / max(z.shape[0] - 1, 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag**2).mean()
        return var_loss + cov_loss


class PixelAutoencoderWM(nn.Module):
    """Pixel-reconstruction baseline world model."""

    def __init__(self, obs_dim: int = 36, latent_dim: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )
        self.action_emb = nn.Embedding(4, 8)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 8, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, obs_dim),
        )

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, self.action_emb(action)], dim=-1))


@dataclass
class JEPAComparisonResult:
    model_name: str
    params: int
    train_seconds: float
    step1_probe_acc: float
    step3_rollout_probe_acc: float
    effective_rank: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _effective_rank(z: torch.Tensor) -> float:
    zc = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc)
    p = (s**2) / (s**2).sum().clamp(min=1e-8)
    ent = -(p * torch.log(p.clamp(min=1e-8))).sum()
    return float(torch.exp(ent).item())


def _probe_position_acc(
    z_train: torch.Tensor, pos_train: torch.Tensor, z_test: torch.Tensor, pos_test: torch.Tensor, grid_size: int
) -> float:
    """Linear probe predicting discrete cell index (r * G + c) from frozen latent."""
    y_tr = pos_train[:, 0] * grid_size + pos_train[:, 1]
    y_te = pos_test[:, 0] * grid_size + pos_test[:, 1]
    probe = nn.Linear(z_train.shape[1], grid_size * grid_size)
    opt = torch.optim.Adam(probe.parameters(), lr=3e-2)
    for _ in range(80):
        opt.zero_grad()
        loss = F.cross_entropy(probe(z_train.detach()), y_tr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        preds = probe(z_test.detach()).argmax(dim=-1)
        return round(float((preds == y_te).float().mean().item()), 4)


def run_jepa_vs_pixel_benchmark(seed: int = 42, epochs: int = 45) -> list[JEPAComparisonResult]:
    """Train and evaluate MiniJEPA vs. PixelAutoencoderWM under stochastic distractors."""
    set_global_seed(seed)
    grid_size = 6
    obs_tr, act_tr, pos_tr = generate_gridworld_rollouts(600, horizon=3, grid_size=grid_size, seed=seed)
    obs_te, act_te, pos_te = generate_gridworld_rollouts(160, horizon=3, grid_size=grid_size, seed=seed + 100)

    results: list[JEPAComparisonResult] = []

    # 1. MiniJEPA (mini-batched with VICReg variance/covariance anti-collapse)
    jepa = MiniJEPA(obs_dim=grid_size * grid_size, latent_dim=16)
    opt = torch.optim.Adam(
        list(jepa.encoder.parameters())
        + list(jepa.action_emb.parameters())
        + list(jepa.predictor.parameters()),
        lr=5e-3,
    )
    batch_size = 64
    n_tr = obs_tr.shape[0]
    t0 = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            z = jepa.encoder(obs_tr[idx, 0])
            loss = jepa.vicreg_anti_collapse(z) * 0.6
            for step in range(3):
                z = jepa.predict_next(z, act_tr[idx, step])
                with torch.no_grad():
                    z_tg = jepa.target_encoder(obs_tr[idx, step + 1])
                loss = loss + 2.0 * F.mse_loss(z, z_tg)
            loss.backward()
            opt.step()
            jepa.update_ema(momentum=0.95)
    jepa_sec = time.perf_counter() - t0

    with torch.no_grad():
        z_tr_0 = jepa.encoder(obs_tr[:, 0])
        z_tr_1 = jepa.predict_next(z_tr_0, act_tr[:, 0])
        z_tr_3 = z_tr_1
        for s in (1, 2):
            z_tr_3 = jepa.predict_next(z_tr_3, act_tr[:, s])

        z_te_0 = jepa.encoder(obs_te[:, 0])
        z_te_1 = jepa.predict_next(z_te_0, act_te[:, 0])
        z_te_3 = z_te_1
        for s in (1, 2):
            z_te_3 = jepa.predict_next(z_te_3, act_te[:, s])

    results.append(
        JEPAComparisonResult(
            model_name="mini-jepa-vicreg",
            params=sum(p.numel() for p in jepa.parameters()),
            train_seconds=round(jepa_sec, 3),
            step1_probe_acc=_probe_position_acc(z_tr_1, pos_tr[:, 1], z_te_1, pos_te[:, 1], grid_size),
            step3_rollout_probe_acc=_probe_position_acc(z_tr_3, pos_tr[:, 3], z_te_3, pos_te[:, 3], grid_size),
            effective_rank=round(_effective_rank(z_te_0), 2),
        )
    )

    # 2. PixelAutoencoderWM (matched mini-batch budget)
    ae = PixelAutoencoderWM(obs_dim=grid_size * grid_size, latent_dim=16)
    opt_ae = torch.optim.Adam(ae.parameters(), lr=5e-3)
    t1 = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            opt_ae.zero_grad()
            z = ae.encoder(obs_tr[idx, 0])
            loss = F.mse_loss(ae.decoder(z), obs_tr[idx, 0])
            for step in range(3):
                z = ae.predict_next(z, act_tr[idx, step])
                loss = loss + F.mse_loss(ae.decoder(z), obs_tr[idx, step + 1])
            loss.backward()
            opt_ae.step()
    ae_sec = time.perf_counter() - t1

    with torch.no_grad():
        z_tr_0 = ae.encoder(obs_tr[:, 0])
        z_tr_1 = ae.predict_next(z_tr_0, act_tr[:, 0])
        z_tr_3 = z_tr_1
        for s in (1, 2):
            z_tr_3 = ae.predict_next(z_tr_3, act_tr[:, s])

        z_te_0 = ae.encoder(obs_te[:, 0])
        z_te_1 = ae.predict_next(z_te_0, act_te[:, 0])
        z_te_3 = z_te_1
        for s in (1, 2):
            z_te_3 = ae.predict_next(z_te_3, act_te[:, s])

    results.append(
        JEPAComparisonResult(
            model_name="pixel-autoencoder-wm",
            params=sum(p.numel() for p in ae.parameters()),
            train_seconds=round(ae_sec, 3),
            step1_probe_acc=_probe_position_acc(z_tr_1, pos_tr[:, 1], z_te_1, pos_te[:, 1], grid_size),
            step3_rollout_probe_acc=_probe_position_acc(z_tr_3, pos_tr[:, 3], z_te_3, pos_te[:, 3], grid_size),
            effective_rank=round(_effective_rank(z_te_0), 2),
        )
    )
    return results
