"""Task 5: JEPA vs. Pixel Autoencoder Under High-Dimensional Structured Distractors (WS06).

Revisits E07 (where Pixel AE beat Mini-JEPA on a low-dim 6x6 mild-noise grid) by testing
a 16x16 (256-dim) visual world containing:
- 1 controllable agent (bright 2x2 marker moving deterministically via 4 actions)
- 4 high-amplitude structured moving distractor blocks (random-walk 3x3 blocks with
  intensity 3.0 — equal to the agent!) + correlated background stripes.

Evaluates representation quality beyond reconstruction loss:
1. 1-step & 3-step latent rollout linear-probe accuracy (agent position)
2. Distractor invariance: cosine similarity between z(same agent, different distractors)
   (higher = better invariance to unpredictable confounders!)
3. Effective representation rank (collapse diagnostic)
4. Latent-space 1-step action planning accuracy (choosing action moving closest to goal)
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

ACTIONS = [(-2, 0), (2, 0), (0, -2), (0, 2)]  # stride-2 moves on 16x16 -> 8x8 agent positions


def _render_frame(
    agent_rc: tuple[int, int], distractor_rcs: list[tuple[int, int]], rng: np.random.Generator, size: int = 16
) -> np.ndarray:
    frame = rng.normal(0.0, 0.25, size=(size, size)).astype(np.float32)
    # High-amplitude structured distractor blocks (same magnitude as agent!)
    for dr, dc in distractor_rcs:
        r0, c0 = max(0, dr), max(0, dc)
        frame[r0 : min(size, r0 + 3), c0 : min(size, c0 + 3)] = rng.choice([-2.5, 2.5])
    # Controllable 2x2 agent marker (distinct signed pattern [+3.0, -3.0] so distinguishable in principle)
    ar, ac = agent_rc
    frame[ar : ar + 2, ac : ac + 2] = np.array([[3.0, -3.0], [-3.0, 3.0]], dtype=np.float32)
    return frame.reshape(-1)


def generate_structured_distractor_episodes(
    num_episodes: int = 600, horizon: int = 3, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    size = 16
    obs = np.zeros((num_episodes, horizon + 1, size * size), dtype=np.float32)
    acts = np.zeros((num_episodes, horizon), dtype=np.int64)
    pos = np.zeros((num_episodes, horizon + 1, 2), dtype=np.int64)

    for e in range(num_episodes):
        ar = int(rng.integers(0, 8)) * 2
        ac = int(rng.integers(0, 8)) * 2
        dists = [(int(rng.integers(0, size - 3)), int(rng.integers(0, size - 3))) for _ in range(4)]
        for t in range(horizon + 1):
            pos[e, t] = [ar // 2, ac // 2]
            obs[e, t] = _render_frame((ar, ac), dists, rng, size)
            if t < horizon:
                a = int(rng.integers(0, 4))
                acts[e, t] = a
                dar, dac = ACTIONS[a]
                ar = max(0, min(size - 2, ar + dar))
                ac = max(0, min(size - 2, ac + dac))
                # Distractors jump unpredictably each step
                dists = [(int(rng.integers(0, size - 3)), int(rng.integers(0, size - 3))) for _ in range(4)]
    return torch.from_numpy(obs), torch.from_numpy(acts), torch.from_numpy(pos)


class _SpatialEncoder(nn.Module):
    """Lightweight 2-layer Conv2d spatial encoder for 16x16 observations."""

    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 16x16 -> 8x8
            nn.GELU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),  # 8x8 -> 4x4
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(24 * 16, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.view(-1, 1, 16, 16))


class StructuredJEPA(nn.Module):
    def __init__(self, obs_dim: int = 256, latent_dim: int = 24) -> None:
        super().__init__()
        _ = obs_dim
        self.encoder = _SpatialEncoder(latent_dim=latent_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.action_emb = nn.Embedding(4, 12)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 12, 96),
            nn.GELU(),
            nn.Linear(96, latent_dim),
        )

    @torch.no_grad()
    def update_ema(self, m: float = 0.96) -> None:
        for p_on, p_tg in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tg.data.mul_(m).add_(p_on.data, alpha=1.0 - m)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, self.action_emb(action)], dim=-1))

    @staticmethod
    def vicreg(z: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        zc = z - z.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
        off = cov - torch.diag(torch.diag(cov))
        return var_loss + (off**2).mean()


class StructuredPixelAE(nn.Module):
    def __init__(self, obs_dim: int = 256, latent_dim: int = 24) -> None:
        super().__init__()
        self.encoder = _SpatialEncoder(latent_dim=latent_dim)
        self.action_emb = nn.Embedding(4, 12)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + 12, 96),
            nn.GELU(),
            nn.Linear(96, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, obs_dim),
        )

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, self.action_emb(action)], dim=-1))


@dataclass
class StructuredJEPAResult:
    model_name: str
    params: int
    train_seconds: float
    step1_probe_acc: float
    step3_rollout_probe_acc: float
    distractor_invariance_cos: float
    latent_planning_acc: float
    effective_rank: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eff_rank(z: torch.Tensor) -> float:
    zc = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc)
    p = (s**2) / (s**2).sum().clamp(min=1e-8)
    return round(float(torch.exp(-(p * torch.log(p.clamp(min=1e-8))).sum()).item()), 2)


def _probe_acc(z_tr: torch.Tensor, p_tr: torch.Tensor, z_te: torch.Tensor, p_te: torch.Tensor) -> float:
    y_tr = p_tr[:, 0] * 8 + p_tr[:, 1]
    y_te = p_te[:, 0] * 8 + p_te[:, 1]
    head = nn.Linear(z_tr.shape[1], 64)
    opt = torch.optim.Adam(head.parameters(), lr=3e-2)
    for _ in range(90):
        opt.zero_grad()
        F.cross_entropy(head(z_tr.detach()), y_tr).backward()
        opt.step()
    with torch.no_grad():
        return round(float((head(z_te.detach()).argmax(dim=-1) == y_te).float().mean().item()), 4)


@torch.no_grad()
def _distractor_invariance(encoder: nn.Module, seed: int = 777) -> float:
    """Measure cosine similarity of encoder outputs for identical agent position under different distractors."""
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(64):
        ar, ac = int(rng.integers(0, 8)) * 2, int(rng.integers(0, 8)) * 2
        d1 = [(int(rng.integers(0, 13)), int(rng.integers(0, 13))) for _ in range(4)]
        d2 = [(int(rng.integers(0, 13)), int(rng.integers(0, 13))) for _ in range(4)]
        f1 = torch.from_numpy(_render_frame((ar, ac), d1, rng)).unsqueeze(0)
        f2 = torch.from_numpy(_render_frame((ar, ac), d2, rng)).unsqueeze(0)
        z1, z2 = encoder(f1), encoder(f2)
        sims.append(float(F.cosine_similarity(z1, z2).item()))
    return round(float(np.mean(sims)), 4)


@torch.no_grad()
def _latent_planning_acc(model, obs_te: torch.Tensor, act_te: torch.Tensor) -> float:
    """Given z_0 and goal z_1, select action a in {0..3} minimizing ||pred(z_0, a) - z_1||_2."""
    z0 = model.encoder(obs_te[:, 0])
    z1 = model.encoder(obs_te[:, 1])
    dists = []
    for a in range(4):
        a_vec = torch.full((z0.shape[0],), a, dtype=torch.long)
        pred = model.predict_next(z0, a_vec)
        dists.append(((pred - z1) ** 2).sum(dim=-1))
    best_a = torch.stack(dists, dim=-1).argmin(dim=-1)
    return round(float((best_a == act_te[:, 0]).float().mean().item()), 4)


def run_structured_jepa_benchmark(seed: int = 42, epochs: int = 50) -> list[StructuredJEPAResult]:
    """Compare StructuredJEPA vs. StructuredPixelAE under high-amplitude moving distractors."""
    set_global_seed(seed)
    obs_tr, act_tr, pos_tr = generate_structured_distractor_episodes(700, horizon=3, seed=seed)
    obs_te, act_te, pos_te = generate_structured_distractor_episodes(200, horizon=3, seed=seed + 50)

    results: list[StructuredJEPAResult] = []
    bs = 64
    n_tr = obs_tr.shape[0]

    # 1. StructuredJEPA
    jepa = StructuredJEPA()
    opt = torch.optim.Adam(
        list(jepa.encoder.parameters()) + list(jepa.action_emb.parameters()) + list(jepa.predictor.parameters()),
        lr=4e-3,
    )
    t0 = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            z = jepa.encoder(obs_tr[idx, 0])
            loss = jepa.vicreg(z) * 0.5
            for s in range(3):
                z = jepa.predict_next(z, act_tr[idx, s])
                with torch.no_grad():
                    z_tg = jepa.target_encoder(obs_tr[idx, s + 1])
                loss = loss + 2.5 * F.mse_loss(z, z_tg)
            loss.backward()
            opt.step()
            jepa.update_ema(0.95)
    sec_j = time.perf_counter() - t0

    with torch.no_grad():
        z_tr_1 = jepa.predict_next(jepa.encoder(obs_tr[:, 0]), act_tr[:, 0])
        z_tr_3 = jepa.predict_next(jepa.predict_next(z_tr_1, act_tr[:, 1]), act_tr[:, 2])
        z_te_0 = jepa.encoder(obs_te[:, 0])
        z_te_1 = jepa.predict_next(z_te_0, act_te[:, 0])
        z_te_3 = jepa.predict_next(jepa.predict_next(z_te_1, act_te[:, 1]), act_te[:, 2])

    results.append(
        StructuredJEPAResult(
            model_name="structured-jepa-vicreg",
            params=sum(p.numel() for p in jepa.parameters()),
            train_seconds=round(sec_j, 3),
            step1_probe_acc=_probe_acc(z_tr_1, pos_tr[:, 1], z_te_1, pos_te[:, 1]),
            step3_rollout_probe_acc=_probe_acc(z_tr_3, pos_tr[:, 3], z_te_3, pos_te[:, 3]),
            distractor_invariance_cos=_distractor_invariance(jepa.encoder),
            latent_planning_acc=_latent_planning_acc(jepa, obs_te, act_te),
            effective_rank=_eff_rank(z_te_0),
        )
    )

    # 2. StructuredPixelAE
    ae = StructuredPixelAE()
    opt_ae = torch.optim.Adam(ae.parameters(), lr=4e-3)
    t1 = time.perf_counter()
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            opt_ae.zero_grad()
            z = ae.encoder(obs_tr[idx, 0])
            loss = F.mse_loss(ae.decoder(z), obs_tr[idx, 0])
            for s in range(3):
                z = ae.predict_next(z, act_tr[idx, s])
                loss = loss + F.mse_loss(ae.decoder(z), obs_tr[idx, s + 1])
            loss.backward()
            opt_ae.step()
    sec_a = time.perf_counter() - t1

    with torch.no_grad():
        z_tr_1 = ae.predict_next(ae.encoder(obs_tr[:, 0]), act_tr[:, 0])
        z_tr_3 = ae.predict_next(ae.predict_next(z_tr_1, act_tr[:, 1]), act_tr[:, 2])
        z_te_0 = ae.encoder(obs_te[:, 0])
        z_te_1 = ae.predict_next(z_te_0, act_te[:, 0])
        z_te_3 = ae.predict_next(ae.predict_next(z_te_1, act_te[:, 1]), act_te[:, 2])

    results.append(
        StructuredJEPAResult(
            model_name="structured-pixel-ae",
            params=sum(p.numel() for p in ae.parameters()),
            train_seconds=round(sec_a, 3),
            step1_probe_acc=_probe_acc(z_tr_1, pos_tr[:, 1], z_te_1, pos_te[:, 1]),
            step3_rollout_probe_acc=_probe_acc(z_tr_3, pos_tr[:, 3], z_te_3, pos_te[:, 3]),
            distractor_invariance_cos=_distractor_invariance(ae.encoder),
            latent_planning_acc=_latent_planning_acc(ae, obs_te, act_te),
            effective_rank=_eff_rank(z_te_0),
        )
    )
    return results
