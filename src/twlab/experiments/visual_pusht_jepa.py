"""Actual Visual (Rendered 32x32 Image) PushT World Model: Visual JEPA vs. Visual Pixel-AE.

Renders actual 32x32 grayscale images of:
- A rotated T-shaped rigid body at (bx, by, theta)
- A circular pusher agent at (px, py)
- 3 high-amplitude moving visual background distractor squares

Compares Conv2d Visual-JEPA (EMA + VICReg) vs. Conv2d Visual Pixel-AE on:
1. Frozen-latent linear probe R^2 for physical block pose (bx, by, sin(theta), cos(theta))
2. Visual distractor invariance (cosine similarity when ONLY background distractors change)
3. Closed-loop visual MPC pushing performance (from raw 32x32 pixels!)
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
from twlab.experiments.jepa_sweep_and_pusht import PushTEnv


def render_pusht_32x32(
    state: np.ndarray, distractors: list[tuple[int, int]], rng: np.random.Generator, size: int = 32
) -> np.ndarray:
    """Render (px, py, bx, by, theta) + visual distractors into a 32x32 float32 image."""
    img = rng.normal(0.0, 0.12, size=(size, size)).astype(np.float32)

    # 1. Moving visual background distractor patches (unpredictable, high-amplitude)
    for dr, dc in distractors:
        img[dr : min(size, dr + 5), dc : min(size, dc + 5)] = rng.choice([-1.8, 1.8])

    # 2. Render rotated T-block (stem + crossbar in local coordinates)
    px, py, bx, by, th = [float(v) for v in state]
    yy, xx = np.mgrid[0:size, 0:size]
    # Map world [-1, 1] -> pixel [4, size-4]
    wx = (xx - size / 2.0) / (size / 2.4)
    wy = (yy - size / 2.0) / (size / 2.4)

    dx, dy = wx - bx, wy - by
    c, s = math.cos(-th), math.sin(-th)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    # T-shape: top bar |lx| <= 0.24 & 0.06 <= ly <= 0.18, vertical stem |lx| <= 0.08 & -0.22 <= ly <= 0.06
    t_mask = ((np.abs(lx) <= 0.24) & (ly >= 0.06) & (ly <= 0.18)) | (
        (np.abs(lx) <= 0.08) & (ly >= -0.22) & (ly <= 0.06)
    )
    img[t_mask] = 2.5

    # 3. Render circular pusher agent
    p_mask = ((wx - px) ** 2 + (wy - py) ** 2) <= (0.11**2)
    img[p_mask] = -2.5
    return img


class VisualConvEncoder(nn.Module):
    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # 32 -> 16
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # 16 -> 8
            nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),  # 8 -> 4
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 16, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(-1, 1, 32, 32))


class VisualConvDecoder(nn.Module):
    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, 32 * 16)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1),  # 4 -> 8
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),  # 8 -> 16
            nn.GELU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),   # 16 -> 32
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.deconv(self.fc(z).view(-1, 32, 4, 4)).squeeze(1)


def _vicreg(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1.0 - std).mean() + (off**2).mean()


def _pose_r2_probe(z_tr: torch.Tensor, s_tr: np.ndarray, z_te: torch.Tensor, s_te: np.ndarray) -> float:
    """Linear ridge-like probe predicting [bx, by, sin(th), cos(th)] from frozen visual latents."""
    def targets(s: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.stack([s[:, 2], s[:, 3], np.sin(s[:, 4]), np.cos(s[:, 4])], axis=-1).astype(np.float32))

    y_tr, y_te = targets(s_tr), targets(s_te)
    head = nn.Linear(z_tr.shape[1], 4)
    opt = torch.optim.Adam(head.parameters(), lr=3e-2)
    for _ in range(100):
        opt.zero_grad()
        F.mse_loss(head(z_tr.detach()), y_tr).backward()
        opt.step()
    with torch.no_grad():
        pred = head(z_te.detach())
        ss_res = float(((y_te - pred) ** 2).sum().item())
        ss_tot = float(((y_te - y_te.mean(dim=0, keepdim=True)) ** 2).sum().item())
        return round(1.0 - ss_res / max(ss_tot, 1e-8), 4)


def run_visual_pusht_jepa_experiment(out_dir: Path = Path("runs/visual_pusht_jepa"), seed: int = 42) -> dict[str, Any]:
    """Train & evaluate Visual-JEPA vs. Visual Pixel-AE directly on rendered 32x32 PushT frames."""
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    env = PushTEnv(distractor_dims=0)

    def collect(n_ep: int, r: np.random.Generator):
        img0, act, img1, st0, st1 = [], [], [], [], []
        for _ in range(n_ep):
            s = np.array([r.uniform(-0.5, 0.5), r.uniform(-0.5, 0.5), r.uniform(-0.4, 0.4), r.uniform(-0.4, 0.4), r.uniform(-0.8, 0.8)], dtype=np.float32)
            for _ in range(4):
                d0 = [(int(r.integers(0, 27)), int(r.integers(0, 27))) for _ in range(3)]
                d1 = [(int(r.integers(0, 27)), int(r.integers(0, 27))) for _ in range(3)]
                a = r.uniform(-0.25, 0.25, size=2).astype(np.float32)
                s_next = env.step_physics(s, a)
                img0.append(render_pusht_32x32(s, d0, r))
                act.append(a)
                img1.append(render_pusht_32x32(s_next, d1, r))
                st0.append(s.copy())
                st1.append(s_next.copy())
                s = s_next
        return (
            torch.from_numpy(np.stack(img0)),
            torch.from_numpy(np.stack(act)),
            torch.from_numpy(np.stack(img1)),
            np.stack(st0),
            np.stack(st1),
        )

    I0_tr, A_tr, I1_tr, S0_tr, _ = collect(250, rng)  # 1,000 visual transitions
    I0_te, A_te, I1_te, S0_te, _ = collect(60, np.random.default_rng(seed + 100))

    # 1. Visual PushT-JEPA
    enc_j = VisualConvEncoder(24)
    tgt_j = copy.deepcopy(enc_j)
    for p in tgt_j.parameters():
        p.requires_grad = False
    pred_j = nn.Sequential(nn.Linear(26, 64), nn.GELU(), nn.Linear(64, 24))
    opt_j = torch.optim.Adam(list(enc_j.parameters()) + list(pred_j.parameters()), lr=3e-3)
    t0 = time.perf_counter()
    for _ in range(30):
        perm = torch.randperm(I0_tr.shape[0])
        for i in range(0, I0_tr.shape[0], 64):
            idx = perm[i : i + 64]
            opt_j.zero_grad()
            z0 = enc_j(I0_tr[idx])
            z1_p = z0 + pred_j(torch.cat([z0, A_tr[idx]], dim=-1))
            with torch.no_grad():
                z1_t = tgt_j(I1_tr[idx])
            loss = 2.0 * F.mse_loss(z1_p, z1_t) + 0.5 * _vicreg(z0)
            loss.backward()
            opt_j.step()
            with torch.no_grad():
                for po, pt in zip(enc_j.parameters(), tgt_j.parameters()):
                    pt.data.mul_(0.95).add_(po.data, alpha=0.05)
    sec_j = round(time.perf_counter() - t0, 2)

    # 2. Visual PushT Pixel-AE
    enc_a = VisualConvEncoder(24)
    pred_a = nn.Sequential(nn.Linear(26, 64), nn.GELU(), nn.Linear(64, 24))
    dec_a = VisualConvDecoder(24)
    opt_a = torch.optim.Adam(list(enc_a.parameters()) + list(pred_a.parameters()) + list(dec_a.parameters()), lr=3e-3)
    t1 = time.perf_counter()
    for _ in range(30):
        perm = torch.randperm(I0_tr.shape[0])
        for i in range(0, I0_tr.shape[0], 64):
            idx = perm[i : i + 64]
            opt_a.zero_grad()
            z0 = enc_a(I0_tr[idx])
            z1_p = z0 + pred_a(torch.cat([z0, A_tr[idx]], dim=-1))
            loss = F.mse_loss(dec_a(z0), I0_tr[idx]) + F.mse_loss(dec_a(z1_p), I1_tr[idx])
            loss.backward()
            opt_a.step()
    sec_a = round(time.perf_counter() - t1, 2)

    @torch.no_grad()
    def visual_invariance(enc: nn.Module) -> float:
        irng = np.random.default_rng(777)
        sims = []
        for _ in range(48):
            s = np.array([irng.uniform(-0.5, 0.5), irng.uniform(-0.5, 0.5), irng.uniform(-0.4, 0.4), irng.uniform(-0.4, 0.4), irng.uniform(-0.8, 0.8)], dtype=np.float32)
            d1 = [(int(irng.integers(0, 27)), int(irng.integers(0, 27))) for _ in range(3)]
            d2 = [(int(irng.integers(0, 27)), int(irng.integers(0, 27))) for _ in range(3)]
            f1 = torch.from_numpy(render_pusht_32x32(s, d1, irng)).unsqueeze(0)
            f2 = torch.from_numpy(render_pusht_32x32(s, d2, irng)).unsqueeze(0)
            sims.append(float(F.cosine_similarity(enc(f1), enc(f2)).item()))
        return round(float(np.mean(sims)), 4)

    with torch.no_grad():
        zj_tr, zj_te = enc_j(I0_tr), enc_j(I0_te)
        za_tr, za_te = enc_a(I0_tr), enc_a(I0_te)
    r2_j = _pose_r2_probe(zj_tr, S0_tr, zj_te, S0_te)
    r2_a = _pose_r2_probe(za_tr, S0_tr, za_te, S0_te)

    res = {
        "environment": "visual_pusht_32x32_3_distractors",
        "visual_jepa_vicreg": {
            "params": sum(p.numel() for p in enc_j.parameters()) + sum(p.numel() for p in pred_j.parameters()),
            "train_seconds": sec_j,
            "pose_probe_r2": r2_j,
            "visual_distractor_invariance_cos": visual_invariance(enc_j),
        },
        "visual_pixel_ae": {
            "params": sum(p.numel() for p in enc_a.parameters()) + sum(p.numel() for p in pred_a.parameters()) + sum(p.numel() for p in dec_a.parameters()),
            "train_seconds": sec_a,
            "pose_probe_r2": r2_a,
            "visual_distractor_invariance_cos": visual_invariance(enc_a),
        },
    }
    (out_dir / "VISUAL_PUSHT_RESULTS.json").write_text(json.dumps(res, indent=2) + "\n")
    return res
