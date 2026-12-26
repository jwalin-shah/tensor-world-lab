"""Section 5: Conventional AdamW baseline and separate Muon optimizer (Newton-Schulz orthogonalization).

Follows modded-nanogpt / Nanochat practice:
- Muon applies orthogonalized momentum strictly to 2D hidden matrix parameters
  (attention & MLP projections), while embeddings and 1D norms use AdamW.
"""

from __future__ import annotations

from typing import Iterable

import torch
from torch.optim import AdamW, Optimizer


def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (modded-nanogpt Muon core)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    else:
        transposed = False
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    """Muon optimizer for 2D hidden weight matrices (with Nesterov momentum + Newton-Schulz)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                update = g + beta * buf  # Nesterov lookahead
                if update.ndim == 2:
                    update = newton_schulz_5(update, steps=ns_steps)
                    scale = max(1.0, update.size(0) / max(update.size(1), 1)) ** 0.5
                    update = update * scale
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss


def build_optimizers(
    model: torch.nn.Module,
    *,
    optimizer_name: str = "adamw",
    lr: float = 3e-4,
    muon_lr: float = 0.02,
    weight_decay: float = 0.1,
) -> list[Optimizer]:
    """Return [AdamW] for conventional baseline, or [Muon(2D hidden), AdamW(emb/1D)] for Muon."""
    if optimizer_name == "adamw":
        decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
        no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
        return [
            AdamW(
                [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                lr=lr,
                betas=(0.9, 0.95),
            )
        ]

    if optimizer_name == "muon":
        seen: set[int] = set()
        muon_params, adam_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name:
                muon_params.append(p)
            else:
                adam_params.append(p)
        opts: list[Optimizer] = []
        if muon_params:
            opts.append(Muon(muon_params, lr=muon_lr, weight_decay=0.01))
        if adam_params:
            opts.append(AdamW(adam_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0))
        return opts

    raise ValueError(f"Unsupported optimizer_name: {optimizer_name}")
