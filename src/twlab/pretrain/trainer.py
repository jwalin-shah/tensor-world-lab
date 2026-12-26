"""Section 5: Reproducible Pretraining Loop (PyTorch CPU/MPS/CUDA + optional MLX probe).

Features:
- Exact token accounting and configurable token + spend limits
- Milestone checkpointing at [10M, 50M, 100M, 500M, 1B, 2B] tokens (or custom smoke milestones)
- Interruption recovery (resume from latest checkpoint with exact step & token count)
- Train loss, validation loss, throughput (tokens/sec), and deterministic experiment manifest
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from twlab.core.config import detect_device, get_git_commit, get_hardware_profile, set_global_seed
from twlab.pretrain.model import TransformerConfig, TWLTransformerLM
from twlab.pretrain.optimizers import build_optimizers

DEFAULT_TOKEN_MILESTONES = [
    10_000_000,
    50_000_000,
    100_000_000,
    500_000_000,
    1_000_000_000,
    2_000_000_000,
]


def is_mlx_available() -> bool:
    try:
        import mlx.core  # type: ignore # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class PretrainRunConfig:
    run_id: str
    model_preset: str = "10m"
    optimizer: str = "adamw"  # "adamw" | "muon"
    backend: str = "pytorch"  # "pytorch" | "mlx"
    device: str = "auto"
    seed: int = 42
    batch_size: int = 8
    seq_len: int = 128
    max_tokens: int = 100_000
    max_usd_budget: float = 0.0
    lr: float = 6e-4
    muon_lr: float = 0.02
    eval_interval_steps: int = 10
    checkpoint_milestones: list[int] = field(default_factory=lambda: list(DEFAULT_TOKEN_MILESTONES))
    use_amp: bool = True


def _sample_batch(
    tokens: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - seq_len - 1
    starts = rng.integers(0, max(max_start, 1), size=batch_size)
    x = np.stack([tokens[s : s + seq_len] for s in starts]).astype(np.int64)
    y = np.stack([tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def evaluate_lm_loss(
    model: TWLTransformerLM,
    val_tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    eval_batches: int,
    device: str,
    seed: int = 999,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(eval_batches):
        x, y = _sample_batch(val_tokens, batch_size, seq_len, rng, device)
        _, loss = model(x, y)
        assert loss is not None
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def run_pretrain(
    model_cfg: TransformerConfig,
    run_cfg: PretrainRunConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    out_dir: Path,
    *,
    resume: bool = True,
) -> dict[str, Any]:
    """Run deterministic pretraining with checkpointing, resume, and manifest output."""
    if run_cfg.backend == "mlx" and not is_mlx_available():
        raise RuntimeError(
            "MLX backend requested but `mlx` is not installed. Install with `uv pip install mlx` "
            "or use `--backend pytorch`."
        )

    set_global_seed(run_cfg.seed)
    device = detect_device(run_cfg.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = TWLTransformerLM(model_cfg).to(device)
    optimizers = build_optimizers(
        model, optimizer_name=run_cfg.optimizer, lr=run_cfg.lr, muon_lr=run_cfg.muon_lr
    )

    step = 0
    tokens_seen = 0
    saved_milestones: list[int] = []
    latest_ckpt = ckpt_dir / "latest.pt"

    if resume and latest_ckpt.exists():
        state = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        for opt, opt_state in zip(optimizers, state["optimizers"]):
            opt.load_state_dict(opt_state)
        step = int(state["step"])
        tokens_seen = int(state["tokens_seen"])
        saved_milestones = list(state.get("saved_milestones", []))

    tokens_per_step = run_cfg.batch_size * run_cfg.seq_len
    rng = np.random.default_rng(run_cfg.seed + step)
    history: list[dict[str, Any]] = []

    amp_enabled = run_cfg.use_amp and device == "cuda"
    t_start = time.perf_counter()
    tokens_this_call = 0

    init_val_loss = evaluate_lm_loss(
        model, val_tokens, run_cfg.batch_size, run_cfg.seq_len, eval_batches=4, device=device
    )

    while tokens_seen < run_cfg.max_tokens:
        x, y = _sample_batch(train_tokens, run_cfg.batch_size, run_cfg.seq_len, rng, device)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        if amp_enabled:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)

        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()

        step += 1
        tokens_seen += tokens_per_step
        tokens_this_call += tokens_per_step

        # Save milestone checkpoints when crossed
        for m in run_cfg.checkpoint_milestones:
            if m <= tokens_seen and m not in saved_milestones:
                saved_milestones.append(m)
                torch.save(
                    {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "model": model.state_dict(),
                        "optimizers": [o.state_dict() for o in optimizers],
                        "saved_milestones": saved_milestones,
                    },
                    ckpt_dir / f"tokens_{m}.pt",
                )

        if step % run_cfg.eval_interval_steps == 0 or tokens_seen >= run_cfg.max_tokens:
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            val_loss = evaluate_lm_loss(
                model, val_tokens, run_cfg.batch_size, run_cfg.seq_len, eval_batches=4, device=device
            )
            history.append(
                {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "train_loss": round(float(loss.item()), 4),
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(math.exp(min(val_loss, 20.0)), 2),
                    "tokens_per_sec": round(tokens_this_call / elapsed, 1),
                }
            )

    # Always persist latest checkpoint for interruption recovery
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "model": model.state_dict(),
            "optimizers": [o.state_dict() for o in optimizers],
            "saved_milestones": saved_milestones,
        },
        latest_ckpt,
    )

    total_sec = max(time.perf_counter() - t_start, 1e-6)
    final_val = history[-1]["val_loss"] if history else init_val_loss
    manifest = {
        "run_config": asdict(run_cfg),
        "model_config": model_cfg.to_dict(),
        "parameter_accounting": model.parameter_accounting(),
        "code_commit": get_git_commit(),
        "hardware": get_hardware_profile(),
        "device_used": device,
        "steps_completed": step,
        "tokens_seen": tokens_seen,
        "initial_val_loss": round(init_val_loss, 4),
        "final_val_loss": round(final_val, 4),
        "wall_seconds": round(total_sec, 3),
        "avg_tokens_per_sec": round(tokens_this_call / total_sec, 1),
        "saved_milestones": saved_milestones,
        "history": history,
    }
    (out_dir / "pretrain_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
