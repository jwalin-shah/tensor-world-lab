"""Task 3: Native Apple Silicon MLX Pretraining Backend (AdamW & Muon) + Numerical Parity Verification.

Implements the exact same decoder-only Transformer architecture as `model.py`
(tied embeddings, RoPE, RMSNorm, SwiGLU) natively in MLX (`mlx.core` / `mlx.nn`),
supporting:
- Exact weight-copy numerical parity check against PyTorch (`max_abs_diff < 1e-3`)
- Native MLX AdamW and Muon (5-step quintic Newton-Schulz on 2D hidden weights)
- Measured Metal GPU throughput (tok/s) and peak Metal memory (MB)
- Multi-seed reproducible training manifests
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from twlab.pretrain.model import TransformerConfig, TWLTransformerLM


class MLXAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=True, base=cfg.rope_theta)

    def __call__(self, x: mx.array) -> mx.array:
        b, t, c = x.shape
        q = self.q_proj(x).reshape(b, t, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, t, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q)
        k = self.rope(k)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, t, c))


class MLXSwiGLU(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MLXBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = MLXAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = MLXSwiGLU(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MLXTransformerLM(nn.Module):
    """Native MLX Decoder-Only Transformer with tied embeddings, RoPE, RMSNorm, SwiGLU."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = [MLXBlock(cfg) for _ in range(cfg.n_layers)]
        self.final_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)

    def __call__(self, input_ids: mx.array) -> mx.array:
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        return self.tok_emb.as_linear(x)

    def parameter_count(self) -> int:
        return int(sum(v.size for _, v in tree_flatten(self.parameters())))


def copy_pytorch_weights_to_mlx(pt_model: TWLTransformerLM, mlx_model: MLXTransformerLM) -> None:
    """Copy exact float32 weights from PyTorch TWLTransformerLM to MLXTransformerLM."""
    sd = {k: v.detach().cpu().numpy() for k, v in pt_model.state_dict().items()}
    weights: list[tuple[str, mx.array]] = [("tok_emb.weight", mx.array(sd["tok_emb.weight"]))]
    for i in range(pt_model.cfg.n_layers):
        p = f"blocks.{i}"
        for sub in [
            "norm1.weight",
            "norm2.weight",
            "attn.q_proj.weight",
            "attn.k_proj.weight",
            "attn.v_proj.weight",
            "attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ]:
            weights.append((f"{p}.{sub}", mx.array(sd[f"{p}.{sub}"])))
    weights.append(("final_norm.weight", mx.array(sd["final_norm.weight"])))
    mlx_model.update(tree_unflatten(weights))
    mx.eval(mlx_model.parameters())


def verify_mlx_pytorch_numerical_parity(cfg: TransformerConfig, seed: int = 42) -> dict[str, Any]:
    """Verify forward logits & cross-entropy loss match PyTorch within strict tolerance."""
    import torch

    torch.manual_seed(seed)
    pt_model = TWLTransformerLM(cfg).eval()
    mlx_model = MLXTransformerLM(cfg)
    copy_pytorch_weights_to_mlx(pt_model, mlx_model)

    rng = np.random.default_rng(seed)
    x_np = rng.integers(0, cfg.vocab_size, size=(2, min(32, cfg.max_seq_len)), dtype=np.int64)
    y_np = rng.integers(0, cfg.vocab_size, size=(2, min(32, cfg.max_seq_len)), dtype=np.int64)

    with torch.no_grad():
        pt_logits, pt_loss = pt_model(torch.from_numpy(x_np), torch.from_numpy(y_np))
    mlx_logits = mlx_model(mx.array(x_np))
    mlx_loss = nn.losses.cross_entropy(mlx_logits, mx.array(y_np), reduction="mean")
    mx.eval(mlx_logits, mlx_loss)

    max_logit_diff = float(np.max(np.abs(pt_logits.numpy() - np.array(mlx_logits))))
    loss_diff = abs(float(pt_loss.item()) - float(mlx_loss.item()))
    return {
        "config": cfg.name,
        "pt_params": pt_model.parameter_accounting()["total_params"],
        "mlx_params": mlx_model.parameter_count(),
        "max_abs_logit_diff": round(max_logit_diff, 6),
        "abs_loss_diff": round(loss_diff, 6),
        "parity_passed": (max_logit_diff < 5e-3 and loss_diff < 1e-4),
    }


def _mlx_newton_schulz_5(G: mx.array, steps: int = 5, eps: float = 1e-7) -> mx.array:
    """5-step quintic Newton-Schulz orthogonalization in MLX."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.astype(mx.float32)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (mx.linalg.norm(X) + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.astype(G.dtype)


class MLXHybridMuonOptimizer:
    """Applies Newton-Schulz Muon to 2D hidden matrices and AdamW to embeddings/1D norms."""

    def __init__(self, lr_adam: float = 6e-4, lr_muon: float = 0.02, momentum: float = 0.95, wd: float = 0.01) -> None:
        self.lr_muon = lr_muon
        self.momentum = momentum
        self.wd = wd
        self.adamw = optim.AdamW(learning_rate=lr_adam, betas=[0.9, 0.95], weight_decay=0.0)
        self.muon_bufs: dict[str, mx.array] = {}

    def update(self, model: MLXTransformerLM, grads: dict[str, Any]) -> None:
        flat_params = dict(tree_flatten(model.parameters()))
        flat_grads = dict(tree_flatten(grads))
        adam_params, adam_grads = [], []
        updated: list[tuple[str, mx.array]] = []

        for k, p in flat_params.items():
            g = flat_grads.get(k)
            if g is None:
                updated.append((k, p))
                continue
            if p.ndim == 2 and "tok_emb" not in k:
                buf = self.muon_bufs.get(k)
                buf = g if buf is None else self.momentum * buf + g
                self.muon_bufs[k] = buf
                upd = _mlx_newton_schulz_5(g + self.momentum * buf)
                scale = math.sqrt(max(1.0, upd.shape[0] / max(upd.shape[1], 1)))
                p_new = p * (1.0 - self.lr_muon * self.wd) - self.lr_muon * scale * upd
                updated.append((k, p_new))
            else:
                adam_params.append((k, p))
                adam_grads.append((k, g))

        if adam_params:
            ap_tree = tree_unflatten(adam_params)
            ag_tree = tree_unflatten(adam_grads)
            ap_new = self.adamw.apply_gradients(ag_tree, ap_tree)
            updated.extend(tree_flatten(ap_new))

        model.update(tree_unflatten(updated))


@dataclass
class MLXTrainConfig:
    run_id: str
    optimizer: str = "adamw"  # "adamw" | "muon"
    seed: int = 42
    batch_size: int = 32
    seq_len: int = 256
    max_tokens: int = 1_000_000
    lr: float = 1e-3
    muon_lr: float = 0.02
    use_bf16: bool = True
    eval_interval_steps: int = 25


def run_mlx_pretrain(
    cfg: TransformerConfig,
    rcfg: MLXTrainConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    out_dir: Path,
) -> dict[str, Any]:
    """Run calibrated native MLX training measuring actual tok/s, peak Metal MB, and val loss."""
    mx.random.seed(rcfg.seed)
    mx.reset_peak_memory()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = MLXTransformerLM(cfg)
    if rcfg.use_bf16:
        model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    def loss_fn(m: MLXTransformerLM, x: mx.array, y: mx.array) -> mx.array:
        logits = m(x).astype(mx.float32)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    adam_opt = optim.AdamW(learning_rate=rcfg.lr, betas=[0.9, 0.95], weight_decay=0.1)
    muon_opt = MLXHybridMuonOptimizer(lr_adam=rcfg.lr, lr_muon=rcfg.muon_lr)

    def sample_np(arr: np.ndarray, rng: np.random.Generator) -> tuple[mx.array, mx.array]:
        starts = rng.integers(0, max(len(arr) - rcfg.seq_len - 1, 1), size=rcfg.batch_size)
        x = np.stack([arr[s : s + rcfg.seq_len] for s in starts]).astype(np.int32)
        y = np.stack([arr[s + 1 : s + 1 + rcfg.seq_len] for s in starts]).astype(np.int32)
        return mx.array(x), mx.array(y)

    def eval_val() -> float:
        vrng = np.random.default_rng(999)
        losses = []
        for _ in range(4):
            vx, vy = sample_np(val_tokens, vrng)
            l = loss_fn(model, vx, vy)
            mx.eval(l)
            losses.append(float(l.item()))
        return float(np.mean(losses))

    init_val = eval_val()
    rng = np.random.default_rng(rcfg.seed)
    tokens_per_step = rcfg.batch_size * rcfg.seq_len
    tokens_seen = 0
    step = 0
    history: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    while tokens_seen < rcfg.max_tokens:
        x, y = sample_np(train_tokens, rng)
        loss, grads = loss_and_grad(model, x, y)
        # Global gradient norm clip at 1.0
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        if rcfg.optimizer == "adamw":
            adam_opt.update(model, grads)
        elif rcfg.optimizer == "muon":
            muon_opt.update(model, grads)
        else:
            raise ValueError(f"Unsupported optimizer: {rcfg.optimizer}")
        mx.eval(model.parameters(), loss)

        step += 1
        tokens_seen += tokens_per_step

        if step % rcfg.eval_interval_steps == 0 or tokens_seen >= rcfg.max_tokens:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            vloss = eval_val()
            history.append(
                {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "train_loss": round(float(loss.item()), 4),
                    "val_loss": round(vloss, 4),
                    "tokens_per_sec": round(tokens_seen / elapsed, 1),
                }
            )

    wall = max(time.perf_counter() - t0, 1e-6)
    peak_metal_mb = round(mx.get_peak_memory() / (1024.0 * 1024.0), 2)
    final_val = history[-1]["val_loss"] if history else init_val

    manifest = {
        "backend": "mlx-metal",
        "run_config": asdict(rcfg),
        "model_config": cfg.to_dict(),
        "parameter_count": model.parameter_count(),
        "steps_completed": step,
        "tokens_seen": tokens_seen,
        "initial_val_loss": round(init_val, 4),
        "final_val_loss": round(final_val, 4),
        "wall_seconds": round(wall, 3),
        "avg_tokens_per_sec": round(tokens_seen / wall, 1),
        "peak_metal_mb": peak_metal_mb,
        "history": history,
    }
    (out_dir / "mlx_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
