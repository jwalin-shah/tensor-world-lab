#!/usr/bin/env python3
"""Production TWL v2.1 Transformer Trainer Engine.

Supports:
  - GQA (n_heads, n_kv_heads), RoPE, RMSNorm, SwiGLU, tied & untied embeddings
  - Exact parameter accounting (total, vocab, non-embedding)
  - AdamW and Muon (Newton-Schulz orthogonalized momentum on 2D hidden weights + AdamW on 1D/emb)
  - WSD & Cosine learning-rate schedules
  - Deterministic checkpoint save/resume with exact data-cursor & RNG restoration
  - Weighted mixture sampling, canonical doc_id + raw_utf8_bytes tracking,
    cross-source exact+near dedup & train/dev/test decontamination
  - Capability-aware early stopping (requires BOTH BPB AND dev capability to plateau)
"""
import hashlib
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TWLModelConfig:
    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1408
    max_seq_len: int = 1024
    tied_embeddings: bool = True
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def precompute_rope(head_dim: int, max_seq: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class GQACausalAttention(nn.Module):
    def __init__(self, cfg: TWLModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg: TWLModelConfig):
        super().__init__()
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TWLModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQACausalAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x


class TWLTransformer(nn.Module):
    def __init__(self, cfg: TWLModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        if cfg.tied_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.tok_emb(idx)
        for blk in self.blocks:
            h = blk(h, self.cos, self.sin)
        logits = self.lm_head(self.ln_f(h))
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    def param_breakdown(self) -> Dict[str, int]:
        unique_params = list({id(p): p for p in self.parameters()}.values())
        total = sum(p.numel() for p in unique_params)
        emb = self.tok_emb.weight.numel()
        vocab = emb if self.cfg.tied_embeddings else (emb + self.lm_head.weight.numel())
        return {"total": total, "vocab": vocab, "non_emb": total - vocab}


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz orthogonalization for Muon 2D weight updates."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    if X.size(0) > X.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


class MuonWithAdamW(torch.optim.Optimizer):
    """Muon for 2D hidden Transformer matrices + AdamW for embeddings/LM head/1D norms."""

    def __init__(self, model: TWLTransformer, lr_muon: float = 0.02, lr_adamw: float = 3e-4, momentum: float = 0.95, wd: float = 0.01):
        muon_params, adamw_params = [], []
        seen = set()
        emb_ids = {id(model.tok_emb.weight), id(model.lm_head.weight)}
        for p in model.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim == 2 and id(p) not in emb_ids:
                muon_params.append(p)
            else:
                adamw_params.append(p)
        defaults = dict(lr_muon=lr_muon, lr_adamw=lr_adamw, momentum=momentum, wd=wd)
        super().__init__([
            {"params": muon_params, "is_muon": True, "lr": lr_muon},
            {"params": adamw_params, "is_muon": False, "lr": lr_adamw},
        ], defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            is_muon = group["is_muon"]
            lr = group["lr"]
            wd = group["wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if is_muon:
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(group["momentum"]).add_(g)
                    upd = zeropower_via_newtonschulz5(g + group["momentum"] * buf, steps=5)
                    scale = max(1.0, p.size(0) / max(p.size(1), 1)) ** 0.5
                    p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr * scale)
                else:
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    st["step"] += 1
                    m, v = st["m"], st["v"]
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.95).addcmul_(g, g, value=0.05)
                    m_hat = m / (1.0 - 0.9 ** st["step"])
                    v_hat = v / (1.0 - 0.95 ** st["step"])
                    p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=-lr)
        return loss


class DeterministicTokenCursor:
    """Exact resumable sequential cursor over a packed uint16 token stream."""

    def __init__(self, tokens: np.ndarray, batch_size: int, seq_len: int, cursor: int = 0):
        self.tokens = tokens
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.cursor = cursor

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        span = self.batch_size * self.seq_len
        n = len(self.tokens)
        if self.cursor + span + 1 >= n:
            self.cursor = 0
        chunk = self.tokens[self.cursor : self.cursor + span + 1].astype(np.int64)
        self.cursor += span
        x = torch.from_numpy(chunk[:-1].reshape(self.batch_size, self.seq_len)).to(device)
        y = torch.from_numpy(chunk[1:].reshape(self.batch_size, self.seq_len)).to(device)
        return x, y

    def state_dict(self) -> Dict[str, int]:
        return {"cursor": self.cursor, "batch_size": self.batch_size, "seq_len": self.seq_len}

    def load_state_dict(self, state: Dict[str, int]):
        self.cursor = int(state["cursor"])


def save_training_checkpoint(path: Path, model: nn.Module, opt: torch.optim.Optimizer, cursor: DeterministicTokenCursor, step: int, tokens_seen: int):
    ckpt = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "cursor": cursor.state_dict(),
        "py_rng": random.getstate(),
        "np_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
    }
    torch.save(ckpt, path)


def load_training_checkpoint(path: Path, model: nn.Module, opt: torch.optim.Optimizer, cursor: DeterministicTokenCursor) -> Tuple[int, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    cursor.load_state_dict(ckpt["cursor"])
    random.setstate(ckpt["py_rng"])
    np.random.set_state(ckpt["np_rng"])
    torch.set_rng_state(ckpt["torch_rng"])
    return int(ckpt["step"]), int(ckpt["tokens_seen"])


class WeightedMixtureSampler:
    """Deterministic weighted sampler across named document sources."""

    def __init__(self, weights: Dict[str, float], seed: int = 42):
        total = sum(weights.values())
        assert abs(total - 1.0) < 1e-6, f"Mixture weights must sum to 1.0, got {total}"
        self.names = list(weights.keys())
        self.probs = np.array([weights[k] for k in self.names], dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def sample_sources(self, n: int) -> List[str]:
        idx = self.rng.choice(len(self.names), size=n, p=self.probs)
        return [self.names[i] for i in idx]


def canonical_doc_record(source: str, text: str) -> Dict[str, object]:
    """Canonical doc_id (SHA256) and exact UTF-8 byte count invariant across tokenizers."""
    raw_bytes = text.encode("utf-8")
    doc_id = hashlib.sha256(raw_bytes).hexdigest()[:16]
    return {"doc_id": doc_id, "source": source, "raw_utf8_bytes": len(raw_bytes), "text": text}


def _norm_shingles(text: str, k: int = 8) -> set:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def dedup_and_decontaminate(
    train_docs: List[Dict[str, object]],
    dev_docs: List[Dict[str, object]],
    test_docs: List[Dict[str, object]],
    near_jaccard_thresh: float = 0.8,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Cross-source exact + near-duplicate removal and strict train/dev/test decontamination."""
    eval_ids = {d["doc_id"] for d in dev_docs} | {d["doc_id"] for d in test_docs}
    eval_shingles = set()
    for d in dev_docs + test_docs:
        eval_shingles |= _norm_shingles(str(d["text"]))

    seen_ids = set()
    kept_shingles: List[set] = []
    kept = []
    stats = {"exact_dups_removed": 0, "near_dups_removed": 0, "eval_contaminated_removed": 0}

    for d in train_docs:
        did = d["doc_id"]
        sh = _norm_shingles(str(d["text"]))
        if did in eval_ids or (sh and (sh & eval_shingles)):
            stats["eval_contaminated_removed"] += 1
            continue
        if did in seen_ids:
            stats["exact_dups_removed"] += 1
            continue
        is_near = False
        for prev_sh in kept_shingles:
            inter = len(sh & prev_sh)
            union = len(sh | prev_sh)
            if union > 0 and (inter / union) >= near_jaccard_thresh:
                is_near = True
                break
        if is_near:
            stats["near_dups_removed"] += 1
            continue
        seen_ids.add(did)
        kept_shingles.append(sh)
        kept.append(d)
    return kept, stats


def should_early_stop(
    dev_bpb_prev: float,
    dev_bpb_curr: float,
    dev_cap_prev: float,
    dev_cap_curr: float,
    bpb_min_gain: float = 0.005,
    cap_min_gain: float = 0.015,
) -> Tuple[bool, str]:
    """Early stopping requires BOTH BPB AND dev capability to plateau."""
    bpb_gain = dev_bpb_prev - dev_bpb_curr  # lower BPB is better
    cap_gain = dev_cap_curr - dev_cap_prev  # higher capability is better
    if bpb_gain < bpb_min_gain and cap_gain < cap_min_gain:
        return True, f"STOP: bpb_gain={bpb_gain:.4f}<{bpb_min_gain} AND cap_gain={cap_gain:.4f}<{cap_min_gain}"
    return False, f"CONTINUE: bpb_gain={bpb_gain:.4f}, cap_gain={cap_gain:.4f}"
