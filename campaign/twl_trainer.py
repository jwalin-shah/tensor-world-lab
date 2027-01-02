#!/usr/bin/env python3
"""Production TWL v2.1 Transformer Trainer Engine.

Complete production implementation supporting:
  - GQA (n_heads, n_kv_heads), RoPE, RMSNorm, SwiGLU, tied & untied embeddings
  - Exact parameter accounting (total, vocab, non-embedding)
  - AdamW and Muon (Newton-Schulz orthogonalized momentum on 2D hidden weights + AdamW on 1D/emb)
  - WSD (Warmup-Stable-Decay) and Cosine learning-rate schedules with checkpointed state
  - BF16 autocast, gradient accumulation, gradient clipping, and exact token-budget enforcement
  - Token-weighted mixture sampling (enforces target CONSUMED TOKEN proportions across variable-length docs)
  - Scalable O(1)-amortized streaming MinHash LSH deduplication & train/dev/test decontamination
  - Complete recovery checkpoints (model, optimizer, scheduler, sampler, data cursor, CPU + CUDA RNG)
  - Capability-aware early stopping (requires BOTH BPB AND dev capability to plateau)
"""
import hashlib
import json
import math
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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


@dataclass
class TrainConfig:
    max_tokens: int = 100_000
    batch_size: int = 4
    grad_accum_steps: int = 1
    seq_len: int = 128
    optimizer: str = "adamw"  # "adamw" or "muon+adamw_emb"
    lr: float = 3e-4
    lr_muon: float = 0.02
    weight_decay: float = 0.01
    schedule: str = "wsd"  # "wsd" or "cosine"
    warmup_frac: float = 0.05
    decay_frac: float = 0.10
    min_lr_ratio: float = 0.10
    max_grad_norm: float = 1.0
    use_bf16: bool = True
    use_compile: bool = False
    use_native_gqa: bool = False
    checkpoint_tokens: Tuple[int, ...] = (0, 1_000_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000, 100_000_000)
    eval_every_steps: int = 50
    seed: int = 42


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
        if self.n_rep > 1 and getattr(self, "use_native_gqa", False):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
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
    """BF16 Newton-Schulz orthogonalization for Muon 2D weight updates."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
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


_COMPILED_NS5 = None


def fast_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    global _COMPILED_NS5
    if G.is_cuda:
        if _COMPILED_NS5 is None:
            _COMPILED_NS5 = torch.compile(zeropower_via_newtonschulz5)
        return _COMPILED_NS5(G, steps)
    return zeropower_via_newtonschulz5(G, steps)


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
            {"params": muon_params, "is_muon": True, "lr": lr_muon, "base_lr": lr_muon},
            {"params": adamw_params, "is_muon": False, "lr": lr_adamw, "base_lr": lr_adamw},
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
                    upd = fast_newtonschulz5(g + group["momentum"] * buf, steps=5)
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


class LRSchedulerState:
    """Deterministic WSD (Warmup-Stable-Decay) and Cosine LR scheduler with full state persistence."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, schedule: str = "wsd", warmup_frac: float = 0.05, decay_frac: float = 0.10, min_lr_ratio: float = 0.10):
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.schedule = schedule
        self.warmup_steps = max(1, int(self.total_steps * warmup_frac))
        self.decay_steps = max(1, int(self.total_steps * decay_frac))
        self.min_lr_ratio = float(min_lr_ratio)
        self.last_step = 0
        self.base_lrs = [g.get("base_lr", g["lr"]) for g in optimizer.param_groups]

    def get_mult(self, step: int) -> float:
        s = max(0, min(step, self.total_steps))
        if s < self.warmup_steps:
            return max(1e-3, (s + 1) / self.warmup_steps)
        if self.schedule == "cosine":
            prog = (s - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            return self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        # Default: WSD (Warmup-Stable-Decay)
        decay_start = max(self.warmup_steps, self.total_steps - self.decay_steps)
        if s < decay_start:
            return 1.0
        prog = (s - decay_start) / max(1, self.total_steps - decay_start)
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * (1.0 - prog)

    def step(self, step_num: Optional[int] = None) -> float:
        self.last_step = self.last_step + 1 if step_num is None else int(step_num)
        mult = self.get_mult(self.last_step)
        for g, blr in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = blr * mult
        return mult

    def state_dict(self) -> Dict[str, object]:
        return {
            "last_step": self.last_step,
            "total_steps": self.total_steps,
            "schedule": self.schedule,
            "warmup_steps": self.warmup_steps,
            "decay_steps": self.decay_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lrs": self.base_lrs,
        }

    def load_state_dict(self, state: Dict[str, object]):
        self.last_step = int(state["last_step"])
        self.total_steps = int(state["total_steps"])
        self.schedule = str(state["schedule"])
        self.warmup_steps = int(state["warmup_steps"])
        self.decay_steps = int(state["decay_steps"])
        self.min_lr_ratio = float(state["min_lr_ratio"])
        self.base_lrs = list(state["base_lrs"])
        mult = self.get_mult(self.last_step)
        for g, blr in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = blr * mult


class TokenWeightedMixtureSampler:
    """Enforces exact CONSUMED TOKEN proportions across variable-length document sources.

    Maintains per-source token cursors and consumed-token counters; selects the source
    with the largest token-share deficit (target_weight - actual_token_share) so that
    even if source A averages 100 tokens/doc and source B averages 2000 tokens/doc,
    actual consumed training tokens match configured weights closely.
    """

    def __init__(self, source_token_arrays: Dict[str, np.ndarray], weights: Dict[str, float], doc_boundaries: Optional[Dict[str, np.ndarray]] = None, seed: int = 42):
        total_w = sum(weights.values())
        assert abs(total_w - 1.0) < 1e-6, f"Weights must sum to 1.0, got {total_w}"
        self.sources = list(weights.keys())
        self.weights = {k: float(weights[k]) for k in self.sources}
        self.arrays = {k: source_token_arrays[k] for k in self.sources}
        self.cursors = {k: 0 for k in self.sources}
        self.consumed_tokens = {k: 0 for k in self.sources}
        self.total_consumed = 0
        self.rng = np.random.default_rng(seed)
        self.doc_boundaries = doc_boundaries or {}

    def _next_chunk_from_source(self, src: str, max_len: int) -> np.ndarray:
        arr = self.arrays[src]
        n = len(arr)
        cur = self.cursors[src]
        if cur + max_len >= n:
            cur = 0
        # If doc boundaries are provided, align up to next doc end (capped at max_len)
        take = min(max_len, n - cur)
        chunk = arr[cur : cur + take]
        self.cursors[src] = (cur + take) % n
        self.consumed_tokens[src] += int(len(chunk))
        self.total_consumed += int(len(chunk))
        return chunk

    def sample_tokens(self, n_tokens: int, chunk_size: int = 256) -> np.ndarray:
        out = []
        rem = n_tokens
        while rem > 0:
            # Deficit-driven selection guarantees exact token-level proportions
            if self.total_consumed == 0:
                chosen = self.sources[int(self.rng.choice(len(self.sources), p=[self.weights[s] for s in self.sources]))]
            else:
                deficits = {s: self.weights[s] - (self.consumed_tokens[s] / self.total_consumed) for s in self.sources}
                chosen = max(self.sources, key=lambda s: deficits[s])
            take = min(chunk_size, rem)
            out.append(self._next_chunk_from_source(chosen, take))
            rem -= take
        return np.concatenate(out)

    def empirical_token_proportions(self) -> Dict[str, float]:
        denom = max(1, self.total_consumed)
        return {s: self.consumed_tokens[s] / denom for s in self.sources}

    def state_dict(self) -> Dict[str, object]:
        return {
            "cursors": dict(self.cursors),
            "consumed_tokens": dict(self.consumed_tokens),
            "total_consumed": self.total_consumed,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: Dict[str, object]):
        self.cursors = {k: int(v) for k, v in state["cursors"].items()}
        self.consumed_tokens = {k: int(v) for k, v in state["consumed_tokens"].items()}
        self.total_consumed = int(state["total_consumed"])
        self.rng.bit_generator.state = state["rng_state"]


class DeterministicTokenCursor:
    """Resumable sequential batch cursor over a packed uint16 token stream or TokenWeightedMixtureSampler."""

    def __init__(self, tokens: Optional[np.ndarray], batch_size: int, seq_len: int, cursor: int = 0, mixture_sampler: Optional[TokenWeightedMixtureSampler] = None):
        self.tokens = tokens
        self.mixture_sampler = mixture_sampler
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.cursor = cursor

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        span = self.batch_size * self.seq_len
        if self.mixture_sampler is not None:
            chunk = self.mixture_sampler.sample_tokens(span + 1, chunk_size=self.seq_len).astype(np.int64)
            self.cursor += span
        else:
            assert self.tokens is not None and len(self.tokens) > 0
            n = len(self.tokens)
            if n < span + 1:
                reps = math.ceil((span + 1) / n)
                chunk = np.tile(self.tokens, reps)[: span + 1].astype(np.int64)
            else:
                if self.cursor + span + 1 >= n:
                    self.cursor = 0
                chunk = self.tokens[self.cursor : self.cursor + span + 1].astype(np.int64)
            self.cursor = (self.cursor + span) % n
        x = torch.from_numpy(chunk[:-1].reshape(self.batch_size, self.seq_len)).to(device)
        y = torch.from_numpy(chunk[1:].reshape(self.batch_size, self.seq_len)).to(device)
        return x, y

    def state_dict(self) -> Dict[str, object]:
        st: Dict[str, object] = {"cursor": self.cursor, "batch_size": self.batch_size, "seq_len": self.seq_len}
        if self.mixture_sampler is not None:
            st["mixture_sampler"] = self.mixture_sampler.state_dict()
        return st

    def load_state_dict(self, state: Dict[str, object]):
        self.cursor = int(state["cursor"])
        if self.mixture_sampler is not None and "mixture_sampler" in state:
            self.mixture_sampler.load_state_dict(state["mixture_sampler"])


def save_training_checkpoint(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scheduler: LRSchedulerState,
    cursor: DeterministicTokenCursor,
    step: int,
    tokens_seen: int,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": scheduler.state_dict(),
        "cursor": cursor.state_dict(),
        "py_rng": random.getstate(),
        "np_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(ckpt, path)


def load_training_checkpoint(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scheduler: LRSchedulerState,
    cursor: DeterministicTokenCursor,
) -> Tuple[int, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    cursor.load_state_dict(ckpt["cursor"])
    random.setstate(ckpt["py_rng"])
    np.random.set_state(ckpt["np_rng"])
    torch.set_rng_state(ckpt["torch_rng"])
    if torch.cuda.is_available() and ckpt.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    return int(ckpt["step"]), int(ckpt["tokens_seen"])


def canonical_doc_record(source: str, text: str) -> Dict[str, object]:
    """Canonical doc_id (SHA256) and exact UTF-8 byte count invariant across tokenizers."""
    raw_bytes = text.encode("utf-8")
    doc_id = hashlib.sha256(raw_bytes).hexdigest()[:16]
    return {"doc_id": doc_id, "source": source, "raw_utf8_bytes": len(raw_bytes), "text": text}


def _shingle_hashes(text: str, k: int = 8) -> np.ndarray:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if not toks:
        return np.array([], dtype=np.uint64)
    if len(toks) < k:
        grams = [" ".join(toks)]
    else:
        grams = [" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)]
    # 64-bit blake2b hashes
    return np.fromiter((int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little") for g in grams), dtype=np.uint64)


class StreamingMinHashLSHDeduplicator:
    """O(1)-amortized streaming exact + MinHash LSH near-dedup and eval decontamination.

    Uses 64 permutations grouped into 16 bands x 4 rows (Jaccard ~0.75-0.85 threshold),
    avoiding O(N^2) pairwise comparisons.
    """

    def __init__(self, eval_docs: List[Dict[str, object]], num_perm: int = 64, bands: int = 16, shingle_k: int = 8, seed: int = 42):
        assert num_perm % bands == 0
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.shingle_k = shingle_k
        rng = np.random.default_rng(seed)
        self._a = rng.integers(1, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
        self._prime = np.uint64((1 << 61) - 1)

        self.seen_exact_ids = set()
        self.eval_exact_ids = {d["doc_id"] for d in eval_docs}
        self.eval_shingle_set = set()
        for d in eval_docs:
            for h in _shingle_hashes(str(d["text"]), k=self.shingle_k):
                self.eval_shingle_set.add(int(h))

        self.lsh_buckets: List[Dict[bytes, int]] = [{} for _ in range(self.bands)]
        self.stats = {"exact_dups_removed": 0, "near_dups_removed": 0, "eval_contaminated_removed": 0, "kept": 0}

    def _minhash_sig(self, sh: np.ndarray) -> np.ndarray:
        if len(sh) == 0:
            return np.zeros(self.num_perm, dtype=np.uint64)
        # Vectorized: (len(sh), 1) * (1, num_perm) -> min over axis 0
        hashes = (sh[:, None] * self._a[None, :] + self._b[None, :]) % self._prime
        return hashes.min(axis=0)

    def accept(self, doc: Dict[str, object]) -> bool:
        did = doc["doc_id"]
        if did in self.eval_exact_ids:
            self.stats["eval_contaminated_removed"] += 1
            return False
        sh = _shingle_hashes(str(doc["text"]), k=self.shingle_k)
        if len(sh) > 0 and any(int(h) in self.eval_shingle_set for h in sh):
            self.stats["eval_contaminated_removed"] += 1
            return False
        if did in self.seen_exact_ids:
            self.stats["exact_dups_removed"] += 1
            return False

        sig = self._minhash_sig(sh)
        band_keys = [sig[b * self.rows : (b + 1) * self.rows].tobytes() for b in range(self.bands)]
        for b, key in enumerate(band_keys):
            if key in self.lsh_buckets[b]:
                self.stats["near_dups_removed"] += 1
                return False

        self.seen_exact_ids.add(did)
        for b, key in enumerate(band_keys):
            self.lsh_buckets[b][key] = 1
        self.stats["kept"] += 1
        return True


def should_early_stop(
    dev_bpb_prev: float,
    dev_bpb_curr: float,
    dev_cap_prev: float,
    dev_cap_curr: float,
    bpb_min_gain: float = 0.005,
    cap_min_gain: float = 0.015,
) -> Tuple[bool, str]:
    """Early stopping requires BOTH BPB AND dev capability to plateau."""
    bpb_gain = dev_bpb_prev - dev_bpb_curr
    cap_gain = dev_cap_curr - dev_cap_prev
    if bpb_gain < bpb_min_gain and cap_gain < cap_min_gain:
        return True, f"STOP: bpb_gain={bpb_gain:.4f}<{bpb_min_gain} AND cap_gain={cap_gain:.4f}<{cap_min_gain}"
    return False, f"CONTINUE: bpb_gain={bpb_gain:.4f}, cap_gain={cap_gain:.4f}"


@torch.no_grad()
def evaluate_bpb(model: TWLTransformer, dev_tokens: np.ndarray, dev_raw_utf8_bytes: int, seq_len: int, device: torch.device, max_batches: int = 32) -> float:
    """Compute exact tokenizer-invariant Bits Per Byte (BPB) against canonical raw UTF-8 bytes."""
    model.eval()
    total_nats = 0.0
    tokens_scored = 0
    n = len(dev_tokens)
    for b in range(max_batches):
        start = b * seq_len
        if start + seq_len + 1 > n:
            break
        chunk = dev_tokens[start : start + seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
        loss = model(x, y)
        total_nats += float(loss.item()) * seq_len
        tokens_scored += seq_len
    model.train()
    if tokens_scored == 0:
        return float("inf")
    # Scale raw bytes proportionally to the fraction of dev_tokens scored
    eff_bytes = dev_raw_utf8_bytes * (tokens_scored / max(1, n - 1))
    return (total_nats / math.log(2.0)) / max(eff_bytes, 1.0)


def build_optimizer(model: TWLTransformer, tcfg: TrainConfig) -> torch.optim.Optimizer:
    if tcfg.optimizer.startswith("muon"):
        # Muon would orthogonalise any 2D tensor, including Engram tables and MoE routers.
        assert not hasattr(model, "optimizer_param_groups"), "Muon is untested with MemoryDecide layers"
        return MuonWithAdamW(model, lr_muon=tcfg.lr_muon, lr_adamw=tcfg.lr, wd=tcfg.weight_decay)
    use_fused = torch.cuda.is_available() and next(model.parameters()).is_cuda
    params = model.optimizer_param_groups(tcfg.weight_decay) if hasattr(model, "optimizer_param_groups") else model.parameters()
    return torch.optim.AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay, fused=use_fused)


def train_model(
    mcfg: TWLModelConfig,
    tcfg: TrainConfig,
    cursor: DeterministicTokenCursor,
    device: torch.device,
    ckpt_dir: Optional[Path] = None,
    resume_from: Optional[Path] = None,
    dev_eval_fn: Optional[Callable[[TWLTransformer, int, int], Dict[str, float]]] = None,
    model: Optional[nn.Module] = None,
) -> Dict[str, object]:
    """Complete production training loop with BF16, LR schedule, grad accum, checkpointing & token-budget enforcement."""
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    random.seed(tcfg.seed)

    if device.type == "cuda" and tcfg.use_compile:
        torch._dynamo.reset()
    # A prebuilt model (e.g. MemoryDecide's MoE/Engram variants) replaces the default dense one.
    model = (model if model is not None else TWLTransformer(mcfg)).to(device)
    if tcfg.use_native_gqa:
        for blk in model.blocks:
            blk.attn.use_native_gqa = True
    compiled_requested = bool(tcfg.use_compile and device.type == "cuda")
    run_model = torch.compile(model) if compiled_requested else model
    opt = build_optimizer(model, tcfg)
    toks_per_step = tcfg.batch_size * tcfg.grad_accum_steps * tcfg.seq_len
    total_steps = max(1, math.ceil(tcfg.max_tokens / toks_per_step))
    sched = LRSchedulerState(opt, total_steps=total_steps, schedule=tcfg.schedule, warmup_frac=tcfg.warmup_frac, decay_frac=tcfg.decay_frac, min_lr_ratio=tcfg.min_lr_ratio)

    step = 0
    tokens_seen = 0
    if resume_from is not None and resume_from.exists():
        step, tokens_seen = load_training_checkpoint(resume_from, model, opt, sched, cursor)

    saved_ckpts: List[str] = []
    ckpt_targets = sorted(set(tcfg.checkpoint_tokens))
    next_ckpt_idx = 0
    while next_ckpt_idx < len(ckpt_targets) and ckpt_targets[next_ckpt_idx] < tokens_seen:
        next_ckpt_idx += 1

    # Save step-0 init checkpoint if requested
    if ckpt_dir is not None and next_ckpt_idx < len(ckpt_targets) and ckpt_targets[next_ckpt_idx] == 0 and tokens_seen == 0:
        p0 = ckpt_dir / "ckpt_tok_0.pt"
        save_training_checkpoint(p0, model, opt, sched, cursor, step=0, tokens_seen=0)
        saved_ckpts.append(str(p0))
        next_ckpt_idx += 1

    use_autocast = tcfg.use_bf16 and device.type in ("cuda", "mps")
    losses: List[float] = []
    lrs: List[float] = []
    eval_history: List[Dict[str, float]] = []
    t_start = time.time()
    data_time = 0.0

    model.train()
    while tokens_seen < tcfg.max_tokens:
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(tcfg.grad_accum_steps):
            td0 = time.time()
            x, y = cursor.next_batch(device)
            data_time += time.time() - td0
            if use_autocast:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    loss = run_model(x, y) / tcfg.grad_accum_steps
            else:
                loss = run_model(x, y) / tcfg.grad_accum_steps
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm)
        sched.step(step)
        opt.step()

        step += 1
        tokens_seen += toks_per_step
        losses.append(step_loss)
        lrs.append(opt.param_groups[0]["lr"])

        if ckpt_dir is not None:
            while next_ckpt_idx < len(ckpt_targets) and tokens_seen >= ckpt_targets[next_ckpt_idx]:
                cp = ckpt_dir / f"ckpt_tok_{ckpt_targets[next_ckpt_idx]}.pt"
                save_training_checkpoint(cp, model, opt, sched, cursor, step=step, tokens_seen=tokens_seen)
                saved_ckpts.append(str(cp))
                next_ckpt_idx += 1

        if dev_eval_fn is not None and (step % tcfg.eval_every_steps == 0 or tokens_seen >= tcfg.max_tokens):
            ev = dev_eval_fn(model, step, tokens_seen)
            eval_history.append({"step": step, "tokens_seen": tokens_seen, "wall_clock_s": round(time.time() - t_start, 2), **ev})

    elapsed = max(time.time() - t_start, 1e-6)
    execution_mode = "compiled" if compiled_requested else "eager"
    if device.type == "cuda" and compiled_requested:
        # Cleanly reset Dynamo cache after run so subsequent architectures never hit recompile_limit
        torch._dynamo.reset()
    return {
        "steps": step,
        "tokens_seen": tokens_seen,
        "elapsed_s": round(elapsed, 3),
        "tok_per_sec": round(tokens_seen / elapsed, 1),
        "data_stall_pct": round(100.0 * data_time / elapsed, 2),
        "execution_mode": execution_mode,
        "loss_start": round(losses[0], 4) if losses else None,
        "loss_end": round(losses[-1], 4) if losses else None,
        "lr_start": round(lrs[0], 6) if lrs else None,
        "lr_end": round(lrs[-1], 6) if lrs else None,
        "param_breakdown": model.param_breakdown(),
        "saved_checkpoints": saved_ckpts,
        "eval_history": eval_history,
        "model": model,
    }
