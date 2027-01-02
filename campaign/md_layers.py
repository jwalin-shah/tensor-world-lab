#!/usr/bin/env python3
"""MemoryDecide layers: routed experts (MoE) and hashed n-gram memory (Engram).

Both drop into the wave 1 transformer from twl_trainer.py; attention, norms, RoPE and the
training loop are reused unchanged. See the MemoryDecide proposal for the experiment design.

Engram follows the DeepSeek Engram paper in outline:
  - at each position, hash the last n tokens (n in `orders`) with `heads` independent hashes,
    each into its own table (prime row count, so the modulus mixes all bits);
  - concatenate the rows, project to d_model as a key and a value;
  - gate = sigmoid(RMSNorm(h) . RMSNorm(key) / sqrt(d)), so memory that disagrees with the
    context is shrunk towards 0;
  - add gate * value plus a zero-initialised causal depthwise conv of it to the residual stream.
  Left out: the paper's tokenizer-compression (normalised token ids).

Intervention switches (used after training): Engram.enabled, Engram.shuffle_rows(),
Engram.track (row-hit counts), MoEFFN.mask (disable experts), MoEFFN.track (routing counts).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from twl_trainer import GQACausalAttention, RMSNorm, SwiGLU, TWLModelConfig, precompute_rope


def next_prime(n: int) -> int:
    def is_prime(k: int) -> bool:
        if k < 2:
            return False
        if k % 2 == 0:
            return k == 2
        r = int(k ** 0.5)
        return all(k % f for f in range(3, r + 1, 2))

    n = max(2, int(n))
    while not is_prime(n):
        n += 1
    return n


@dataclass
class MDConfig(TWLModelConfig):
    n_experts: int = 0            # 0 = dense feed-forward
    top_k: int = 1
    moe_aux_weight: float = 0.01
    engram_layers: Tuple[int, ...] = ()   # block indices an Engram is inserted BEFORE
    engram_table_params: int = 0          # total table parameters across all Engram layers
    engram_dim: int = 64                  # width of one table row
    engram_orders: Tuple[int, ...] = (2, 3)
    engram_heads: int = 2
    engram_seed: int = 1234


class MoEFFN(nn.Module):
    """Top-k routed SwiGLU experts with a Switch-style load-balancing loss.

    Expert weights are stacked ([E, d, 2*d_ff] and [E, d_ff, d]) so that on CUDA all experts run
    in two grouped matmuls with no host sync, and the whole model can be compiled. On CPU a
    per-expert loop computes the same thing (tests compare the two paths).
    """

    def __init__(self, cfg: MDConfig):
        super().__init__()
        E, d, f = cfg.n_experts, cfg.d_model, cfg.d_ff
        self.n_experts, self.top_k, self.aux_weight = E, cfg.top_k, cfg.moe_aux_weight
        self.router = nn.Linear(d, E, bias=False)
        self.w12 = nn.Parameter(torch.randn(E, d, 2 * f) * 0.02)
        self.w3 = nn.Parameter(torch.randn(E, f, d) * 0.02)
        self.register_buffer("mask", torch.ones(E), persistent=False)
        self.aux = torch.zeros(())
        self.track = False
        self.counts = torch.zeros(E, dtype=torch.long)
        self.use_grouped = True

    def expert_params(self) -> int:
        return self.w12[0].numel() + self.w3[0].numel()

    def _experts_loop(self, xs, counts):
        ys, start = [], 0
        for e, n in enumerate(counts.tolist()):
            if n:
                a, b = (xs[start : start + n] @ self.w12[e].to(xs.dtype)).chunk(2, dim=-1)
                ys.append((F.silu(a) * b) @ self.w3[e].to(xs.dtype))
            start += n
        return torch.cat(ys) if ys else xs.new_zeros(0, self.w3.shape[-1])

    def _experts_grouped(self, xs, counts):
        offs = counts.cumsum(0).to(torch.int32)
        xb = xs.to(torch.bfloat16)
        a, b = torch._grouped_mm(xb, self.w12.to(torch.bfloat16), offs=offs).chunk(2, dim=-1)
        return torch._grouped_mm(F.silu(a) * b, self.w3.to(torch.bfloat16), offs=offs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        logits = self.router(flat).float().masked_fill(self.mask == 0, float("-inf"))
        probs = logits.softmax(-1)
        w, sel = probs.topk(self.top_k, dim=-1)
        if self.top_k > 1:
            w = w / w.sum(-1, keepdim=True)
        flat_sel = sel.reshape(-1)
        order = flat_sel.argsort(stable=True)          # (token, slot) pairs grouped by expert
        rows = order // self.top_k
        counts = torch.bincount(flat_sel, minlength=self.n_experts)
        xs = flat[rows]
        if self.use_grouped and xs.is_cuda:
            ys = self._experts_grouped(xs, counts)
        else:
            ys = self._experts_loop(xs, counts)
        out = torch.zeros(flat.shape, dtype=torch.float32, device=x.device)
        out.index_add_(0, rows, ys.float() * w.reshape(-1)[order].unsqueeze(-1))
        frac = F.one_hot(sel[:, 0], self.n_experts).float().mean(0)
        self.aux = self.aux_weight * self.n_experts * (frac * probs.mean(0)).sum()
        if self.track:
            self.counts += counts.cpu()
        return out.to(flat.dtype).view(B, T, C)


class Engram(nn.Module):
    def __init__(self, cfg: MDConfig, rows: int, seed: int):
        super().__init__()
        self.orders, self.heads, self.vocab = tuple(cfg.engram_orders), cfg.engram_heads, cfg.vocab_size
        self.rows = next_prime(rows)
        n_tables = len(self.orders) * self.heads
        self.tables = nn.ModuleList([nn.Embedding(self.rows, cfg.engram_dim) for _ in range(n_tables)])
        g = torch.Generator().manual_seed(seed)
        mult = torch.randint(1, 2**31 - 1, (n_tables, max(self.orders)), generator=g) | 1
        self.register_buffer("mult", mult)
        e = cfg.engram_dim * n_tables
        self.key = nn.Linear(e, cfg.d_model, bias=False)
        self.value = nn.Linear(e, cfg.d_model, bias=False)
        self.k_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.h_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.conv = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, groups=cfg.d_model, padding=3, bias=False)
        self.enabled = True
        self.track = False
        self.hits: Optional[List[torch.Tensor]] = None
        self.last_gate_mean = 0.0

    def zero_conv(self):
        nn.init.zeros_(self.conv.weight)

    def indices(self, idx: torch.Tensor) -> List[torch.Tensor]:
        """One [B, T] row-index tensor per table. Positions before the sequence start hash a pad id."""
        B, T = idx.shape
        pad = max(self.orders) - 1
        x = F.pad(idx.long(), (pad, 0), value=self.vocab)
        out, i = [], 0
        for n in self.orders:
            for _ in range(self.heads):
                acc = torch.zeros(B, T, dtype=torch.long, device=idx.device)
                for j in range(n):  # token t - j
                    acc = acc ^ (x[:, pad - j : pad - j + T] * self.mult[i, j])
                out.append(torch.remainder(acc, self.rows))
                i += 1
        return out

    def forward(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return h
        ids = self.indices(idx)
        if self.track:
            if self.hits is None:
                self.hits = [torch.zeros(self.rows, dtype=torch.long) for _ in ids]
            for k, t in enumerate(ids):
                self.hits[k] += torch.bincount(t.reshape(-1), minlength=self.rows).cpu()
        e = torch.cat([tab(t) for tab, t in zip(self.tables, ids)], dim=-1)
        d = h.shape[-1]
        gate = torch.sigmoid((self.h_norm(h) * self.k_norm(self.key(e))).sum(-1, keepdim=True) / math.sqrt(d))
        self.last_gate_mean = float(gate.detach().float().mean()) if self.track else self.last_gate_mean
        v = gate * self.value(e)
        T = h.shape[1]
        c = self.conv(v.transpose(1, 2))[..., :T].transpose(1, 2)
        return h + v + F.silu(c)

    @torch.no_grad()
    def shuffle_rows(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        for tab in self.tables:
            perm = torch.randperm(tab.weight.shape[0], generator=g).to(tab.weight.device)
            tab.weight.copy_(tab.weight[perm])


class MDBlock(nn.Module):
    def __init__(self, cfg: MDConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQACausalAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MoEFFN(cfg) if cfg.n_experts > 0 else SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        return x + self.mlp(self.ln2(x))


class MDTransformer(nn.Module):
    """Wave 1 transformer with optional MoE feed-forward and Engram memory."""

    def __init__(self, cfg: MDConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([MDBlock(cfg) for _ in range(cfg.n_layers)])
        self.engrams = nn.ModuleDict()
        if cfg.engram_layers and cfg.engram_table_params > 0:
            n_tables = len(cfg.engram_orders) * cfg.engram_heads
            rows = cfg.engram_table_params // (len(cfg.engram_layers) * n_tables * cfg.engram_dim)
            for li in cfg.engram_layers:
                assert 0 <= li < cfg.n_layers, li
                self.engrams[str(li)] = Engram(cfg, rows, seed=cfg.engram_seed + li)
        self.ln_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        for eg in self.engrams.values():
            eg.zero_conv()
        if cfg.tied_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def moe_layers(self) -> List[MoEFFN]:
        return [b.mlp for b in self.blocks if isinstance(b.mlp, MoEFFN)]

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        h = self.tok_emb(idx)
        for i, blk in enumerate(self.blocks):
            key = str(i)
            if key in self.engrams:
                h = self.engrams[key](h, idx)
            h = blk(h, self.cos, self.sin)
        logits = self.lm_head(self.ln_f(h))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))
        if self.training:
            for m in self.moe_layers():
                loss = loss + m.aux
        return loss

    def optimizer_param_groups(self, weight_decay: float) -> List[Dict]:
        """Engram tables get no weight decay (rarely hit rows would otherwise decay to 0)."""
        table_ids = {id(t.weight) for eg in self.engrams.values() for t in eg.tables}
        seen, decay, no_decay = set(), [], []
        for p in self.parameters():
            if id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            (no_decay if id(p) in table_ids else decay).append(p)
        groups = [{"params": decay, "weight_decay": weight_decay}]
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

    def param_breakdown(self) -> Dict[str, int]:
        uniq = {id(p): p for p in self.parameters()}
        total = sum(p.numel() for p in uniq.values())
        emb = self.tok_emb.weight.numel()
        vocab = emb if self.cfg.tied_embeddings else emb + self.lm_head.weight.numel()
        table = sum(t.weight.numel() for eg in self.engrams.values() for t in eg.tables)
        inactive = 0
        for m in self.moe_layers():
            per_expert = m.expert_params()
            inactive += (m.n_experts - m.top_k) * per_expert
        non_emb = total - vocab - table
        return {
            "total": total,
            "vocab": vocab,
            "engram_table": table,
            "non_emb": non_emb,
            "active_non_emb": non_emb - inactive,
            "active_total": total - table - inactive,
        }


def ffn_params(d_model: int, d_ff: int) -> int:
    return 3 * d_model * d_ff
