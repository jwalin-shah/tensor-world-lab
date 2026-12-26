"""Section 5: Reproducible Decoder-Only Transformer (10M, 30M, 125M) with Tied Embeddings, RoPE, RMSNorm, SwiGLU.

Provides exact parameter accounting split across embeddings, attention, MLP, and norms.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    name: str
    vocab_size: int = 8192
    d_model: int = 256
    n_layers: int = 10
    n_heads: int = 4
    d_ff: int = 704
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESET_CONFIGS: dict[str, TransformerConfig] = {
    # ~10.13M total params at vocab_size=8192
    "10m": TransformerConfig(
        name="twl-10m", vocab_size=8192, d_model=256, n_layers=10, n_heads=4, d_ff=704, max_seq_len=512
    ),
    # ~29.70M total params at vocab_size=8192
    "30m": TransformerConfig(
        name="twl-30m", vocab_size=8192, d_model=384, n_layers=15, n_heads=6, d_ff=1024, max_seq_len=1024
    ),
    # ~124.28M total params at vocab_size=8192
    "125m": TransformerConfig(
        name="twl-125m", vocab_size=8192, d_model=768, n_layers=16, n_heads=12, d_ff=2176, max_seq_len=2048
    ),
    # Tiny smoke-test config (~0.65M params) for fast CI/unit tests
    "smoke": TransformerConfig(
        name="twl-smoke", vocab_size=1024, d_model=128, n_layers=3, n_heads=4, d_ff=256, max_seq_len=128
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def _precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, n_heads, T, head_dim]
    t = x.shape[2]
    cos_t = cos[:t].unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
    sin_t = sin[:t].unsqueeze(0).unsqueeze(0)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos_t - x2 * sin_t
    out2 = x1 * sin_t + x2 * cos_t
    return torch.stack([out1, out2], dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, c))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class TWLTransformerLM(nn.Module):
    """Decoder-only Transformer LM with tied embeddings, RoPE, RMSNorm, and SwiGLU."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = _precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def parameter_accounting(self) -> dict[str, Any]:
        """Exact deduplicated parameter breakdown (respecting tied weights)."""
        seen: set[int] = set()
        buckets = {"embeddings": 0, "attention": 0, "mlp": 0, "norms": 0, "lm_head_untied": 0}
        for name, param in self.named_parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            n = param.numel()
            if "tok_emb" in name:
                buckets["embeddings"] += n
            elif "lm_head" in name:
                buckets["lm_head_untied"] += n
            elif ".attn." in name:
                buckets["attention"] += n
            elif ".mlp." in name:
                buckets["mlp"] += n
            else:
                buckets["norms"] += n

        total = sum(buckets.values())
        non_emb = total - buckets["embeddings"] - buckets["lm_head_untied"]
        return {
            "config_name": self.cfg.name,
            "vocab_size": self.cfg.vocab_size,
            "tie_embeddings": self.cfg.tie_embeddings,
            "total_params": total,
            "non_embedding_params": non_emb,
            "embedding_share_pct": round(100.0 * buckets["embeddings"] / max(total, 1), 2),
            "breakdown": buckets,
        }
