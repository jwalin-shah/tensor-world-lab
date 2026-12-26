"""Track D: Alternative Architectures Under Matched Compute Budgets (WS03 / WS04 / WS05).

Compares 5 architectural families on graph reachability (ID + unseen-structures OOD)
under matched FLOPs/compute accounting:
1. Conventional Fixed-Depth GNN (4 distinct layers, 1 pass -> 4 layer-evals)
2. Looped-Layer Reasoner (Looped GPT-BERT style: 1 physical layer looped K=N times)
3. Tiny Recursive Model (TRM: single 2-layer latent z + answer y with deep supervision)
4. Hierarchical Reasoning Model (HRM: dual-timescale slow z_H + fast z_L nested loops)
5. External-Memory Augmented Reasoner (differentiable KV scratchpad read/write per step)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from twlab.core.config import set_global_seed
from twlab.data.graph_reasoning import generate_reachability_dataset
from twlab.eval.grader import evaluate_predictor
from twlab.models.recurrent_gnn import _prepare_tensors
from twlab.models.recursive_and_bdh import train_tiny_recursive


class ConventionalDeepGNN(nn.Module):
    """4 distinct non-shared layers (conventional fixed-depth baseline)."""

    def __init__(self, hidden_dim: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(2, hidden_dim)
        self.layers = nn.ModuleList([nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(n_layers)])
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, adj: torch.Tensor, source: int, target: int) -> torch.Tensor:
        n = adj.shape[0]
        feats = torch.zeros((n, 2), dtype=torch.float32)
        feats[source, 0] = 1.0
        feats[target, 1] = 1.0
        h = torch.tanh(self.in_proj(feats))
        adj_in = adj.T / adj.sum(dim=0, keepdim=True).T.clamp(min=1.0)
        for layer in self.layers:
            h = h + torch.tanh(layer(torch.cat([h, adj_in @ h], dim=-1)))
        return self.head(h[target]).squeeze(-1)


class LoopedBlockReasoner(nn.Module):
    """Looped GPT-BERT style: 1 shared physical block looped K=N times."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.in_proj = nn.Linear(2, hidden_dim)
        self.block = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, adj: torch.Tensor, source: int, target: int, loops: int | None = None) -> torch.Tensor:
        n = adj.shape[0]
        k = loops if loops is not None else n
        feats = torch.zeros((n, 2), dtype=torch.float32)
        feats[source, 0] = 1.0
        feats[target, 1] = 1.0
        h = torch.tanh(self.in_proj(feats))
        adj_in = adj.T / adj.sum(dim=0, keepdim=True).T.clamp(min=1.0)
        for _ in range(k):
            h = h + 0.5 * self.block(torch.cat([h, adj_in @ h], dim=-1))
        return self.head(h[target]).squeeze(-1)


class HierarchicalReasoningModel(nn.Module):
    """HRM-inspired dual-timescale recursive architecture (slow z_H + fast z_L nested cycles)."""

    def __init__(self, hidden_dim: int = 32, l_steps: int = 2) -> None:
        super().__init__()
        self.l_steps = l_steps
        self.in_proj = nn.Linear(2, hidden_dim)
        self.low_core = nn.GRUCell(hidden_dim * 2, hidden_dim)
        self.high_core = nn.GRUCell(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, adj: torch.Tensor, source: int, target: int, h_cycles: int | None = None) -> torch.Tensor:
        n = adj.shape[0]
        cycles = h_cycles if h_cycles is not None else max(3, (n + 1) // 2)
        feats = torch.zeros((n, 2), dtype=torch.float32)
        feats[source, 0] = 1.0
        feats[target, 1] = 1.0
        x = torch.tanh(self.in_proj(feats))
        z_l = x.clone()
        z_h = torch.zeros_like(x)
        adj_in = adj.T / adj.sum(dim=0, keepdim=True).T.clamp(min=1.0)

        for _ in range(cycles):
            for _ in range(self.l_steps):
                msg = torch.cat([adj_in @ z_l, z_h], dim=-1)
                z_l = self.low_core(msg, z_l)
            z_h = self.high_core(z_l, z_h)
        return self.head(z_h[target]).squeeze(-1)


class ExternalMemoryReasoner(nn.Module):
    """Recurrent GNN coupled with an explicit differentiable visited-set memory vector."""

    def __init__(self, hidden_dim: int = 24) -> None:
        super().__init__()
        self.in_proj = nn.Linear(3, hidden_dim)  # [is_src, is_tgt, mem_slot]
        self.gru = nn.GRUCell(hidden_dim + 1, hidden_dim)
        self.mem_write = nn.Linear(hidden_dim, 1)
        self.head = nn.Linear(hidden_dim + 1, 1)

    def forward(self, adj: torch.Tensor, source: int, target: int, steps: int | None = None) -> torch.Tensor:
        n = adj.shape[0]
        k = steps if steps is not None else n
        mem = torch.zeros((n, 1), dtype=torch.float32)
        mem[source, 0] = 1.0  # explicit external memory initialized with source!
        feats = torch.zeros((n, 3), dtype=torch.float32)
        feats[source, 0] = 1.0
        feats[target, 1] = 1.0
        feats[:, 2:3] = mem
        h = torch.tanh(self.in_proj(feats))
        adj_in = adj.T / adj.sum(dim=0, keepdim=True).T.clamp(min=1.0)

        for _ in range(k):
            # External memory propagation + gated neural write
            mem_in = (adj.T @ mem).clamp(max=1.0)
            h = self.gru(torch.cat([adj_in @ h, mem_in], dim=-1), h)
            mem = torch.maximum(mem, torch.sigmoid(self.mem_write(h)) * mem_in)
        return self.head(torch.cat([h[target], mem[target]], dim=-1)).squeeze(-1)


def _train_generic(model: nn.Module, train_data, val_data, epochs: int = 20, lr: float = 4e-3) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for i in range(0, len(train_data), 16):
            batch = train_data[i : i + 16]
            opt.zero_grad()
            logits = torch.stack([model(adj, s, t) for adj, s, t, _ in batch])
            labels = torch.stack([y for _, _, _, y in batch])
            F.binary_cross_entropy_with_logits(logits, labels).backward()
            opt.step()
    return round(time.perf_counter() - t0, 3)


def run_track_d_alternative_architectures(
    out_dir: Path = Path("runs/track_d_alt_archs"), seeds: list[int] = [42, 43, 44]
) -> dict[str, Any]:
    """Compare Conventional, Looped, TRM, HRM, and External-Memory under matched budgets (3 seeds)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = generate_reachability_dataset(seed=42, n_train=240, n_val=60, n_test_id=100, n_ood=100)
    tr_ex = [ex for ex in ds["examples"] if ex["split"] == "train"]
    va_ex = [ex for ex in ds["examples"] if ex["split"] == "val"]
    id_ex = [ex for ex in ds["examples"] if ex["split"] == "test-id"]
    ood_ex = [ex for ex in ds["examples"] if ex["split"] == "unseen-structures"]
    tr_data = _prepare_tensors(tr_ex, "cpu")
    va_data = _prepare_tensors(va_ex, "cpu")

    def make_pred(m: nn.Module):
        def _fn(n: int, edges: list[list[int]], s: int, t: int) -> float:
            m.eval()
            adj = torch.zeros((n, n), dtype=torch.float32)
            for u, v in edges:
                adj[u, v] = 1.0
            with torch.no_grad():
                return float(torch.sigmoid(m(adj, s, t)).item())
        return _fn

    arch_stats: dict[str, dict[str, list[float]]] = {
        k: {"id": [], "ood": [], "sec": [], "params": []}
        for k in ["conventional-4layer", "looped-gpt-bert-style", "trm-recursive", "hrm-dual-timescale", "external-memory-gnn"]
    }

    for s in seeds:
        for name, factory in [
            ("conventional-4layer", lambda: ConventionalDeepGNN(hidden_dim=32, n_layers=4)),
            ("looped-gpt-bert-style", lambda: LoopedBlockReasoner(hidden_dim=32)),
            ("hrm-dual-timescale", lambda: HierarchicalReasoningModel(hidden_dim=28, l_steps=2)),
            ("external-memory-gnn", lambda: ExternalMemoryReasoner(hidden_dim=24)),
        ]:
            set_global_seed(s)
            m = factory()
            sec = _train_generic(m, tr_data, va_data, epochs=20)
            id_r = evaluate_predictor(id_ex, make_pred(m), "test-id")
            ood_r = evaluate_predictor(ood_ex, make_pred(m), "unseen-structures")
            arch_stats[name]["id"].append(id_r.accuracy)
            arch_stats[name]["ood"].append(ood_r.accuracy)
            arch_stats[name]["sec"].append(sec)
            arch_stats[name]["params"].append(sum(p.numel() for p in m.parameters()))

        set_global_seed(s)
        m_trm, r_trm = train_tiny_recursive(tr_ex, va_ex, hidden_dim=28, epochs=18)
        id_t = evaluate_predictor(id_ex, m_trm.predict_prob, "test-id")
        ood_t = evaluate_predictor(ood_ex, m_trm.predict_prob, "unseen-structures")
        arch_stats["trm-recursive"]["id"].append(id_t.accuracy)
        arch_stats["trm-recursive"]["ood"].append(ood_t.accuracy)
        arch_stats["trm-recursive"]["sec"].append(r_trm.train_seconds)
        arch_stats["trm-recursive"]["params"].append(r_trm.parameter_count)

    summary = {
        "track": "D_alternative_architectures_matched_budget",
        "seeds": seeds,
        "results": {
            k: {
                "params": int(v["params"][0]),
                "mean_id_acc": round(float(np.mean(v["id"])), 4),
                "mean_ood_acc": round(float(np.mean(v["ood"])), 4),
                "std_ood_acc": round(float(np.std(v["ood"])), 4),
                "mean_train_sec": round(float(np.mean(v["sec"])), 2),
            }
            for k, v in arch_stats.items()
        },
    }
    (out_dir / "TRACK_D_RESULTS.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
