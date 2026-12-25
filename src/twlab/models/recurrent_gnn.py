"""Minimal trainable recurrent graph neural baseline for reachability.

Uses shared-weight GRU message passing for K recurrent steps. Designed to be:
- Fast on CPU and Apple Silicon MPS (seconds for smoke tests).
- Transparent in tensor shapes and parameter counts.
- Scientifically illuminating: succeeds in-distribution (small graphs) while
  exposing depth-generalization limits when path lengths exceed recurrent steps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class RecurrentGraphReasoner(nn.Module):
    """Shared-weight recurrent message-passing network for source->target reachability."""

    def __init__(self, hidden_dim: int = 32, num_steps: int = 4) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_steps = num_steps
        # Input node features: [is_source, is_target]
        self.input_proj = nn.Linear(2, hidden_dim)
        self.msg_fwd = nn.Linear(hidden_dim, hidden_dim)
        self.msg_rev = nn.Linear(hidden_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim * 2, hidden_dim)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, adj: torch.Tensor, source: int, target: int, steps: int | None = None
    ) -> torch.Tensor:
        """Compute reachability logit for a single directed graph.

        Args:
            adj: [N, N] float tensor where adj[u, v] = 1 iff edge u -> v exists.
            source: source node index.
            target: target node index.
            steps: optional override for recurrent rollout steps.
        """
        n = adj.shape[0]
        device = adj.device
        feats = torch.zeros((n, 2), dtype=torch.float32, device=device)
        feats[source, 0] = 1.0
        feats[target, 1] = 1.0

        h = torch.tanh(self.input_proj(feats))  # [N, H]
        # Normalized incoming (adj^T) and outgoing (adj) message aggregation
        in_deg = adj.sum(dim=0, keepdim=True).T.clamp(min=1.0)
        out_deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
        adj_in = adj.T / in_deg
        adj_out = adj / out_deg

        k = steps if steps is not None else self.num_steps
        for _ in range(k):
            m_fwd = adj_in @ self.msg_fwd(h)  # messages flowing along u -> v
            m_rev = adj_out @ self.msg_rev(h)  # reverse structural context
            msg = torch.cat([m_fwd, m_rev], dim=-1)  # [N, 2H]
            h = self.gru(msg, h)  # [N, H]

        return self.readout(h[target]).squeeze(-1)

    def predict_prob(
        self, num_nodes: int, edges: list[list[int]], source: int, target: int, device: str = "cpu"
    ) -> float:
        self.eval()
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)
        for u, v in edges:
            adj[u, v] = 1.0
        with torch.no_grad():
            logit = self.forward(adj, source, target)
            return float(torch.sigmoid(logit).item())

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class TrainSummary:
    epochs: int
    final_train_loss: float
    best_val_acc: float
    train_seconds: float
    parameter_count: int


def _prepare_tensors(
    examples: list[dict[str, Any]], device: str
) -> list[tuple[torch.Tensor, int, int, torch.Tensor]]:
    prepared = []
    for ex in examples:
        n = ex["num_nodes"]
        adj = torch.zeros((n, n), dtype=torch.float32, device=device)
        for u, v in ex["edges"]:
            adj[u, v] = 1.0
        label = torch.tensor(1.0 if ex["reachable"] else 0.0, dtype=torch.float32, device=device)
        prepared.append((adj, ex["source"], ex["target"], label))
    return prepared


def train_recurrent_reasoner(
    train_examples: list[dict[str, Any]],
    val_examples: list[dict[str, Any]],
    *,
    hidden_dim: int = 32,
    num_steps: int = 4,
    epochs: int = 25,
    lr: float = 3e-3,
    batch_size: int = 16,
    device: str = "cpu",
) -> tuple[RecurrentGraphReasoner, TrainSummary]:
    """Train RecurrentGraphReasoner with deterministic mini-batching."""
    model = RecurrentGraphReasoner(hidden_dim=hidden_dim, num_steps=num_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_data = _prepare_tensors(train_examples, device)
    val_data = _prepare_tensors(val_examples, device)

    start = time.perf_counter()
    best_val_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_loss = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i : i + batch_size]
            optimizer.zero_grad()
            logits = torch.stack([model(adj, s, t) for adj, s, t, _ in batch])
            labels = torch.stack([y for _, _, _, y in batch])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
        final_loss = total_loss / max(len(train_data), 1)

        # Validation accuracy
        model.eval()
        correct = 0
        with torch.no_grad():
            for adj, s, t, y in val_data:
                pred = 1.0 if torch.sigmoid(model(adj, s, t)).item() >= 0.5 else 0.0
                if pred == float(y.item()):
                    correct += 1
        val_acc = correct / max(len(val_data), 1)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    elapsed = time.perf_counter() - start
    return model, TrainSummary(
        epochs=epochs,
        final_train_loss=final_loss,
        best_val_acc=best_val_acc,
        train_seconds=elapsed,
        parameter_count=model.parameter_count(),
    )
