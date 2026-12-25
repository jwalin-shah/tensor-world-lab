"""WP-012: Alternative Neural Architectures for Recursive & Local Reasoning (WS03).

Implements three distinct mechanisms under the exact same graph reachability interface:
1. AdaptiveRecurrentReasoner: Shared-weight GRU message passing trained with randomized
   step budgets and evaluated with test-time depth scaling (K_test = N).
2. TinyRecursiveReasoner (TRM-inspired, Jolicoeur-Martineau 2025): Single 2-layer
   residual block iteratively refining latent state z and answer estimate y with
   deep supervision across outer refinement loops.
3. MiniBDHReasoner (BDH-inspired, Kosowski et al. 2025): Sparse positive ReLU neuron
   activations with fast Hebbian synaptic working-memory updates (sigma += rho * x x^T)
   over local graph interactions.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from twlab.models.recurrent_gnn import RecurrentGraphReasoner, _prepare_tensors


class TinyRecursiveReasoner(nn.Module):
    """TRM-inspired recursive latent + answer refinement network."""

    def __init__(self, hidden_dim: int = 32, inner_steps: int = 2, outer_loops: int = 4) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.inner_steps = inner_steps
        self.outer_loops = outer_loops

        self.in_proj = nn.Linear(2, hidden_dim)
        # Single tiny 2-layer recursive core (z_update + answer refinement)
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim)
        self.core = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.ans_head = nn.Linear(hidden_dim, 1)

    def forward_all_loops(
        self, adj: torch.Tensor, source: int, target: int, outer_loops: int | None = None
    ) -> list[torch.Tensor]:
        n = adj.shape[0]
        device = adj.device
        feats = torch.zeros((n, 2), dtype=torch.float32, device=device)
        feats[source, 0] = 1.0
        feats[target, 1] = 1.0

        x = torch.tanh(self.in_proj(feats))  # fixed input embedding
        z = torch.zeros_like(x)  # recursive latent state
        y = torch.zeros((n, 1), dtype=torch.float32, device=device)  # node answer state

        in_deg = adj.sum(dim=0, keepdim=True).T.clamp(min=1.0)
        adj_in = adj.T / in_deg

        loops = outer_loops if outer_loops is not None else self.outer_loops
        logits_per_loop: list[torch.Tensor] = []

        for _ in range(loops):
            for _ in range(self.inner_steps):
                nbr = adj_in @ self.msg_proj(z + x)
                z = z + self.core(torch.cat([x, z, nbr, torch.sigmoid(y)], dim=-1))
            y = self.ans_head(z)
            logits_per_loop.append(y[target, 0])
        return logits_per_loop

    def predict_prob(
        self,
        num_nodes: int,
        edges: list[list[int]],
        source: int,
        target: int,
        outer_loops: int | None = None,
        device: str = "cpu",
    ) -> float:
        self.eval()
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)
        for u, v in edges:
            adj[u, v] = 1.0
        loops = outer_loops if outer_loops is not None else max(num_nodes, self.outer_loops)
        with torch.no_grad():
            logits = self.forward_all_loops(adj, source, target, outer_loops=loops)
            return float(torch.sigmoid(logits[-1]).item())

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MiniBDHReasoner(nn.Module):
    """BDH-inspired sparse positive activation + Hebbian synaptic plasticity reasoner."""

    def __init__(self, hidden_dim: int = 32, num_steps: int = 6) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_steps = num_steps
        self.in_proj = nn.Linear(2, hidden_dim)
        self.exc_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.inh_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.hebbian_rate = nn.Parameter(torch.tensor(0.15))
        self.threshold = nn.Parameter(torch.tensor(0.1))
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(
        self, adj: torch.Tensor, source: int, target: int, steps: int | None = None
    ) -> torch.Tensor:
        n = adj.shape[0]
        device = adj.device
        feats = torch.zeros((n, 2), dtype=torch.float32, device=device)
        feats[source, 0] = 1.0
        feats[target, 1] = 1.0

        # Sparse positive neuron activations
        x = F.relu(self.in_proj(feats))  # [N, H]
        # Fast Hebbian working-memory synaptic matrix [H, H]
        sigma = torch.zeros((self.hidden_dim, self.hidden_dim), dtype=torch.float32, device=device)
        in_deg = adj.sum(dim=0, keepdim=True).T.clamp(min=1.0)
        adj_in = adj.T / in_deg

        k = steps if steps is not None else self.num_steps
        rate = torch.sigmoid(self.hebbian_rate) * 0.25
        for _ in range(k):
            nbr = adj_in @ x
            exc = self.exc_proj(nbr) + (nbr @ sigma)
            inh = self.inh_proj(x)
            # Integrate-and-fire sparse positive activation
            x_next = F.relu(x + exc - 0.3 * inh - self.threshold)
            # Normalize to prevent unbounded growth across arbitrary test-time steps
            x_next = x_next / (x_next.norm(dim=-1, keepdim=True).clamp(min=1.0))
            # Hebbian update: co-active pre/post features strengthen fast synapse
            delta = (nbr.T @ x_next) / max(n, 1)
            sigma = 0.85 * sigma + rate * delta
            x = x_next

        return self.readout(x[target]).squeeze(-1)

    def predict_prob(
        self,
        num_nodes: int,
        edges: list[list[int]],
        source: int,
        target: int,
        steps: int | None = None,
        device: str = "cpu",
    ) -> float:
        self.eval()
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)
        for u, v in edges:
            adj[u, v] = 1.0
        k = steps if steps is not None else max(num_nodes, self.num_steps)
        with torch.no_grad():
            return float(torch.sigmoid(self.forward(adj, source, target, steps=k)).item())

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class ArchTrainResult:
    model_name: str
    parameter_count: int
    train_seconds: float
    best_val_acc: float


def train_adaptive_recurrent(
    train_examples: list[dict[str, Any]],
    val_examples: list[dict[str, Any]],
    *,
    hidden_dim: int = 32,
    epochs: int = 25,
    lr: float = 3e-3,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[RecurrentGraphReasoner, ArchTrainResult]:
    """Train RecurrentGraphReasoner with randomized rollout depth for test-time scaling."""
    rng = random.Random(seed)
    model = RecurrentGraphReasoner(hidden_dim=hidden_dim, num_steps=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_data = _prepare_tensors(train_examples, device)
    val_data = _prepare_tensors(val_examples, device)

    start = time.perf_counter()
    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        for i in range(0, len(train_data), 16):
            batch = train_data[i : i + 16]
            optimizer.zero_grad()
            # Randomized step budget forces stable fixed-point dynamics!
            k = rng.randint(4, 10)
            logits = torch.stack([model(adj, s, t, steps=k) for adj, s, t, _ in batch])
            labels = torch.stack([y for _, _, _, y in batch])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for adj, s, t, y in val_data:
                pred = 1.0 if torch.sigmoid(model(adj, s, t, steps=adj.shape[0])).item() >= 0.5 else 0.0
                correct += int(pred == float(y.item()))
        val_acc = correct / max(len(val_data), 1)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, ArchTrainResult(
        model_name="adaptive-recurrent-gnn",
        parameter_count=model.parameter_count(),
        train_seconds=time.perf_counter() - start,
        best_val_acc=best_val,
    )


def train_tiny_recursive(
    train_examples: list[dict[str, Any]],
    val_examples: list[dict[str, Any]],
    *,
    hidden_dim: int = 32,
    epochs: int = 25,
    lr: float = 3e-3,
    device: str = "cpu",
) -> tuple[TinyRecursiveReasoner, ArchTrainResult]:
    """Train TinyRecursiveReasoner with TRM-style deep supervision across outer loops."""
    model = TinyRecursiveReasoner(hidden_dim=hidden_dim, inner_steps=2, outer_loops=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_data = _prepare_tensors(train_examples, device)
    val_data = _prepare_tensors(val_examples, device)

    start = time.perf_counter()
    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        for i in range(0, len(train_data), 16):
            batch = train_data[i : i + 16]
            optimizer.zero_grad()
            losses = []
            for adj, s, t, y in batch:
                loop_logits = model.forward_all_loops(adj, s, t, outer_loops=max(4, adj.shape[0]))
                # Deep supervision: supervise every refinement step with higher weight on later steps
                for idx, logit in enumerate(loop_logits):
                    weight = (idx + 1) / len(loop_logits)
                    losses.append(weight * F.binary_cross_entropy_with_logits(logit, y))
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for adj, s, t, y in val_data:
                logits = model.forward_all_loops(adj, s, t, outer_loops=adj.shape[0])
                pred = 1.0 if torch.sigmoid(logits[-1]).item() >= 0.5 else 0.0
                correct += int(pred == float(y.item()))
        val_acc = correct / max(len(val_data), 1)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, ArchTrainResult(
        model_name="tiny-recursive-trm",
        parameter_count=model.parameter_count(),
        train_seconds=time.perf_counter() - start,
        best_val_acc=best_val,
    )


def train_mini_bdh(
    train_examples: list[dict[str, Any]],
    val_examples: list[dict[str, Any]],
    *,
    hidden_dim: int = 32,
    epochs: int = 25,
    lr: float = 4e-3,
    device: str = "cpu",
) -> tuple[MiniBDHReasoner, ArchTrainResult]:
    """Train MiniBDHReasoner with sparse positive activations and Hebbian plasticity."""
    model = MiniBDHReasoner(hidden_dim=hidden_dim, num_steps=6).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_data = _prepare_tensors(train_examples, device)
    val_data = _prepare_tensors(val_examples, device)

    start = time.perf_counter()
    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        for i in range(0, len(train_data), 16):
            batch = train_data[i : i + 16]
            optimizer.zero_grad()
            logits = torch.stack([model(adj, s, t, steps=adj.shape[0]) for adj, s, t, _ in batch])
            labels = torch.stack([y for _, _, _, y in batch])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for adj, s, t, y in val_data:
                pred = 1.0 if torch.sigmoid(model(adj, s, t, steps=adj.shape[0])).item() >= 0.5 else 0.0
                correct += int(pred == float(y.item()))
        val_acc = correct / max(len(val_data), 1)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, ArchTrainResult(
        model_name="mini-bdh-hebbian",
        parameter_count=model.parameter_count(),
        train_seconds=time.perf_counter() - start,
        best_val_acc=best_val,
    )
