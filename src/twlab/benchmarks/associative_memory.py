"""WP-013: Associative Memory & Interference Benchmark (WS04, Family 6).

Compares three memory mechanisms on streaming key-value binding, noisy cue retrieval,
and sequential fact updates (measuring interference & facts retained per byte):
1. ExternalKVStore: Exact indexed dictionary (0 interference on exact keys, fragile to key noise).
2. ModernHopfieldMemory (Ramsauer et al. 2020): Continuous softmax-energy retrieval
   (robust to noisy queries, degrades under high capacity / key collisions).
3. TitansSurpriseMemory (Behrouz et al. 2025 inspired): Fast linear/MLP associative
   matrix updated at test time via surprise-gated gradient descent + forgetting decay.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class MemoryBenchmarkResult:
    mechanism: str
    num_facts: int
    clean_recall_acc: float
    noisy_recall_acc: float
    post_update_adaptability: float
    retention_after_updates: float
    memory_bytes: int
    facts_per_kb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExternalKVStore:
    """Exact nearest-neighbor external key-value store."""

    def __init__(self) -> None:
        self.keys: list[np.ndarray] = []
        self.values: list[np.ndarray] = []
        self.key_ids: dict[int, int] = {}

    def write(self, key_id: int, key_vec: np.ndarray, val_vec: np.ndarray) -> None:
        if key_id in self.key_ids:
            idx = self.key_ids[key_id]
            self.keys[idx] = key_vec.copy()
            self.values[idx] = val_vec.copy()
        else:
            self.key_ids[key_id] = len(self.keys)
            self.keys.append(key_vec.copy())
            self.values.append(val_vec.copy())

    def query(self, query_vec: np.ndarray) -> np.ndarray:
        k_mat = np.stack(self.keys, axis=0)
        sims = k_mat @ query_vec
        return self.values[int(np.argmax(sims))]

    def memory_bytes(self) -> int:
        if not self.keys:
            return 0
        return len(self.keys) * (self.keys[0].nbytes + self.values[0].nbytes)


class ModernHopfieldMemory:
    """Continuous Modern Hopfield Network (beta-scaled softmax attention retrieval)."""

    def __init__(self, beta: float = 12.0) -> None:
        self.beta = beta
        self.keys: list[np.ndarray] = []
        self.values: list[np.ndarray] = []

    def write(self, key_id: int, key_vec: np.ndarray, val_vec: np.ndarray) -> None:
        # Append-only associative trace (exposes interference when same key_id is updated!)
        _ = key_id
        self.keys.append(key_vec.copy())
        self.values.append(val_vec.copy())

    def query(self, query_vec: np.ndarray) -> np.ndarray:
        k_mat = np.stack(self.keys, axis=0)
        v_mat = np.stack(self.values, axis=0)
        logits = self.beta * (k_mat @ query_vec)
        logits -= np.max(logits)
        weights = np.exp(logits)
        weights /= np.sum(weights)
        return weights @ v_mat

    def memory_bytes(self) -> int:
        if not self.keys:
            return 0
        return len(self.keys) * (self.keys[0].nbytes + self.values[0].nbytes)


class TitansSurpriseMemory:
    """Fixed-size test-time neural memory updated via surprise-gated gradient + momentum."""

    def __init__(self, dim: int, lr: float = 0.85, decay: float = 0.995, momentum: float = 0.2) -> None:
        self.dim = dim
        self.lr = lr
        self.decay = decay
        self.momentum = momentum
        self.W = np.zeros((dim, dim), dtype=np.float32)
        self.S = np.zeros((dim, dim), dtype=np.float32)  # surprise momentum

    def write(self, key_id: int, key_vec: np.ndarray, val_vec: np.ndarray) -> None:
        _ = key_id
        pred = self.W @ key_vec
        error = pred - val_vec  # surprise gradient for MSE 0.5 ||W k - v||^2
        grad = np.outer(error, key_vec)
        self.S = self.momentum * self.S - self.lr * grad
        self.W = self.decay * self.W + self.S

    def query(self, query_vec: np.ndarray) -> np.ndarray:
        return self.W @ query_vec

    def memory_bytes(self) -> int:
        return int(self.W.nbytes + self.S.nbytes)


def _cosine_match(pred: np.ndarray, target: np.ndarray, all_values: np.ndarray) -> bool:
    pred_norm = pred / max(float(np.linalg.norm(pred)), 1e-8)
    val_norms = all_values / np.maximum(np.linalg.norm(all_values, axis=1, keepdims=True), 1e-8)
    sims = val_norms @ pred_norm
    best_idx = int(np.argmax(sims))
    target_sim = float(np.dot(target / max(float(np.linalg.norm(target)), 1e-8), pred_norm))
    return float(sims[best_idx]) <= target_sim + 1e-6


def run_associative_memory_benchmark(
    dim: int = 64,
    num_facts: int = 48,
    num_updates: int = 12,
    noise_std: float = 0.15,
    seed: int = 42,
) -> list[MemoryBenchmarkResult]:
    """Run controlled comparison across all three memory mechanisms."""
    rng = np.random.default_rng(seed)
    keys = rng.normal(size=(num_facts, dim)).astype(np.float32)
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    values = rng.normal(size=(num_facts, dim)).astype(np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)

    # New values for sequential fact updates on the first `num_updates` keys
    updated_values = rng.normal(size=(num_updates, dim)).astype(np.float32)
    updated_values /= np.linalg.norm(updated_values, axis=1, keepdims=True)
    all_candidate_vals = np.vstack([values, updated_values])

    mechanisms = [
        ("external-kv-store", ExternalKVStore()),
        ("modern-hopfield", ModernHopfieldMemory(beta=14.0)),
        ("titans-surprise-mem", TitansSurpriseMemory(dim=dim, lr=0.9, decay=0.995)),
    ]

    results: list[MemoryBenchmarkResult] = []
    for name, mem in mechanisms:
        for i in range(num_facts):
            mem.write(i, keys[i], values[i])

        clean_ok = sum(
            int(_cosine_match(mem.query(keys[i]), values[i], values)) for i in range(num_facts)
        )
        noisy_ok = 0
        for i in range(num_facts):
            noisy_q = keys[i] + rng.normal(scale=noise_std, size=dim).astype(np.float32)
            noisy_q /= np.linalg.norm(noisy_q)
            noisy_ok += int(_cosine_match(mem.query(noisy_q), values[i], values))

        # Apply sequential fact overwrites
        for i in range(num_updates):
            mem.write(i, keys[i], updated_values[i])

        adapt_ok = sum(
            int(_cosine_match(mem.query(keys[i]), updated_values[i], all_candidate_vals))
            for i in range(num_updates)
        )
        retain_ok = sum(
            int(_cosine_match(mem.query(keys[i]), values[i], all_candidate_vals))
            for i in range(num_updates, num_facts)
        )

        m_bytes = mem.memory_bytes()
        effective_facts = adapt_ok + retain_ok
        results.append(
            MemoryBenchmarkResult(
                mechanism=name,
                num_facts=num_facts,
                clean_recall_acc=round(clean_ok / num_facts, 4),
                noisy_recall_acc=round(noisy_ok / num_facts, 4),
                post_update_adaptability=round(adapt_ok / num_updates, 4),
                retention_after_updates=round(retain_ok / max(num_facts - num_updates, 1), 4),
                memory_bytes=m_bytes,
                facts_per_kb=round(effective_facts / max(m_bytes / 1024.0, 1e-6), 2),
            )
        )
    return results
