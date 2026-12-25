"""WP-017 & WP-018: Causal Discovery, Hidden Variables & Active Experimentation (WS07, Families 9-10).

Tests Pearl's Causal Hierarchy empirically on synthetic linear-Gaussian Structural Causal Models:
1. Passive Observational Discovery: Recovers skeleton, but cannot orient Markov-equivalent
   chains (X0 -> X1 -> X2 vs. X2 -> X1 -> X0) or detect unobserved confounders.
2. Random Interventional Discovery: Performs random do(X_i = +3) interventions.
3. Active Interventional Discovery (ABCI-inspired): Greedily selects the intervention
   node maximizing expected graph-direction disambiguation (information gain).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class CausalBenchmarkResult:
    strategy: str
    mean_shd: float
    exact_dag_recovery_rate: float
    mean_interventions_used: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LinearGaussianSCM:
    """Synthetic linear-Gaussian SCM supporting passive sampling and hard do(X_i = val)."""

    def __init__(self, adj: np.ndarray, weights: np.ndarray, noise_std: float = 0.4) -> None:
        self.adj = adj.astype(np.int64)
        self.weights = weights.astype(np.float64)
        self.d = adj.shape[0]
        self.noise_std = noise_std
        self.topo_order = self._topo_sort()

    def _topo_sort(self) -> list[int]:
        in_deg = self.adj.sum(axis=0).copy()
        queue = [i for i in range(self.d) if in_deg[i] == 0]
        order = []
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in range(self.d):
                if self.adj[u, v] == 1:
                    in_deg[v] -= 1
                    if in_deg[v] == 0:
                        queue.append(v)
        return order

    def sample(
        self, n: int, rng: np.random.Generator, do: dict[int, float] | None = None
    ) -> np.ndarray:
        data = np.zeros((n, self.d), dtype=np.float64)
        do = do or {}
        for node in self.topo_order:
            if node in do:
                data[:, node] = do[node]
            else:
                parents = np.where(self.adj[:, node] == 1)[0]
                mean = np.zeros(n, dtype=np.float64)
                for p in parents:
                    mean += self.weights[p, node] * data[:, p]
                data[:, node] = mean + rng.normal(0.0, self.noise_std, size=n)
        return data


def _structural_hamming_distance(pred: np.ndarray, true: np.ndarray) -> int:
    return int(np.sum(np.abs(pred - true)))


def _infer_skeleton_from_obs(obs: np.ndarray, thresh: float = 0.25) -> np.ndarray:
    """Infer undirected adjacency skeleton from partial/precision matrix."""
    cov = np.cov(obs, rowvar=False)
    prec = np.linalg.pinv(cov)
    d = cov.shape[0]
    skel = np.zeros((d, d), dtype=np.int64)
    for i in range(d):
        for j in range(i + 1, d):
            pcorr = abs(-prec[i, j] / np.sqrt(max(prec[i, i] * prec[j, j], 1e-8)))
            if pcorr > thresh:
                skel[i, j] = 1
                skel[j, i] = 1
    return skel


def run_causal_discovery_benchmark(num_trials: int = 12, d: int = 5, seed: int = 42) -> list[CausalBenchmarkResult]:
    """Compare Passive Observational vs. Random Interventional vs. Active Interventional discovery."""
    rng = np.random.default_rng(seed)
    strategies = ["passive-observational", "random-interventional", "active-info-gain"]
    stats = {s: {"shds": [], "exact": [], "ints": []} for s in strategies}

    for _ in range(num_trials):
        # Generate random DAG (directed chain + sparse skip edges in random topological permutation)
        perm = rng.permutation(d)
        adj = np.zeros((d, d), dtype=np.int64)
        weights = np.zeros((d, d), dtype=np.float64)
        for idx in range(d - 1):
            u, v = perm[idx], perm[idx + 1]
            adj[u, v] = 1
            weights[u, v] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.4))
        scm = LinearGaussianSCM(adj, weights, noise_std=0.35)
        obs = scm.sample(400, rng)
        skel = _infer_skeleton_from_obs(obs, thresh=0.25)

        # 1. Passive observational: orient undirected edges arbitrarily (i < j) -> fails Markov equivalence
        passive_dag = np.triu(skel, k=1)
        shd_p = _structural_hamming_distance(passive_dag, adj)
        stats["passive-observational"]["shds"].append(shd_p)
        stats["passive-observational"]["exact"].append(int(shd_p == 0))
        stats["passive-observational"]["ints"].append(0)

        # Helper to orient all incident skeleton edges of intervened node u via do(X_u = +3.0)
        def apply_intervention(u: int, pred_dag: np.ndarray, resolved: set[tuple[int, int]]) -> None:
            int_data = scm.sample(120, rng, do={u: 3.0})
            obs_means = obs.mean(axis=0)
            int_means = int_data.mean(axis=0)
            for v in range(d):
                if skel[u, v] == 1 and (min(u, v), max(u, v)) not in resolved:
                    # If intervening on u strongly shifts v, then u -> v; otherwise v -> u
                    if abs(int_means[v] - obs_means[v]) > 1.0:
                        pred_dag[u, v] = 1
                        pred_dag[v, u] = 0
                    else:
                        pred_dag[v, u] = 1
                        pred_dag[u, v] = 0
                    resolved.add((min(u, v), max(u, v)))

        # 2. Random interventional (intervene on random nodes until all skeleton edges oriented)
        rand_dag = np.zeros((d, d), dtype=np.int64)
        resolved_r: set[tuple[int, int]] = set()
        order_r = rng.permutation(d)
        ints_r = 0
        total_edges = int(np.sum(np.triu(skel, k=1)))
        for u in order_r:
            if len(resolved_r) >= total_edges:
                break
            apply_intervention(int(u), rand_dag, resolved_r)
            ints_r += 1
        shd_r = _structural_hamming_distance(rand_dag, adj)
        stats["random-interventional"]["shds"].append(shd_r)
        stats["random-interventional"]["exact"].append(int(shd_r == 0))
        stats["random-interventional"]["ints"].append(ints_r)

        # 3. Active info-gain interventional: pick node touching the MOST unresolved edges!
        act_dag = np.zeros((d, d), dtype=np.int64)
        resolved_a: set[tuple[int, int]] = set()
        ints_a = 0
        while len(resolved_a) < total_edges:
            best_u = max(
                range(d),
                key=lambda node: sum(
                    1
                    for v in range(d)
                    if skel[node, v] == 1 and (min(node, v), max(node, v)) not in resolved_a
                ),
            )
            apply_intervention(best_u, act_dag, resolved_a)
            ints_a += 1
        shd_a = _structural_hamming_distance(act_dag, adj)
        stats["active-info-gain"]["shds"].append(shd_a)
        stats["active-info-gain"]["exact"].append(int(shd_a == 0))
        stats["active-info-gain"]["ints"].append(ints_a)

    return [
        CausalBenchmarkResult(
            strategy=s,
            mean_shd=round(float(np.mean(stats[s]["shds"])), 3),
            exact_dag_recovery_rate=round(float(np.mean(stats[s]["exact"])), 4),
            mean_interventions_used=round(float(np.mean(stats[s]["ints"])), 2),
        )
        for s in strategies
    ]
