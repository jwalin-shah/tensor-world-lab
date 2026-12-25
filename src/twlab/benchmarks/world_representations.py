"""WP-015: World Representations & Compositional Abstraction Benchmark (WS02, Family 7).

Compares Dense Tensor, Sparse Graph, and Low-Rank Bilinear Embedding representations
on 1-hop, 2-hop, and 3-hop compositional relational queries, measuring exactness vs. bytes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class RepresentationResult:
    representation: str
    hop1_acc: float
    hop2_acc: float
    hop3_acc: float
    memory_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_representation_benchmark(
    num_entities: int = 32, rank: int = 8, seed: int = 42
) -> list[RepresentationResult]:
    """Compare Dense Tensor, Sparse Graph, and Low-Rank SVD Embedding on 1/2/3-hop closure."""
    rng = np.random.default_rng(seed)
    # Build two sparse directed relations R1 (parent) and R2 (mentor)
    r1 = (rng.random((num_entities, num_entities)) < 0.08).astype(np.float32)
    r2 = (rng.random((num_entities, num_entities)) < 0.08).astype(np.float32)
    np.fill_diagonal(r1, 0.0)
    np.fill_diagonal(r2, 0.0)

    # Exact ground-truth targets
    gt_1 = (r1 > 0).astype(np.float32)
    gt_2 = (np.einsum("ij,jk->ik", r1, r2) > 0).astype(np.float32)
    gt_3 = (np.einsum("ij,jk,kl->il", r1, r2, r1) > 0).astype(np.float32)

    # 1. Dense Tensor representation
    dense_bytes = int(r1.nbytes + r2.nbytes)
    dense_res = RepresentationResult(
        representation="dense-tensor",
        hop1_acc=1.0,
        hop2_acc=1.0,
        hop3_acc=1.0,
        memory_bytes=dense_bytes,
    )

    # 2. Sparse Edge-List Graph representation
    edges_r1 = np.argwhere(r1 > 0).astype(np.int32)
    edges_r2 = np.argwhere(r2 > 0).astype(np.int32)
    sparse_bytes = int(edges_r1.nbytes + edges_r2.nbytes)

    def sparse_compose(e_a: np.ndarray, e_b: np.ndarray) -> np.ndarray:
        adj_b: dict[int, list[int]] = {}
        for u, v in e_b:
            adj_b.setdefault(int(u), []).append(int(v))
        out = np.zeros((num_entities, num_entities), dtype=np.float32)
        for u, mid in e_a:
            for w in adj_b.get(int(mid), []):
                out[int(u), w] = 1.0
        return out

    sp_2 = sparse_compose(edges_r1, edges_r2)
    sp_3 = sparse_compose(np.argwhere(sp_2 > 0), edges_r1)
    sparse_res = RepresentationResult(
        representation="sparse-edge-graph",
        hop1_acc=1.0,
        hop2_acc=round(float(np.mean(sp_2 == gt_2)), 4),
        hop3_acc=round(float(np.mean(sp_3 == gt_3)), 4),
        memory_bytes=sparse_bytes,
    )

    # 3. Low-Rank Factorized Embedding (rank-k SVD compression of R1 and R2)
    def low_rank_approx(mat: np.ndarray, k: int) -> tuple[np.ndarray, int]:
        u, s, vt = np.linalg.svd(mat, full_matrices=False)
        u_k = u[:, :k].astype(np.float32)
        s_k = s[:k].astype(np.float32)
        vt_k = vt[:k, :].astype(np.float32)
        recon = (u_k * s_k) @ vt_k
        return recon, int(u_k.nbytes + s_k.nbytes + vt_k.nbytes)

    lr_r1, b1 = low_rank_approx(r1, rank)
    lr_r2, b2 = low_rank_approx(r2, rank)
    pred_1 = (lr_r1 >= 0.5).astype(np.float32)
    pred_2 = ((lr_r1 @ lr_r2) >= 0.5).astype(np.float32)
    pred_3 = ((lr_r1 @ lr_r2 @ lr_r1) >= 0.5).astype(np.float32)

    # Evaluate balanced F1 / exact accuracy on positive + negative pairs
    def balanced_acc(pred: np.ndarray, gt: np.ndarray) -> float:
        pos = gt == 1.0
        neg = gt == 0.0
        tpr = float(np.mean(pred[pos] == 1.0)) if np.any(pos) else 1.0
        tnr = float(np.mean(pred[neg] == 0.0)) if np.any(neg) else 1.0
        return round(0.5 * (tpr + tnr), 4)

    lr_res = RepresentationResult(
        representation=f"low-rank-svd-r{rank}",
        hop1_acc=balanced_acc(pred_1, gt_1),
        hop2_acc=balanced_acc(pred_2, gt_2),
        hop3_acc=balanced_acc(pred_3, gt_3),
        memory_bytes=b1 + b2,
    )

    return [dense_res, sparse_res, lr_res]
