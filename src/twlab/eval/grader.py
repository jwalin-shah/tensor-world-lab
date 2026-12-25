"""Independent grader and failure analyzer for graph reasoning benchmarks.

Strictly decoupled from all model implementations: re-verifies every ground-truth
label directly from the graph edges using NetworkX.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import networkx as nx

from twlab.core.metrics import wilson_ci

PredictorFn = Callable[[int, list[list[int]], int, int], float]


@dataclass
class SplitEvaluation:
    split: str
    total: int
    correct: int
    accuracy: float
    ci95: tuple[float, float]
    ece: float
    infer_ms_per_example: float
    accuracy_by_depth: dict[str, dict[str, Any]]
    accuracy_by_topology: dict[str, dict[str, Any]]
    failures: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_ground_truth(
    num_nodes: int, edges: list[list[int]], source: int, target: int
) -> tuple[bool, int | None]:
    """Independent oracle check via NetworkX."""
    g = nx.DiGraph()
    g.add_nodes_from(range(num_nodes))
    g.add_edges_from((u, v) for u, v in edges)
    try:
        dist = int(nx.shortest_path_length(g, source, target))
        return True, dist
    except nx.NetworkXNoPath:
        return False, None


def compute_ece(probs: list[float], labels: list[int], num_bins: int = 10) -> float:
    """Expected Calibration Error across uniform probability bins."""
    if not probs:
        return 0.0
    n = len(probs)
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        idxs = [
            i
            for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == num_bins - 1 and p == 1.0)
        ]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return ece


def evaluate_predictor(
    examples: list[dict[str, Any]],
    predictor: PredictorFn,
    split_name: str,
    threshold: float = 0.5,
) -> SplitEvaluation:
    """Independently grade a predictor on a list of graph reachability examples."""
    probs: list[float] = []
    labels: list[int] = []
    correct = 0
    depth_buckets: dict[str, list[int]] = {}
    topo_buckets: dict[str, list[int]] = {}
    failures: list[dict[str, Any]] = []

    start = time.perf_counter()
    for ex in examples:
        gt_reach, gt_dist = verify_ground_truth(
            ex["num_nodes"], ex["edges"], ex["source"], ex["target"]
        )
        if gt_reach != bool(ex["reachable"]):
            raise ValueError(
                f"Dataset integrity violation on {ex['example_id']}: "
                f"stored reachable={ex['reachable']} != oracle={gt_reach}"
            )

        prob = float(predictor(ex["num_nodes"], ex["edges"], ex["source"], ex["target"]))
        pred = prob >= threshold
        is_ok = int(pred == gt_reach)

        probs.append(prob)
        labels.append(1 if gt_reach else 0)
        correct += is_ok

        depth_key = "unreachable" if gt_dist is None else f"hops_{gt_dist}"
        depth_buckets.setdefault(depth_key, []).append(is_ok)
        topo_buckets.setdefault(ex["topology"], []).append(is_ok)

        if not is_ok:
            failures.append(
                {
                    "example_id": ex["example_id"],
                    "topology": ex["topology"],
                    "num_nodes": ex["num_nodes"],
                    "source": ex["source"],
                    "target": ex["target"],
                    "true_reachable": gt_reach,
                    "shortest_path_len": gt_dist,
                    "predicted_prob": round(prob, 4),
                }
            )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    total = len(examples)
    acc = correct / max(total, 1)

    def summarize_buckets(buckets: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "count": len(v),
                "correct": sum(v),
                "accuracy": round(sum(v) / max(len(v), 1), 4),
            }
            for k, v in sorted(buckets.items())
        }

    return SplitEvaluation(
        split=split_name,
        total=total,
        correct=correct,
        accuracy=acc,
        ci95=wilson_ci(correct, total),
        ece=compute_ece(probs, labels),
        infer_ms_per_example=elapsed_ms / max(total, 1),
        accuracy_by_depth=summarize_buckets(depth_buckets),
        accuracy_by_topology=summarize_buckets(topo_buckets),
        failures=failures,
    )
