"""Eight-axis measurement framework and statistical uncertainty utilities."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (
        z
        * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
        / denom
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


@dataclass
class EightAxisScorecard:
    """Common measurement framework across all 12 workstreams.

    Any axis not measured by a given experiment is explicitly left as None
    rather than imputed or silently omitted.
    """

    intelligence_id_acc: float | None = None
    intelligence_id_ci95: tuple[float, float] | None = None
    generalization_ood_acc: float | None = None
    generalization_ood_ci95: tuple[float, float] | None = None
    learning_efficiency_samples: int | None = None
    compute_train_seconds: float | None = None
    compute_infer_ms_per_example: float | None = None
    memory_param_count: int | None = None
    memory_bytes: int | None = None
    adaptability_score: float | None = None
    reliability_ece: float | None = None
    reliability_exact_match_rate: float | None = None
    compositionality_depth_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
