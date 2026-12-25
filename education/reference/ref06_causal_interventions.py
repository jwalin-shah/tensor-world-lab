"""Reference Solution 06."""

from __future__ import annotations

import numpy as np


def select_most_informative_node(skel: np.ndarray, resolved_edges: set[tuple[int, int]]) -> int:
    d = skel.shape[0]
    return max(
        range(d),
        key=lambda u: sum(
            1 for v in range(d) if skel[u, v] == 1 and (min(u, v), max(u, v)) not in resolved_edges
        ),
    )
