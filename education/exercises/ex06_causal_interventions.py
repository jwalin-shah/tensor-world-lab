"""Student Exercise 06 — Active Causal Node Selection."""

from __future__ import annotations

import numpy as np


def select_most_informative_node(skel: np.ndarray, resolved_edges: set[tuple[int, int]]) -> int:
    """Return node index incident to the maximum number of unresolved undirected edges in skel."""
    raise NotImplementedError("Implement select_most_informative_node")
