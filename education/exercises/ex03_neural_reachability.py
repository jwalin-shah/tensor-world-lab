"""Student Exercise 03 — Message-Passing Direction & Light-Cone Horizon.

Test with:
    pytest education/tests/test_comprehension.py -k ex03
"""

from __future__ import annotations

import numpy as np


def forward_message_step(adj: np.ndarray, node_states: np.ndarray) -> np.ndarray:
    """Propagate node_states ONE hop forward along directed edges u -> v with in-degree mean.

    Args:
        adj: shape (N, N), adj[u, v] = 1 iff edge u -> v exists.
        node_states: shape (N, H)
    Returns:
        aggregated incoming messages of shape (N, H), divided by max(in_degree(v), 1).
    """
    raise NotImplementedError("Implement forward_message_step (watch the transpose!)")


def max_reachable_hops(num_steps: int) -> int:
    """Return the maximum directed path length a K-step forward message-passing layer can traverse."""
    raise NotImplementedError("Return the light-cone bound for num_steps")
