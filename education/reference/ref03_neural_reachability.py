"""Reference Solution 03 — Kept separate from student exercises."""

from __future__ import annotations

import numpy as np


def forward_message_step(adj: np.ndarray, node_states: np.ndarray) -> np.ndarray:
    in_deg = np.maximum(adj.sum(axis=0, keepdims=True).T, 1.0)
    return (adj.T @ node_states) / in_deg


def max_reachable_hops(num_steps: int) -> int:
    return int(num_steps)
