# WS03 — Alternative Neural Architectures

- **ID:** `WS03`
- **Initial Deliverable:** Transformer, BDH, recurrent, and recursive (TRM/HRM) baselines
- **Status:** Active (Minimal `RecurrentGraphReasoner` baseline implemented and verified in `E01`)

## Research Questions
1. How do fixed-depth Transformers, recurrent GNNs, recursive reasoning models (TRM/HRM), and BDH compare on algorithmic depth generalization?
2. Does test-time compute scaling via shared-weight recursion beat parameter scaling on structured reasoning benchmarks?

## Existing Literature
- Recurrent GNNs / Neural Algorithmic Reasoning (CLRS); Baby Dragon Hatchling (BDH, Pathway 2025); Tiny Recursive Model (TRM, Jolicoeur-Martineau 2025); Hierarchical Reasoning Model (HRM, 2025). See `registry/sources.yaml`.

## Established Results & Unresolved Questions
- **Established:** Fixed-step recurrent GNNs (`K=4`) achieve 100% ID accuracy on 4–7 node reachability (`RUN-001`) but fail deterministically on chains $> K$ hops (86% OOD). Tiny recursive networks (TRM) achieve strong performance on Sudoku/Maze/ARC-AGI with ~7M parameters.
- **Unresolved:** When does test-time recursion converge cleanly vs. diverge on unseen graph sizes and distributions? How does BDH's sparse local-interaction dynamics compare under equal FLOPs?

## Relevant Open-Source Implementations
- Lab: `src/twlab/models/recurrent_gnn.py`.
- External OSS: Official TRM / HRM / BDH repositories (audited in `registry/sources.yaml`).

## Reproduction Opportunities
- **R-WS03-1:** Vary test-time recurrent steps $K_{\text{test}} > K_{\text{train}}$ on `RecurrentGraphReasoner` (adaptive halting / deep equilibrium).
- **R-WS03-2:** Minimal TRM reproduction on tiny Sudoku / Maze / graph reachability.
- **R-WS03-3:** Minimal BDH architecture audit and small-scale comparison.

## Proposed Hypotheses
- **H-WS03-1:** Training with randomized step budgets + residual/gating stability enables $K_{\text{test}} > K_{\text{train}}$ extrapolation on `unseen-structures`.

## Dependencies
- `WS01`, `WS11`.

## Implementation Tasks
- `WP-006`: Minimal trainable `RecurrentGraphReasoner` baseline *(Done)*.
- `WP-012`: Test-time recursive depth scaling & TRM/BDH baseline comparison *(Next)*.

## Evaluation Criteria
- 8-axis scorecard (ID/OOD accuracy with 95% CI, parameter count, FLOPs/latency, calibration ECE).

## Educational Prerequisites
- `M01`, `M02`, `M03`, PyTorch autograd.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro MPS, 1M–10M params, `$0`); Tier 1 (credits only) for multi-seed sweeps if needed.
