# WS04 — Knowledge Acquisition, Memory, and Continual Learning

- **ID:** `WS04`
- **Initial Deliverable:** Retrieval, associative memory, and incremental learning baselines
- **Status:** Scoped

## Research Questions
1. How much structured knowledge can be stored and retrieved per byte in parametric weights vs. associative memory (Hopfield/Titans) vs. external indexed stores?
2. How severely does interference degrade prior relational facts during sequential updates?

## Existing Literature
- Modern Hopfield Networks (Ramsauer et al. 2020), Titans (Behrouz et al. 2025), Sparse Distributed Memory (Kanerva), retrieval-augmented reasoning. See `registry/sources.yaml`.

## Established Results & Unresolved Questions
- **Established:** Exponential-capacity Modern Hopfield Networks connect directly to attention; continual gradient updates suffer catastrophic interference without replay or modularity.
- **Unresolved:** Combining fast test-time associative memory updates with exact logical consistency checks.

## Relevant Open-Source Implementations
- Reusable PyTorch Hopfield/attention layers; exact key-value memory baselines.

## Reproduction Opportunities
- Synthetic associative recall & sequential fact-update benchmark measuring capacity and interference.

## Proposed Hypotheses
- **H-WS04-1:** Separating fast key-value associative memory from slow relational operators outperforms pure parametric fine-tuning on adaptability and memory efficiency.

## Dependencies
- `WS02`, `WS11`.

## Implementation Tasks
- `WP-014`: Associative memory & interference benchmark (Family 6) + Hopfield vs. external-store comparison.

## Evaluation Criteria
- Knowledge retained per byte, adaptability after sequential edits, zero-forgetting retention curve.

## Educational Prerequisites
- `M01`, `M03`, attention mechanisms.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro CPU/MPS, `$0`).
