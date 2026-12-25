# WS05 — Algorithmic, Logical, and Recursive Reasoning

- **ID:** `WS05`
- **Initial Deliverable:** Deduction, induction, abstraction, and generalization benchmarks
- **Status:** Active (`reachability_v1` dataset & independent grader implemented)

## Research Questions
1. Where is the exact boundary between pattern-matching memorization and systematic algorithmic generalization?
2. How can neural rule induction be coupled with exact symbolic/tensor verification?

## Existing Literature
- CLRS Algorithmic Reasoning Benchmark (Veličković et al. 2022), ARC-AGI (Chollet 2019), Tensor Logic (Domingos 2025), TRM/HRM (2025). See `registry/sources.yaml`.

## Established Results & Unresolved Questions
- **Established:** Exact symbolic closure generalizes perfectly on known rules; standard neural nets degrade sharply under size/depth shift (`RUN-001`: 100% ID $\to$ 86% OOD).
- **Unresolved:** Inducing novel rules from few examples and compiling them into verifiable tensor/symbolic programs.

## Relevant Open-Source Implementations
- Lab: `src/twlab/data/graph_reasoning.py`, `src/twlab/eval/grader.py`.
- External: DeepMind CLRS benchmark (`google-deepmind/clrs`), ARC-AGI datasets.

## Reproduction Opportunities
- Multi-hop relational deduction (`reachability_v1`, done), shortest-path (tropical semiring), and few-shot rule induction.

## Proposed Hypotheses
- **H-WS05-1:** Breaking OOD evaluation down by shortest-path depth exposes light-cone and over-smoothing failure modes hidden by aggregate accuracy. *(Verified in `RUN-001`.)*

## Dependencies
- `WS01`, `WS03`, `WS10`, `WS11`.

## Implementation Tasks
- `WP-005`: Procedural graph reasoning dataset + independent grader *(Done)*.
- `WP-007`: Scientific knowledge benchmark specification *(Done)*.
- `WP-013`: Unfamiliar rule acquisition & shortest-path tropical benchmark *(Next)*.

## Evaluation Criteria
- Depth-stratified OOD accuracy, zero data leakage, independent oracle verification.

## Educational Prerequisites
- `M01`, `M02`, `M03`, discrete math & graph algorithms.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro CPU/MPS, `$0`).
