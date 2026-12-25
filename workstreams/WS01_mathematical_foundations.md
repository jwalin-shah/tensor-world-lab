# WS01 — Mathematical Foundations and Tensor Computation

- **ID:** `WS01`
- **Initial Deliverable:** Tensor operations, Boolean/tropical/$\mathbb{Z}_2$ logic, and autodiff foundations
- **Status:** Active (Milestone 1 baseline implemented in `src/twlab/models/tensor_logic.py`)

## Research Questions
1. Which algebraic semirings (Boolean, tropical, $\mathrm{GF}(2)$, real/soft-step) provide exact vs. differentiable reasoning over relational structures?
2. How does temperature-controlled relaxation $T \to 0^+$ trade off exactness against gradient flow during end-to-end learning?
3. When can polynomial linear algebra ($O(d^3)$ nullspace checks over $\mathrm{GF}(2)$) replace exponential state-space search?

## Existing Literature
- Pedro Domingos (2025), *Tensor Logic: The Language of AI* (see `registry/sources.yaml`).
- Semiring algebra for graph algorithms and Datalog fixpoints (Khamis et al., *FAQ / InsideOut*).

## Established Results & Unresolved Questions
- **Established:** Exact Datalog/transitive closure reduces to monotone Boolean `einsum` fixpoints; $\mathbb{Z}_2$ linear invariance is decidable in $O(d^3)$.
- **Unresolved:** Training stability of soft-step Tensor Logic at low temperatures ($T < 0.05$) and scaling sparse tensor contractions to large entity sets.

## Relevant Open-Source Implementations
- Local: `/Users/jwalinshah/projects/tensor-logic` (Go, $\mathbb{Z}_2$ verifier, audited in `docs/audit_existing_tensor_logic.md`).
- Lab: `src/twlab/models/tensor_logic.py` (`BooleanTensorLogicEngine`, `SoftTensorLogicEngine`, `Z2SubspaceProver`).

## Reproduction Opportunities
- Reproduce exact multi-hop relational inference (reachability, ancestor, compositional queries) and temperature annealing curves.

## Proposed Hypotheses
- **H-WS01-1:** Exact Boolean `einsum` fixpoint maintains 100% OOD accuracy across arbitrary graph depths with 0 learned parameters. *(Verified in `E01`.)*
- **H-WS01-2:** Temperature annealing from $T=1.0 \to 0.05$ recovers exact Boolean rules when learning unknown relation weights from supervision.

## Dependencies
- None (foundational workstream).

## Implementation Tasks
- `WP-003`: Audit `~/projects/tensor-logic` *(Done)*.
- `WP-004`: Exact Boolean & soft-step Tensor Logic + $O(d^3)$ $\mathbb{Z}_2$ prover *(Done)*.
- `WP-011`: Sparse tensor contraction & differentiable rule-learning benchmark *(Next)*.

## Evaluation Criteria
- 100% exact-match agreement with independent NetworkX oracle on ID and OOD splits; verified algebraic parity with exhaustive $\mathbb{Z}_2$ enumeration.

## Educational Prerequisites
- Linear algebra, Einstein summation, basic real analysis (`M01`, `M02`).

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro CPU, `< 10s` per run, `$0`).
