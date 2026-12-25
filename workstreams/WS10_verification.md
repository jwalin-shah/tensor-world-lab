# WS10 — Formal Verification and Epistemic Reliability

- **ID:** `WS10`
- **Initial Deliverable:** Independent graders, algebraic invariant provers, and calibration checks
- **Status:** Active (`src/twlab/eval/grader.py` & `Z2SubspaceProver` implemented)

## Research Questions
1. How do we ensure evaluation graders remain strictly independent of model implementations and catch dataset/label corruption?
2. Where can exact algebraic verification ($O(d^3)$ $\mathrm{GF}(2)$, SMT/Z3, dimensional analysis) certify neural outputs?

## Existing Literature
- Formal verification, Z3 SMT solving, conformal prediction / calibration (ECE), `~/projects/tensor-logic`.

## Established Results & Unresolved Questions
- **Established:** Independent oracle grading + ECE immediately exposed confident over-extrapolation (`p=0.0001` on reachable 6-hop chains in `RUN-001`). Algebraic $\mathrm{GF}(2)$ nullspace checking replaces $O(2^d)$ exhaustive enumeration.
- **Unresolved:** Tight uncertainty calibration on OOD structural shifts without post-hoc OOD labels.

## Relevant Open-Source Implementations
- Lab: `src/twlab/eval/grader.py`, `src/twlab/models/tensor_logic.py::Z2SubspaceProver`.
- Local: `/Users/jwalinshah/projects/tensor-logic`.

## Reproduction Opportunities
- Cross-validate `Z2SubspaceProver` against `~/projects/tensor-logic` patterns and extend to dimensional-analysis verification for `SciKnow-TWL`.

## Proposed Hypotheses
- **H-WS10-1:** Every neural model evaluated on OOD reasoning exhibits significantly worse ECE than ID accuracy unless equipped with an explicit abstention or verification mechanism.

## Dependencies
- `WS01`, `WS11`.

## Implementation Tasks
- `WP-005`: Independent NetworkX grader + ECE + Wilson CI *(Done)*.
- `WP-004`: $O(d^3)$ `Z2SubspaceProver` *(Done)*.
- `WP-014`: Dimensional-analysis & conservation-law verifier for `SciKnow-TWL` *(Next)*.

## Evaluation Criteria
- Zero shared inference code between models and graders; 100% detection of planted dataset/invariant violations.

## Educational Prerequisites
- `M02`, probability calibration, formal logic.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro CPU, `$0`).
