# WS12 — Personal Machine Learning Education

- **ID:** `WS12`
- **Initial Deliverable:** First 3 interactive modules (`M01`–`M03`), student exercises, separate references, and comprehension tests
- **Status:** Active (`M01`–`M03` built and reference-verified)

## Research Questions
1. How do we align mathematical derivations, from-scratch exercises, and live lab experiments so every research claim is personally understood and challengeable?

## Existing Literature
- Pedagogical best practices for active recall and implementation-first ML study (3-hour daily protocol in `education/README.md`).

## Established Results & Unresolved Questions
- **Established:** Separating `education/exercises/` from `education/reference/` with dual-target `education/tests/test_comprehension.py` lets you test your own derivations without reading generated solutions.
- **Unresolved:** Expanding modules to cover TRM/BDH recursion (`M04`), JEPA anti-collapse (`M05`), and causal do-calculus (`M06`) as those workstreams launch.

## Relevant Open-Source Implementations
- Lab: `education/modules/`, `education/exercises/`, `education/reference/`, `education/tests/`.

## Reproduction Opportunities
- Complete `ex01`, `ex02`, `ex03` personally and pass `TWLAB_EDU_TARGET=student pytest education/tests/test_comprehension.py`.

## Proposed Hypotheses
- **H-WS12-1:** Requiring a companion educational module for every new baseline prevents "black-box agent drift" where code outpaces researcher understanding.

## Dependencies
- Mirrors active workstreams (`WS01`, `WS03`, `WS05`, `WS10`).

## Implementation Tasks
- `WP-008`: First three modules (`M01`–`M03`), exercises, references, and comprehension tests *(Done)*.
- `WP-021`: Module `M04` (Recursive reasoning & test-time compute scaling) *(Next)*.

## Evaluation Criteria
- Every module contains derivation, intuition, shapes/param counts, worked example, executable demo, no-spoiler exercise, independent test, common mistakes, and research links.

## Educational Prerequisites
- Undergraduate linear algebra, multivariable calculus, basic Python/NumPy.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro CPU, `$0`).
