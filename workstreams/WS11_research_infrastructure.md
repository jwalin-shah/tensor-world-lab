# WS11 — Experimental Infrastructure and Compute Efficiency

- **ID:** `WS11`
- **Initial Deliverable:** Standardized `twlab` CLI, deterministic runner, manifests, and compute readiness
- **Status:** Active (Milestone 1 CLI, manifests, reproducibility tests, and GPU proposal completed)

## Research Questions
1. What minimal infrastructure guarantees bit-for-bit or statistically identical reproducibility across CPU, Apple MPS, and CUDA?
2. What is the exact cost/latency frontier between local Apple M5 Pro (48 GB MPS) and cloud GPUs for 1M–100M parameter research models?

## Existing Literature
- ML Reproducibility Checklist (Pineau et al. 2021); PyTorch determinism & MPS backend documentation.

## Established Results & Unresolved Questions
- **Established:** `twlab train` + `twlab reproduce` reproduces `RUN-001` deterministically on CPU with full manifest logging (git commit, dataset SHA-256, seeds, params, failures).
- **Unresolved:** Exact numerical drift between CPU and Apple MPS on recurrent/recursive training loops; DigitalOcean credit balance verification.

## Relevant Open-Source Implementations
- Lab: `src/twlab/cli.py`, `src/twlab/core/{config,metrics,runner}.py`.

## Reproduction Opportunities
- Automated `pytest` reproducibility suite (`tests/test_reproducibility.py`, passing).

## Proposed Hypotheses
- **H-WS11-1:** Local Apple M5 Pro (48 GB unified memory) covers >90% of exploratory and <50M-param confirmatory runs at `$0` cloud cost.

## Dependencies
- None (enables all other workstreams).

## Implementation Tasks
- `WP-001`: Repository scaffolding & `twlab` CLI *(Done)*.
- `WP-009`: Local reproducibility tests *(Done)*.
- `WP-010`: GPU readiness & budget proposal *(Done)* + MPS vs. CPU parity benchmark *(Next)*.

## Evaluation Criteria
- 100% pass rate on `tests/test_reproducibility.py`; every experiment emits a complete manifest; `$0` unauthorized cloud spend.

## Educational Prerequisites
- Git, Python packaging, PyTorch device management.

## Estimated Compute Requirements
- Tier 0 (Local M5 Pro CPU/MPS, `$0`).
