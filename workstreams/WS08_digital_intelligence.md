# WS08 — Digital Intelligence and Computer Use

- **ID:** `WS08`
- **Initial Deliverable:** Grounded terminal and computer-use diagnosis benchmarks
- **Status:** Scoped (P3 priority after P0–P2 foundations)

## Research Questions
1. How do structured world-state representations and verification gates reduce compounding errors in multi-step terminal and computer-use tasks?
2. What distinguishes genuine environment diagnosis from memorized command patterns?

## Existing Literature
- OSWorld (Xie et al. 2024), Terminal-Bench (2025), SWE-bench. See `registry/sources.yaml`.

## Established Results & Unresolved Questions
- **Established:** Execution feedback and deterministic state verification dramatically improve agent reliability.
- **Unresolved:** Sample-efficient recovery from novel environment failures and sandboxed diagnostic planning.

## Relevant Open-Source Implementations
- Terminal-Bench harness, sandboxed container/filesystem diagnostic suites.

## Reproduction Opportunities
- Deterministic local filesystem/CLI diagnostic micro-tasks with verifiable post-conditions.

## Proposed Hypotheses
- **H-WS08-1:** Explicit hypothesis-test-verify loops outperform open-loop command generation on unfamiliar system-diagnosis tasks.

## Dependencies
- `WS05`, `WS07`, `WS10`, `WS11`.

## Implementation Tasks
- `WP-019`: Grounded terminal diagnosis & control benchmark (Family 11) with independent post-condition grader.

## Evaluation Criteria
- Verified task completion rate, unintended side-effect rate (must be 0), diagnostic steps to root cause.

## Educational Prerequisites
- Unix/POSIX fundamentals, state machines, verification (`M02`).

## Estimated Compute Requirements
- Tier 0 (Local sandboxed CPU, `$0`).
