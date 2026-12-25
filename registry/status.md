# Tensor World Lab — Live Research Status View

**Last Updated:** 2026-12-25
**Milestone:** First Execution Milestone (`WP-001` through `WP-010`) — **COMPLETE & LOCALLY VERIFIED**

---

## 1. Active Workstreams
- **WS01** (Mathematical foundations): Active — `BooleanTensorLogicEngine`, `SoftTensorLogicEngine`, and $O(d^3)$ `Z2SubspaceProver` implemented & tested.
- **WS03** (Alternative architectures): Active — `RecurrentGraphReasoner` (12,705 params) trained & evaluated (`RUN-001`).
- **WS05** (Reasoning): Active — Procedural `reachability_v1` dataset (ID + `unseen-structures` OOD) & `SciKnow-TWL` spec completed.
- **WS10** (Verification): Active — Independent NetworkX grader, Wilson CI, ECE, and $O(d^3)$ GF(2) prover verified.
- **WS11** (Research infrastructure): Active — `twlab` CLI, deterministic manifests, pytest suite (13/13 passing), and GPU readiness proposal complete.
- **WS12** (Education): Active — Modules `M01`–`M03`, no-spoiler exercises, separate references, and comprehension tests complete.
- **WS02, WS04, WS06, WS07, WS08, WS09:** Scoped with full charters; gated until Milestone 1 Director review.

## 2. Completed Work Packages (Milestone 1)
- `WP-001` (Repo scaffolding & `twlab` CLI) — **Done**
- `WP-002` (Registry & 12 workstream specs) — **Done**
- `WP-003` (Audit of `~/projects/tensor-logic` commit `3a14d45` & primary literature) — **Done**
- `WP-004` (Exact Tensor Logic + $O(d^3)$ $\mathrm{GF}(2)$ prover) — **Done**
- `WP-005` (Graph reasoning dataset + independent grader) — **Done**
- `WP-006` (Minimal trainable `RecurrentGraphReasoner` baseline, `RUN-001`) — **Done**
- `WP-007` (12-family benchmark suite & `SciKnow-TWL` specification) — **Done**
- `WP-008` (First 3 educational modules `M01`–`M03` + exercises + tests) — **Done**
- `WP-009` (Local reproducibility tests) — **Done**
- `WP-010` (Apple M5 Pro hardware audit & GPU budget proposal) — **Done**

## 3. Verified Findings
1. **E01 / `RUN-001` (Graph Reachability, `reachability-s42-a37759d52eb6`):**
   - `BooleanTensorLogicEngine` (0 params): **100.0% ID**, **100.0% OOD (`unseen-structures`)**.
   - `RecurrentGraphReasoner` (12,705 params, $K=4$ steps, 3.9s CPU): **100.0% ID**, **86.0% OOD**.
   - Failure analysis confirms 100% of sampled OOD failures occur on `long_chain` paths with `shortest_path_len >= 5` ($> K=4$), predicted with overconfident probability `0.0001`.
2. **Existing `tensor-logic` Audit (`~/projects/tensor-logic`, commit `3a14d45`):**
   - Confirmed to be a $\mathbb{Z}_2$ linear-subspace verifier (distinct from Domingos' Boolean/real `einsum` Tensor Logic) with an $O(2^d)$ exhaustive prover capped at 20 bits and 0 tests on `prover`/`compose`/`counter`.
   - Upgraded to an $O(d^3)$ $\mathrm{GF}(2)$ nullspace-basis prover in `twlab` (verified on 32-bit systems in milliseconds).

## 4. Unverified Claims & Open Questions
- Whether temperature annealing in `SoftTensorLogicEngine` recovers exact symbolic rules from gradient descent (`WP-011`).
- Whether test-time recursive iteration ($K_{\text{test}} > K_{\text{train}}$) or TRM/BDH closes the 14% OOD gap in `RUN-001` (`WP-012`).
- DigitalOcean credit balance and expiry date (`doctl` not yet installed).

## 5. Failed / Negative Experiments
- None yet (`RUN-001` confirmed the predicted light-cone failure mode on paths $> K$).

## 6. Current Blockers
- **DigitalOcean credit check:** `doctl` is not installed locally; requires manual billing check or `brew install doctl`.
- **LifeOps CLI:** `lifeops` binary not on PATH (check `~/projects/lifeops-v2` if you want automated LifeOps checkpoint sync).

## 7. Compute Consumed & Remaining Budget
- **Cloud GPU Spend:** `$0.00` (0 cloud instances provisioned).
- **Local Compute Consumed:** ~15 seconds total on Apple M5 Pro CPU (Tier 0).
- **Remaining Authorized Paid Budget:** `$0.00` (awaiting Director sign-off on `docs/compute/gpu_readiness_and_budget.md`).

## 8. Educational Progress
- Modules `M01`, `M02`, `M03` ready for Research Director completion (`education/exercises/ex01..ex03`).
- Reference test suite: 6/6 passing (`TWLAB_EDU_TARGET=reference pytest education/tests/test_comprehension.py`).

## 9. Next Highest-Value Work Packages (Proposed Batch 2)
1. **`WP-012` (WS03 — P1):** Test-time recursive depth scaling (TRM-style) & BDH comparison to test closing the 14% OOD gap in `RUN-001`.
2. **`WP-011` (WS01 — P1):** Differentiable rule learning via temperature-annealed `SoftTensorLogicEngine`.
3. **`WP-013` (WS04 — P1):** Associative memory & interference benchmark (Modern Hopfield vs. external memory).
4. **`WP-014` (WS05/WS10 — P1):** Implement `SciKnow-TWL v1` dataset generator and independent dimensional/conservation grader.
