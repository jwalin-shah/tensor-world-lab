# Tensor World Lab — Live Research Status View

**Last Updated:** 2026-12-25
**Status:** **ALL LOCAL BATCHES (Milestone 1 + Batch 2 + Batch 3 + Batch 4) COMPLETE & VERIFIED**
**Test Suite:** `24/24` passing in `2.58s` | **Full Experiment Suite (`E02`–`E10`):** `39.22s` on Apple M5 Pro (`$0.00` cloud spend)

---

## 1. Workstream Status (All 12 Active & Verified Locally)
| ID | Workstream | Completed Experiment(s) | Key Verified Result |
| -- | ---------- | ----------------------- | ------------------- |
| WS01 | Mathematical foundations | `E01`, `E02` | Exact Boolean closure 100% ID/OOD; 6-param SoftTensorLogic learns exact rule (100% OOD, `w_rev=0.009`); $O(d^3)$ GF(2) prover scales to 32+ bits |
| WS02 | World representations | `E06` | Sparse graph matches dense tensor (100% 3-hop) at 7× less RAM; rank-8 SVD degrades 87% → 75% |
| WS03 | Alternative architectures | `E01`, `E03` | 3-seed OOD reachability: TRM (4.2k params) **98.7%**, Adaptive-K GNN **98.7%**, Mini-BDH (1.7k params) **90.3%** vs. Fixed-K GNN **86.0%** |
| WS04 | Knowledge & memory | `E04` | External KV 100% all axes; Modern Hopfield 41.7% post-update adaptability; Titans-surprise 100% adaptability / 94.4% retention in fixed size |
| WS05 | Reasoning | `E01`, `E05` | `SciKnow-TWL v1` (800 items): symbolic 100% everywhere vs. memorized baseline **3.0%** on counterfactual laws |
| WS06 | World models (JEPA) | `E07` | **Negative/nuanced result:** Pixel AE (93.1% 3-step) beat Mini-JEPA (74.4% 3-step) on low-dim mild-noise grid; motivates high-dim visual distractor test |
| WS07 | Causal intelligence | `E08` | Passive 0% DAG recovery (SHD 3.5); Random interventions 100% (3.42 ints); Active info-gain 100% (**2.25 ints**, −34%) |
| WS08 | Digital intelligence | `E09` | Hypothesis-Test-Verify 100% (12/12, 0 side-effects) vs. Open-Loop 25% (3/12) |
| WS09 | Physical intelligence | `E10` | Physics-informed symplectic (74 params): **0.00024** OOD MSE (4.75% energy drift) vs. Unconstrained MLP (2,594 params): **0.7018** MSE (30.0% drift) |
| WS10 | Verification | `E01`, `E05`, `E09` | Independent oracles, dimensional verifier, Wilson CI, ECE, and zero-side-effect sandbox checks active |
| WS11 | Research infrastructure | `twlab` CLI | `twlab run-all`, `twlab reproduce`, 24/24 tests passing, GitHub published at `jwalin-shah/tensor-world-lab` |
| WS12 | Education | `M01`–`M06` | 6 modules, 6 no-spoiler exercises, 6 references, 9/9 comprehension tests passing |

## 2. Compute Consumed & Budget
- **Cloud GPU Spend:** `$0.00` (0 cloud droplets launched).
- **Local Compute Consumed:** ~55 seconds total across `E01`–`E10` + tests on Apple M5 Pro.
- **Next Cloud-Gated Frontier (Optional, Requires Director Sign-off):** Full-scale TRM on ARC-AGI-1/Sudoku-Extreme, BDH-GPU at 100M–1B params, and high-dim Video/Image V-JEPA 2 on DigitalOcean L40S/H100.
