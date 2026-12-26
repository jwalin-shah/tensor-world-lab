# Tracks A, B, and D — Parallel Experiment Report (Continued from `4a947f6`)

**Date:** 2026-12-25 | **Hardware:** Apple M5 Pro (48 GiB) | **Cloud Spend:** `$0.00`
**LifeOps Checkpoint:** `ckpt2-d6e7e9ecdbba4c9da328` (synchronized in TWL registry mirror; no local LifeOps API server running).

---

## Track A — Composable Intelligence (`runs/track_a_composable/TRACK_A_RESULTS.json`)
- **Explicit State Tracking vs. 5 Measured Neural Models (20 held-out tasks, 10 interp + 10 6-step OOD):**
  - `explicit-tensor-memory-tracker` (0 params): **100.0%** `[83.9%, 100.0%]`
  - `RWKV-4-169M` (169M): **20.0%** | `Mamba-130M` (129M): **10.0%** | `SmolLM2-360M-Instruct` (362M): **10.0%** | `Qwen2.5-Coder-0.5B` (494M): **10.0%** | `LFM2-350M` (354M): **0.0%**
- **Deterministic vs. Learned Specialist Routing (180-task held-out suite):**
  - Deterministic router: **100.0% routing acc** → **93.3% E2E** `[88.7%, 96.2%]` (**93.1% OOD**)
  - Learned MLP router (33,417 params, 0.031s train on disjoint seed=1001): **100.0% routing acc** → **93.3% E2E** (**93.1% OOD**)
  - Best single neural baseline (`LFM2-350M`): **53.3% E2E** (**26.7% OOD**) — composable routing delivers **+40.0 pts overall / +66.4 pts OOD**.
- **Atomic Classification, Rule Discovery & OOD Composition:**
  - Atomic classification: **100.0%** | Depth-2 OOD discovery: **100.0%** | Depth-3 OOD discovery: **100.0%** | Depth-4 compositional transfer: **100.0%**.

## Track D — Alternative Architectures Under Matched Compute Budgets (3 Seeds, `runs/track_d_alt_archs/TRACK_D_RESULTS.json`)

| Architecture | Params | Mean ID Acc | Mean OOD Acc (± std) | Mean Train Sec | Key Implication |
| ------------ | ------ | ----------- | -------------------- | -------------- | --------------- |
| **`trm-recursive`** | **4,201** | **100.0%** | **98.67% ± 0.94%** | 7.27s | #1 OOD; beats HRM with 2.9× fewer params (reproduces TRM 2025 claim) |
| **`hrm-dual-timescale`** | 12,209 | 99.0% | **97.00% ± 0.82%** | 2.65s | #2 OOD; tightest cross-seed variance |
| **`external-memory-gnn`** | 3,819 | 99.0% | **93.00% ± 3.56%** | 2.27s | Explicit visited-set memory beats looped & conventional |
| **`looped-gpt-bert-style`** | 3,329 | 99.0% | **88.00% ± 2.45%** | 3.16s | Shared looped block beats conventional with 2.5× fewer params |
| **`conventional-4layer`** | 8,449 | 99.0% | **83.00% ± 0.00%** | 0.58s | Fixed 4-hop light-cone ceiling caps OOD at 83% |

## Track B — 5-Seed JEPA Sweep & Continuous 2D PushT Manipulation (`runs/track_b_jepa/TRACK_B_RESULTS.json`)
- **5-Seed Matched-Architecture Sweep (`400` episodes, `30` epochs):**
  - `low_dist_1obj_h3`: Pixel AE `77.3% ± 3.8%` vs. JEPA `71.7% ± 17.7%` (JEPA exhibits higher cross-seed variance under mild distractors).
  - `high_dist_4obj_h3`: JEPA `5.2% ± 2.2%` (`inv=0.276`) vs. Pixel AE `4.3% ± 1.2%` (`inv=0.235`) — both underfit at 30 epochs/400 episodes (vs. 50 epochs/700 episodes where JEPA reached 26.0% & 0.603 invariance).
  - `high_dist_4obj_occ25_h3` (25% occlusion) & `high_dist_4obj_h5` (5-step rollout): severe degradation (`2.5%–5.5%`) for both, highlighting sensitivity to occlusion and multi-step rollout compounding.
- **Continuous 2D PushT Robotic Manipulation (16 stochastic distractor channels, 25 closed-loop episodes):**
  - **`jepa_latent_mpc`**: **36.0% success**, mean final block dist **`0.3319`** (best)
  - **`random_policy`**: 32.0% success, mean dist `0.3479`
  - **`obs_ae_latent_mpc`**: **24.0% success** (worse than random!), mean dist `0.3510` — reconstructing noisy sensor channels actively degrades closed-loop control.

## Track C — 100M-Token Local MLX Study (Running Live in Background)
- All 5 public HF streams verified `ok` (including inline `Avelina/python-edu-cleaned`), **0.0% 13-gram contamination** across 7,534 docs (7.52M unique fresh tokens).
- First 10M-token checkpoint (`adamw_100m_fresh`): reached in **77.85s** at **128.5K tok/s**, `val_loss = 4.8425`, `mc_probe_acc = 50.0%`. Full 100M fresh vs. equal wall-clock Muon vs. 500K repeated comparison completing in background.
