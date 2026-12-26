# E14: Expanded 2,000-Episode 6-Mechanism Dataset (`TWL-PhysBench-2K`), Visual RGB Permanence & Why 10M × 100B Tokens Needs Active Operators

**Date:** 2026-12-26 | **Hardware:** Local Apple M5 Pro (`$0.00` cloud spend, `9.44 s` full generation + training + 60-ep eval)  
**Tests:** **40/40** `pytest` passing | **Code:** [`src/twlab/robotics/expanded_physbench.py`](../../src/twlab/robotics/expanded_physbench.py)

---

## 1. Expanded Local Dataset (`1,984` Real MuJoCo Episodes Across All 6 Mechanisms)

1. **Curated Gravity × Friction Sliding (`1,000` train + `240` OOD unseen `μ × g`):**
   - Explicit table-boundary curation eliminated E13's table-fall outliers (`0.698 m` → **`0.1450 m`** OOD MAE at 1,000 episodes).
2. **Two-Body Collision & Hidden Mass Identification (`300` train + `80` OOD unseen masses `0.12, 0.60 kg`):**
   - **Learned MLP (`0.0100 kg` = `10.0 g` MAE) beat analytical 1D momentum conservation (`0.0171 kg` = `17.1 g` MAE)** by capturing real MuJoCo inelastic restitution and contact-friction losses during impact.
3. **Elasticity / Bounce Restitution (`240` train + `60` OOD):**
   - Enforcing MuJoCo's Nyquist contact constraint (`solref[0] = 0.020 >= 2 * dt`) yielded **`1.15 cm` (`0.0115 m`)** OOD peak bounce height MAE.
4. **Visual RGB Object Permanence (`96×128×3` MuJoCo Overhead Camera + Opaque Occluder Bridge):**
   - Per-frame pixel detector during full occlusion: **`29.90 cm` MAE** (loses block completely).
   - **`TinyVisualOcclusionJEPA` (`34,825` params, CNN + Latent GRU + SIGReg):** **`3.30 cm` MAE during full occlusion** (**9.1× better**) and **`2.26 cm`** when visible.

---

## 2. 60-Episode Multi-Seed Manipulation Benchmark (12 OOD Regimes × 5 Seeds)

| Architecture | Episodes | Success Rate (95% CI) | Mean Final Error | What It Proves |
| --- | ---: | --- | ---: | --- |
| **R0** Nominal (no learning, no probe) | 60 | **8.3%** `[3.6, 18.1]` | 129.58 cm | Fails whenever friction or gravity shifts |
| **R2** 1K-Ep Learned Inverse (**no probe**) | 60 | **15.0%** `[8.1, 26.1]` | 115.86 cm | **Offline data alone cannot identify hidden `μ·g` at `t=0`** |
| **R3** 1K-Ep Learned + Heuristic Retry | 60 | **46.7%** `[34.6, 59.1]` | 14.60 cm | Verification + directional retry recovers moderate shifts |
| **R4** **1K-Ep Learned + 1 Bounded ASID Probe** | 60 | **86.7%** `[75.8, 93.1]` | **3.70 cm** | **Expanded clean dataset + 1 active probe improves `80.0% → 86.7%` (`4.16 → 3.70 cm`)** |

---

## 3. Analysis: Will Feeding 100B Tokens to a 10M Model "Just Come Through"?

- **Local M5 Pro Runtime for 100B Tokens (`145.7K tok/s` compiled):** `~190.6 hours` (`~7.94 days` 24/7 continuous).
- **Cloud GPU Runtime (`~1.2M tok/s` est.):** `~23 hours` (`~$18–$100` depending on GPU).
- **Why brute-force 100B general web tokens on a dense 10M model saturates early:**
  - Chinchilla optimal for 10M is `~200M` tokens (`20 tok/param`); `100B` is **`10,000 tok/param` (500× overtraining)**.
  - At `~2 bits/param`, a 10M model (`~7.5M` non-embedding params) holds `~15–20 MB` of compressed weight information. Past `~2B–5B` general web tokens, factual interference plateaus validation loss, and even 135M–360M models trained on **trillions** of tokens still fail unseen-entity pointer binding (**E12**) and hidden-parameter physics (**E14 R2 = 15.0%**).
- **When large-scale token/episode training on a 10M model *DOES* come through:**
  - When those **1B–5B tokens/rollouts** train **reusable operators** (`Recurrent Depth + Pointer/Tool Retrieval + Verification + Active Physical Probing`) on randomized worlds & physics rollouts rather than memorizing static world facts!
