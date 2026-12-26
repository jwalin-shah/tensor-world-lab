# Local Experiment Report v2 — Eval Harness, Expanded Playground, Native MLX, Muon vs. AdamW & Structured JEPA

**Date:** 2026-12-25 | **Hardware:** Apple M5 Pro (48 GiB Unified Memory) | **Cloud Spend:** `$0.00`
**LifeOps Checkpoint Reference:** `ckpt2-ceda762e9cff4084a3e2` (mirrored here; production LifeOps was not mutated directly as no local LifeOps API server was running).

---

## 1. Repaired Evaluation Harness (`src/twlab/pretrain/eval_suite.py`)
- Scaled to **180 procedurally generated held-out tasks** (20 per domain × 9 domains), stratified into `memorization`, `interpolation`, and `ood`.
- Added true sandboxed executable Python grading (`exec_harness`), **13-gram contamination scanning** (`0.0%` contamination verified across 2,271 streamed HF train docs), **95% Wilson score CIs**, and **Expected Calibration Error (ECE)**.

## 2. Expanded Open Model Playground (90-Task Balanced 9-Domain Harness)

| Model | Architecture | Actual Params | Backend / tok/s | Overall Acc [95% CI] | ECE | Retr. Rank | State Track | Arith | Tool Sel | OOD Acc |
| ----- | ------------ | ------------- | --------------- | -------------------- | --- | ---------- | ----------- | ----- | -------- | ------- |
| `LiquidAI/LFM2-350M` | Hybrid Conv+GQA | 354.5M | TF MPS / 20.4 | **53.3%** [43.1, 63.3] | 0.165 | 0% | 0% | **100%** | **100%** | 26.7% |
| `Qwen2.5-Coder-0.5B-Instruct` | Dense Transformer | 494.0M | TF MPS / 13.6 (**MLX 57.0**) | **52.2%** [42.0, 62.2] | **0.142** | **80%** | 10% | 90% | 20% | 23.3% |
| `RWKV-4-169M-Pile` | Linear-Attn RNN | 169.3M | TF CPU / 70.7 | **48.9%** [38.8, 59.1] | 0.188 | 0% | 20% | 40% | 70% | **33.3%** |
| `SmolLM2-360M-Instruct` | Dense Transformer | 361.8M | TF MPS / 29.6 | **42.2%** [32.5, 52.5] | 0.270 | 0% | 10% | 90% | 80% | 16.7% |
| `Mamba-130M` | Selective SSM | 129.1M | TF CPU / 1.3 | **41.1%** [31.5, 51.4] | 0.246 | 0% | 10% | 30% | 70% | 23.3% |

**Architectural Implications:**
1. **In-context retrieval gap:** Pure recurrent/SSM/hybrid models (`Mamba-130M`, `RWKV-4-169M`, `LFM2-350M`) all scored **0%** on in-context retrieval ranking, whereas full-attention `Qwen2.5-Coder-0.5B` reached **80%** (with the best calibration, ECE `0.142`).
2. **Universal state-tracking failure:** Every tested model (<500M) collapsed to **0%–20%** on multi-step state tracking (`state_tracking`) and **16.7%–33.3%** on OOD regimes—confirming why explicit recurrence/symbolic verification (`WS01`/`WS03`/`WS10`) remains essential.
3. **MLX inference advantage:** MLX Metal delivered **4.2×** higher decode throughput on `Qwen2.5-Coder-0.5B` (`57.0` vs `13.6 tok/s`).

## 3. Native MLX Pretraining Calibration (`src/twlab/pretrain/mlx_trainer.py`)
- **Numerical Parity (`twl-10m`, 10,130,688 params):** Exact parameter match (`10,130,688 == 10,130,688`), `abs_loss_diff = 4.4e-5`, `max_abs_logit_diff = 2.19e-3` (Metal fused SDPA).
- **Measured Throughput (`bf16`, `batch=32`, `seq_len=256`, real HF corpus):**
  - **AdamW:** **128.9K tok/s** (~77.6s per 10M tokens, **2.26 GB** peak Metal RAM) — **15.7× faster** than initial PyTorch MPS smoke test!
  - **Muon:** **104.1K tok/s** (~96.3s per 10M tokens, **2.25 GB** peak Metal RAM).
- **Revised Local Projection:** 100M tokens of `twl-10m` runs locally on Apple M5 Pro in **~13–16 minutes for `$0`** (no cloud GPU needed for 10M-class pretraining!).

## 4. Multi-Seed 10M-Token AdamW vs. Muon Experiment (Real Streamed HF Corpus)
- **Corpus:** 2,555,382 train tokens / 129,162 val tokens streamed from FineWeb-Edu, FinePDFs-Edu, FineMath-4plus, Cosmopedia-v2 (`twl-bpe-8k`, **0.0% 13-gram contamination**).
- **Comparable 3-LR Tuning Budget (500K tokens each):**
  - AdamW: `3e-4` (`7.251`), `1e-3` (`7.063`), **`3e-3` (`6.900`)**
  - Muon: `0.01` (`6.807`), `0.02` (`6.683`), **`0.04` (`6.601`)**
- **2-Seed 10M-Token Results (`init_val_loss = 9.48`):**
  - **AdamW (`lr=3e-3`):** Seed 42 = `5.1516`, Seed 43 = `5.1542` → **mean `5.1529 ± 0.0013`**
  - **Muon (`muon_lr=0.04`):** Seed 42 = `5.0890`, Seed 43 = `5.0809` → **mean `5.0850 ± 0.0041`**
- **Finding:** Muon consistently outperforms AdamW by **−0.068 nats** across both seeds at equal tuning budget, at a ~19% throughput overhead from Newton-Schulz orthogonalization.

## 5. Structured-Distractor JEPA vs. Pixel Autoencoder (`src/twlab/benchmarks/jepa_structured.py`)
Environment: 16×16 (256-dim) visual world with 4 high-amplitude moving distractor blocks + 1 controllable agent (`Conv2d` spatial encoders).

| Model | Params | 1-Step Probe Acc | 3-Step Rollout Probe | Distractor Invariance (Cos) | Latent Planning Acc | Eff. Rank |
| ----- | ------ | ---------------- | -------------------- | --------------------------- | ------------------- | --------- |
| **`structured-jepa-vicreg`** | **31,688** | **26.0%** | **23.0%** | **0.6029** | **40.0%** | **9.46** |
| `structured-pixel-ae` | 55,032 | 4.5% | 2.5% | 0.0568 | 19.0% | 20.06 |

**Finding:** Under high-amplitude structured distractors, JEPA achieves **10.6× higher distractor invariance**, **9.2× higher 3-step rollout probe accuracy**, and **2.1× higher latent planning accuracy** with **42% fewer parameters** than pixel reconstruction—cleanly resolving the low-dim negative result from `E07`!
