# Checkpoint Evolution (180-Task Suite), Actual Visual 32×32 PushT & Track C v2 Audit Response

**Date:** 2026-12-26 | **Hardware:** Apple M5 Pro (48 GiB) | **Cloud Spend:** `$0.00`
**LifeOps Audit Reference:** `ckpt2-22485ed7fb4443bf9692` (source audit of `mlx_100m_study.py` at `12fb0f1`).

---

## 1. Retrospective 180-Task Checkpoint Trajectory (`adamw_100m_fresh`, 10M → 100M Tokens)

Replacing the audited 20-question probe with the **full 180-task (9-domain) suite + 95% Wilson CIs + ECE + per-layer effective rank** (`src/twlab/pretrain/checkpoint_playground.py`, CLI: `twlab ckpt-inspect`):

| Checkpoint | Val Loss | 180-Task Acc [95% CI] | ECE | Lang | Prog | Algo | Arith | Logic | State | Layer-0 → Layer-4 → Final Rank |
| ---------- | -------- | --------------------- | --- | ---- | ---- | ---- | ----- | ----- | ----- | ------------------------------ |
| `10M` | 4.843 | **40.0%** [33.1, 47.3] | **0.277** | 50% | 30% | 75% | 45% | 50% | 25% | `20.1 → 25.8 → 26.3` |
| `25M` | 4.346 | 28.3% [22.3, 35.3] | 0.360 | 50% | 30% | 25% | 20% | 50% | 20% | `20.5 → 29.2 → 28.5` |
| `50M` | 4.216 | 33.3% [26.9, 40.5] | 0.314 | 55% | 35% | 50% | 30% | 50% | 5%  | `20.3 → 27.9 → 28.0` |
| `100M` | **4.148** | 31.1% [24.8, 38.2] | 0.356 | **55%** | **50%** | 50% | 35% | 0% | **30%** | `18.5 → 28.7 → 26.8` |

**Key Findings:**
1. **Confirms the audit critique:** The old 20-question slice (`50% → 55%`) masked real behavior. On all 180 tasks, `val_loss` dropped −0.69 nats while aggregate reasoning accuracy peaked at 10M (`40.0%`) and drifted to `31.1%` as calibration worsened (`ECE: 0.277 → 0.356`) under 13× repetition and constant LR.
2. **Domain divergence:** Syntax-aligned domains (`language`: `50% → 55%`, `programming`: `30% → 50%`) improved monotonically while `retrieval_ranking` stayed at `0%` throughout.
3. **Interactive CLI ready:** `PYTHONPATH=src python3 -m twlab.cli ckpt-inspect --ckpt runs/track_c_mlx_100m/adamw_100m_fresh/checkpoints/tokens_100000000.safetensors --prompt "def compute_sum(n):" --eval-180`.

---

## 2. Actual Visual 32×32 PushT: Conv2d Visual-JEPA vs. Visual Pixel-AE (`src/twlab/experiments/visual_pusht_jepa.py`)

Rendered 32×32 grayscale images of a rotated T-block `(bx, by, theta)` + circular pusher + 3 moving visual distractors (1,000 visual transitions):

| Model | Params | Train Sec | Pose Probe $R^2$ (`bx, by, sin θ, cos θ`) | Visual Distractor Invariance (Cos) |
| ----- | ------ | --------- | ----------------------------------------- | ---------------------------------- |
| **`visual_jepa_vicreg`** | **29,648** | **5.92s** | 0.1735 | **0.6274** (**1.64× higher**) |
| `visual_pixel_ae` | 67,329 | 14.83s | **0.2332** | 0.3834 |

**Key Finding:** Directly from rendered 32×32 pixels, Visual-JEPA achieves **1.64× stronger visual distractor invariance** with **2.3× fewer parameters** and **2.5× faster training**, while Pixel-AE extracts slightly sharper single-frame pose $R^2$ at 1,000-frame scale—motivating larger multi-step visual rollouts.

---

## 3. Track C v2 Controlled Follow-Up (`src/twlab/experiments/track_c_v2_controlled.py`, Running Live in `task-388`)
- **Stratified Data-Diversity Ladder (25M seen tokens, Warmup 5% + Cosine Decay, zero slice confound — COMPLETE):**
  - `500K` stratified unique tokens: `val_loss = 7.7736`, `180-task acc = 38.3%`
  - `2.0M` stratified unique tokens: `val_loss = 4.6762`, `180-task acc = 35.6%`
  - `8.0M` stratified unique tokens: **`val_loss = 4.1076`** (beats our 100M constant-LR run `4.148` in **4× fewer tokens** thanks to Warmup + Cosine LR decay!), `180-task acc = 30.6%`
- *Currently finishing:* 2-seed Scheduled AdamW vs. Scheduled Muon (equal 25M tokens & equal wall-clock) + Educational Text vs. Executable Exercises ablation.
