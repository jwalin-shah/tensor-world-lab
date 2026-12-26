# Track C — 100M-Token Local MLX Study: Equal Wall-Clock AdamW vs. Muon & Fresh vs. Repeated Data

**Date:** 2026-12-26 | **Hardware:** Apple M5 Pro (48 GiB, MLX Metal `bf16`, `batch=32`, `seq=256`) | **Cloud Spend:** `$0.00`
**Model:** `twl-10m` (**10,130,688 params**, tied embeddings, RoPE, RMSNorm, SwiGLU, `twl-bpe-8k`)
**Corpus:** All 5 public HF streams (`FineWeb-Edu`, `FinePDFs-Edu`, `Avelina/python-edu-cleaned`, `FineMath-4plus`, `Cosmopedia-v2`), 7,534 docs, **0.0% 13-gram contamination** vs. 180-task eval suite (`fresh = 7,518,396` unique train tokens; `repeated = 500,000` unique tokens; `val = 302,216` held-out tokens).
**Checkpoints Saved:** `runs/track_c_mlx_100m/*/checkpoints/tokens_{10M,25M,50M,100M}.safetensors`.

---

## 1. Equal Wall-Clock & Equal-Token Results (`777s` = 12.95 min budget)

| Condition | Unique Train Tokens | Tokens Seen | Wall Sec | Avg tok/s | Peak Metal MB | Val @ 60s | Val @ 180s | Val @ 360s | Final Val Loss | Final MC Probe |
| --------- | ------------------- | ----------- | -------- | --------- | ------------- | --------- | ---------- | ---------- | -------------- | -------------- |
| **`adamw_100m_fresh`** (`lr=3e-3`) | **7.52M** | **100.0M** | 776.9s | **128.7K** | 2,262 | 4.977 | **4.363** | **4.220** | **4.1484** | **55.0%** |
| **`muon_equal_wall_fresh`** (`muon_lr=0.04`, constant) | **7.52M** | 85.8M | 777.0s | 110.4K | 2,247 | **4.976** | 4.835 | 4.882 | 4.8021 | 50.0% |
| **`adamw_100m_repeated_500k`** (`lr=3e-3`) | 0.50M | 100.0M | 763.4s | 131.0K | 2,262 | 6.028 | 8.392 | 9.612 | **10.4189** | 45.0% |

### Token-Milestone Progression (`adamw_100m_fresh`)
- `0M`: `val_loss = 9.4824`
- `10M` (`77.9s`): `val_loss = 4.8425`, `mc_probe = 50.0%`
- `25M` (`193.0s`): `val_loss = 4.3460`, `mc_probe = 50.0%`
- `50M` (`400.5s`): `val_loss = 4.2161`, `mc_probe = 55.0%`
- `100M` (`776.8s`): `val_loss = 4.1484`, `mc_probe = 55.0%`

---

## 2. Key Scientific Findings

1. **Equal Wall-Clock & Longer Horizon Reverses the 10M-Token Muon Lead (Without Cosine Decay):**
   - At 60s (`~7M` tokens), Muon (`4.976`) matched/edged AdamW (`4.977`), consistent with our earlier 10M-token result.
   - Beyond ~20M tokens, constant-LR Muon (`muon_lr=0.04`) plateaued at `4.80–4.88`, while AdamW continued descending smoothly to **`4.1484`** (**−0.654 nats better** at equal wall-clock time `777s`!).
   - **Hypothesis for next run:** Constant orthogonalized step sizes in Muon require **cosine/WSD LR decay** past 10M–20M tokens; AdamW's second-moment accumulator naturally damps late-stage noise.
2. **Repeated Data Causes Catastrophic Validation Divergence:**
   - Repeating 500K unique tokens over 100M seen tokens (~200 epochs) caused `val_loss` to diverge from `6.03` (60s) to **`10.42`** (worse than random initialization `9.48`!) — a **+6.27 nat** penalty vs. 7.52M fresh tokens.
3. **Local M5 Pro Training Economics Confirmed:**
   - **285.8M total tokens** trained across 3 full runs in **~38.6 minutes total** at **2.26 GB Metal RAM** and **`$0.00`** cloud cost.
