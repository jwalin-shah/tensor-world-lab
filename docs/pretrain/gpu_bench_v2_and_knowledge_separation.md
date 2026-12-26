# Repaired `twl-gpu-bench` v2, Track C v2 Final (`edu_vs_exec`), & Randomized External-Knowledge 4-Kind Separation

**Date:** 2026-12-26 | **Hardware:** Apple M5 Pro (48 GiB) | **Cloud Spend:** `$0.00`
**LifeOps Checkpoint:** `ckpt2-38bde4fc439c464f8d4d` (synchronized in TWL registry mirror; production LifeOps untouched; zero cloud droplets launched).

---

## 1. Repaired `twl-gpu-bench` v2 (`src/twlab/benchmarks/gpu_bench.py`)

Fixed all 4 audited flaws from `95bbe75`:
1. **`B05`:** True OS-level concurrent worker processes (`multiprocessing.get_context("spawn")`), not a sequential Python loop.
2. **`B07`:** **Full-model horizontal fusion** of $K$ complete **10,130,688-parameter** 10-layer Transformer LMs (tied embeddings, batched QKV/O attention, SwiGLU MLP, cross-entropy, full backprop, independent AdamW states) in **both MLX and PyTorch**—replacing the audited 360K-param 2-matrix toy.
3. **Continuous telemetry:** Background `ContinuousTelemetrySampler` thread polling utilization & power during execution.
4. **Sustained measurement:** Minimum step & wall-clock floors (17–61 steps measured locally).

### Solo Uncontended Apple M5 Pro Leaderboard (`mlx`, `bf16`, `$0.00/hr`)
| Test | Description | Params/Model | BS×Seq×Conc | Steps | Throughput (tok/s) | Peak Mem (GiB) |
| ---- | ----------- | ------------ | ----------- | ----- | ------------------ | -------------- |
| `B01` | 10M baseline single job | 10,130,688 | 32×256×1 | 31 | **125,162** | 2.01 |
| `B02` | 30M scaling single job | 29,699,712 | 16×256×1 | 26 | **53,034** | 1.90 |
| `B03` | 125M larger model single job | 124,281,600 | 8×256×1 | 18 | **17,608** | 2.56 |
| `B04-bs64` | 10M max-batch (`bs=64`) | 10,130,688 | 64×256×1 | 17 | **132,282** | 3.55 |
| `B05-proc-x4` | 4 true OS concurrent 10M processes | 10,130,688 | 16×256×4 | 32 | **108,869** | 4.93 |
| `B06-compiled` | 10M **`mx.compile`** training | 10,130,688 | 32×256×1 | 36 | **145,703** (+13.1%) | 2.25 |
| `B07-full10m-x4` | Horizontally fused 4× **FULL 10M** LMs | 10,130,688 | 16×128×4 | 30 | **121,572** | **2.26** |

**Key Finding:** Full-model horizontal fusion (`B07-full10m-x4`: `121.6K tok/s`, `2.26 GiB`) beats 4 OS-level concurrent processes (`B05-proc-x4`: `108.9K tok/s`, `4.93 GiB`) by **+11.7% throughput at 2.2× lower GPU memory**—and `mx.compile` (`B06`) pushes solo `twl-10m` to **`145.7K tok/s`** (~11.4 min per 100M tokens locally for `$0`).

---

## 2. Completed Educational Text vs. Executable Exercises Ablation (`Track C v2`, 25M Tokens)

| Condition | Final Val Loss | 180-Task Acc [95% CI] | ECE | Interp | Mem | OOD |
| --------- | -------------- | --------------------- | --- | ------ | --- | --- |
| **`pure_edu_text_25m`** (Scheduled AdamW) | **4.1125** | **41.1%** [34.2, 48.4] | **0.225** | **51.7%** | 16.7% | 32.2% |
| `edu_plus_exec_exercises_25m` (20% synthetic templates) | 4.1641 | 32.8% [26.3, 39.9] | 0.324 | 34.5% | 16.7% | 32.2% |

**Honest Finding:** Naively mixing 20% rigid synthetic template exercises into 10M-param pretraining hurt both held-out validation loss (+0.052 nats) and 180-task accuracy (−8.3 pts, ECE +0.10).

---

## 3. Randomized External-Knowledge 4-Kind Separation (`src/twlab/experiments/randomized_world_knowledge.py`)

Evaluated across **40 completely re-randomized test worlds (160 queries)** separating Semantic, Factual, Procedural, and Epistemic knowledge:

| System | Overall Acc [95% CI] | Direct Fact | 2-Hop Procedural | Epistemic Missing | Epistemic Conflict |
| ------ | -------------------- | ----------- | ---------------- | ----------------- | ------------------ |
| `parametric-only-neural` | 23.1% [17.3, 30.2] | **0.0%** | 10.0% | 32.5% | 50.0% |
| `neural-plus-external-retrieval-unverified` | 50.0% [42.3, 57.7] | **100.0%** | **100.0%** | **0.0%** | **0.0%** |
| **`retrieval-plus-epistemic-verification`** | **100.0%** [97.7, 100.0] | **100.0%** | **100.0%** | **100.0%** | **100.0%** |

**Research Implication:** Separating factual storage into external memory solves dynamic world transfer (`0% → 100%`), **but retrieval alone still fails 100% of epistemic traps** (missing or contradictory evidence) until paired with an explicit epistemic verifier (`50% → 100%`).
