# TWL Intelligence Measurement Harness V2 — Methodology, Literature Audit & Compute Estimates

**Version:** `v2.0.0` (strictly separate from V1 `dev_capability_eval.py`, which is preserved untouched as smoke-test telemetry).  
**Frozen Test Policy:** Uses validation/dev splits ONLY during development; `frozen_test_eval` (`03_frozen_eval_manifest.json`) remains completely untouched until Wave 3 `W3.3`.

---

## 1. Primary-Source Literature Audit

| Line of Research | Key Papers & Provenance | Core Methodology Adopted in TWL V2 | Pitfalls Avoided |
|---|---|---|---|
| **Pythia** | Biderman et al. (`arXiv:2304.01373`, ICML 2023) | Dense early checkpoint evaluation (`0, 1M, 5M, 10M, 25M, 50M, 100M, ...`) across matched data order to separate memorization from emergent capabilities. | Avoids Pythia's `73%–92%` embedding-parameter distortion at `<70M` by reporting both `total` and `non_emb` params + tokenizer-invariant BPB. |
| **DataDecide** | Magnusson et al. (`arXiv:2504.11393`, AI2 2025) | Multi-task OLMES evaluation with continuous likelihood-based metrics (`gold_prob`, `margin`) to overcome discrete accuracy floor effects below `150M`. | Avoids relying on noisy floor-effect tasks (`boolq`, `winogrande`) at `<150M` and keeps `ARC-Easy`, `SciQ`, `OpenBookQA`, and `BLiMP` as primary high-signal anchors. |
| **Grokking** | Power et al. (`arXiv:2201.02177`); Nanda et al. (ICLR 2023) | Tracks delayed generalization (train loss drops long before OOD generalization jumps) via **Track 4 developmental curves** + **Track 5 OOD operand splits**. | Never equates low training loss with OOD algorithmic generalization. |
| **Othello-GPT** | Li et al. (ICLR 2023, `arXiv:2210.13382`); Nanda et al. (2023) | Combines linear world-state probing (**Track 2**) with **causal activation patching** (**Track 3**) to prove internal world representations actually drive next-token predictions. | Probing alone is correlational; Track 3 causal patching verifies functional relevance. |
| **Physics of Language Models** | Allen-Zhu & Li (2023–2024, Parts 1–3.3) | Controlled synthetic worlds with strict entity/attribute separation to isolate **knowledge storage vs. knowledge manipulation** and multi-hop reasoning. | Prevents parametric-knowledge leakage by using freshly generated counterfactual entities (`AtlasWorld-200+`) in Track 1 & Track 5. |
| **The Birth of a Transformer** | Olsson et al. (Anthropic 2022); Edelman et al. (2024) | Dense early checkpoints (`1M–100M` tokens) capture the exact phase transition where induction heads and in-context copying emerge. | Standard wide checkpoints (`1B+`) miss the entire early induction-head phase transition. |
| **Controlled Representation Probing** | Hewitt & Liang (EMNLP 2019, `arXiv:1909.03368`); Kornblith et al. (ICML 2019, CKA) | **Selectivity = `acc(true_labels) - acc(random_control_labels)`** + spectral effective rank + linear CKA (`track2_representation.py`). | Prevents high-capacity probes from memorizing arbitrary labels in high-dimensional residual streams. |

---

## 2. V1 Defects Fixed in V2

| V1 Smoke-Test Limitation | V2 Resolution |
|---|---|
| Repeated templates & small question diversity | Diverse HF validation sets (`ARC-Easy`, `SciQ`, `OpenBookQA`, `BLiMP` 4 phenomena) + non-repeating procedural worlds (`eval_v2_harness.py`) |
| Answer-order bias (`gold = 0` fixed) | Deterministic per-item choice shuffling verified by acceptance test (`len(gold_dist) >= 3`) |
| Nonstandard Brier score `(p_g - 1)^2` | Strictly proper **multi-class Brier score** $\frac{1}{N}\sum_i \sum_c (p_{ic} - \mathbb{I}[c = y_i])^2 \in [0, 2]$ |
| Misleading small-N confidence intervals | Exact `N`, exact chance baselines, and Wilson 95% CIs reported per task |

---

## 3. Compute Estimates for Retrospective Evaluation on H200 (Awaiting Execution Approval)

| V2 Evaluation Job | Scope | Est. H200 Time | Est. Cost (`$4.47/hr`) |
|---|---|---:|---:|
| **Retrospective S1 Final Checkpoints (`13` models)** | Track 1 (`7` tasks × `100` items) + Track 2 (layerwise probes) + Track 3 (patching/ablation) | `~12 min` (`0.20 hr`) | **`$0.89`** |
| **Developmental Trajectory (`1` flagship × `10` ckpts)** | Tracks 1–3 across `0, 1M, 5M, 10M, 25M, 50M, 100M, 250M, 1B, 2.5B` | `~10 min` (`0.17 hr`) | **`$0.75`** |
| **Track 5 Learnability Probe (`3` S2 winners × `4` budgets)** | `10 / 100 / 1,000 / 10,000` verified examples (ID + OOD + dev BPB retention) | `~22 min` (`0.37 hr`) | **`$1.65`** |
| **Total Retrospective V2 Budget** | **All 5 tracks across Wave 1 checkpoints** | **`~0.74 hr`** | **`~$3.29`** |
