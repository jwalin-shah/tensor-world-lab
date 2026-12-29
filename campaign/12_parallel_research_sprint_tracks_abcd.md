# Tensor World Lab — Parallel Research Sprint (Tracks A, B, C & D)

**Date:** 2026-12-29  
**Project:** Tensor World Lab (`b445b431-6267-40b9-9eb0-cb166d0ed849`)  
**Policy:** Reuses and extends existing TWL infrastructure (`campaign/eval_v2/`, `campaign/multi_rep_world_gen.py`, `campaign/unified_model_registry_1m_2b.json`). Zero competing frameworks, zero frozen-test access, zero unauthorized GPU launches.

---

## Track A — Pretrained Model Intelligence Audit

### 1. Checkpoint & Literature Inventory
Reuses [unified_model_registry_1m_2b.json](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/unified_model_registry_1m_2b.json) (`26` verified HF configs) plus our newly saved TWL Stage `S1` checkpoints (`13` models, `0→300M` tok on `/mnt/scratch/wave1_out/s1/`):

| Family | Checkpoints & Intermediate Trajectory | Tokenizer & Vocab | Training Tokens & Corpus | Known Published Anchors |
|---|---|---|---|---|
| **TWL (Ours)** | `S1` (`10×30M @ 300M`, `3×125M @ 250M`), dense ckpts `0,1M,5M,10M,25M,50M,100M,250M,300M` | `4K/8K/16K/32K` BPE + `8K` WP | `M_edu_base_v1` (`1.0` epoch) | Measured 8-domain BPB: `125M` `FineWeb=1.215`, `Python=1.006` |
| **Pythia** (`arXiv:2304.01373`) | `14M/31M/70M/160M-deduped` (`154` intermediate steps: `0, 1M, ..., 300B`) | GPT-NeoX `50,304` untied (`73%–92%` emb!) | `300B` The Pile | Standard developmental curve reference |
| **DataDecide** (`arXiv:2504.11393`) | `4M–1B` × `25` recipes × `3` seeds (`30K+` ungated ckpts) | OLMo `50,280` tied | `1xC–5xC` (`0.4B–100B`) | `DCLM QC7-FW3` #1 at `1B` (`0.5006` OLMES) |
| **TinyStories / BabyLlama** | `TinyStories-1M/8M/33M`; `babylm/opt-125m-strict-2023` | GPT-2 `50,257` | `~0.4B` stories / `100M` BabyLM | Local M5 eval: `TinyStories-33M` `BPB=2.890` |
| **SmolLM2 / MobileLLM / R1** | `SmolLM2-135M/360M`; `MobileLLM-125M`, `MobileLLM-R1-140M-base` | `49K` / `32K` / `128K` | `2T–4T` / `1T` / `4.2T` | Local M5 eval: `SmolLM2-135M` `BPB=0.692` |
| **LFM2 / Qwen3** | `LFM2-350M`; `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base` | `65K` / `152K` | `10T+` / `36T` | Local M5 eval: `Qwen3-0.6B` `BPB=0.541` |

### 2. Known vs. Unresolved & Hypotheses
- **Known:** Embedding-to-body ratio strongly distorts `<150M` comparisons; domain-specific BPB reveals massive per-domain spreads (`S1_V02`: `Cosmopedia=0.969` vs `FineMath=1.415`).
- **Unresolved:** At what exact `(non_emb_params, raw_bytes_exposed)` threshold do **linearly probeable** entity/relation states emerge in frozen hidden layers *before* behavioral accuracy rises above chance?
- **Hypothesis `H_A1`:** Controlled linear probes (`Track 2` selectivity > `+0.15` over random-label control) detect relational & entity-attribute structure at `2×–5×` fewer pretraining tokens than behavioral multiple-choice accuracy (`Track 1`).

### 3. Methodology, Compute & Stopping Criteria
- **Reusable Tools:** [multidomain_bpb_eval.py](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/eval_v2/multidomain_bpb_eval.py), [twl_lm_eval_adapter.py](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/eval_v2/twl_lm_eval_adapter.py), [track2_representation.py](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/eval_v2/track2_representation.py).
- **Compute Estimate (awaiting approval):** Local M5 Pro (`~45 min`, `\$0`) for `≤160M` external anchors + `~0.25 hr` (`\$1.12`) H200 for all saved TWL checkpoints.
- **Stopping Condition:** Complete 8-domain BPB + `lm-eval` (`BLiMP`, `ARC-Easy`, `PIQA`, `HellaSwag`, `LAMBADA`) + Track 2 selectivity table across all anchors with Wilson 95% CIs.

---

## Track B — Minimum Viable Post-Training

### 1. Primary-Source Literature Audit
- **When Scaling Meets LLM Finetuning** (Zhang et al., ICLR 2024, `arXiv:2402.17193`): Fine-tuning loss scales as a multiplicative power law in **both** pretraining data/scale AND fine-tuning dataset size $D_f$; pretraining loss is a stronger predictor of downstream SFT sample efficiency than parameter count alone.
- **LIMA** (Zhou et al., NeurIPS 2023, `arXiv:2305.11206`): `1,000` curated examples elicit style/format alignment *only* when underlying capabilities already exist from pretraining ("Superficial Alignment Hypothesis").
- **Distilling Step-by-Step** (Hsieh et al., ACL 2023, `arXiv:2305.02301`) & **Teaching Tiny Minds / Orca / TinyStories-Instruct**: Intermediate rationale supervision reduces labeled data needed by `4×–10×` at `100M–770M` scales, but verbose rationales can hurt `<150M` models if capacity is saturated by imitation of filler text.
- **BabyLlama** (Timiryasov & Tastet, `arXiv:2308.02019`): Ensemble teacher distillation into a `58M` student trained on `10M` words outperforms direct pretraining of a `58M` model on BLiMP & SuperGLUE.
- **FLAN** (Wei et al. / Longpre et al., ICML 2023): Multi-task instruction diversity prevents single-task overfitting and improves zero-shot transfer, with diminishing returns below `~100M` params unless tasks share structured formats.

### 2. Known vs. Unresolved & Hypotheses
- **Known:** Pretraining exposure lowers the SFT data needed; distillation helps small students; `1,000` examples suffice for format elicitation on large models.
- **Unresolved:** For **`30M–125M`** models at intermediate pretraining (`100M`, `300M`, `2.5B` tokens), **which post-training regime** (`frozen_head` vs `full_sft` vs `distillation` vs `intermediate_reasoning`) achieves the best **adaptation-vs-forgetting Pareto frontier** at `16–16,384` examples on unseen entities & rules?
- **Hypothesis `H_B1`:** At `≤256` examples, `frozen_backbone_linear_head` matches `full_sft` on classification/intent/tool-selection with **`0.00` `dev_edu_bpb` forgetting**, while at `≥1,024` examples `full_sft` + concise intermediate reasoning wins on multi-step deduction & state tracking.

### 3. Controlled Screening Methodology, Compute & Stopping Criteria
- **Reusable Harness:** Extended [track5_learnability.py](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/eval_v2/track5_learnability.py) supporting all **6 regimes** (`random_init`, `pretrained_base`, `frozen_head`, `full_sft`, `teacher_distillation`, `intermediate_reasoning`), **8 atomic task families** (entity extraction, attribute binding, intent classification, arithmetic, logical deduction, state tracking, structured output, tool selection) with **disjoint unseen entities/rules**, and budgets `16, 64, 256, 1024, 4096, 16384`.
- **Screening Subset (avoid Cartesian explosion):** First screen **`3` checkpoints** (`init`, `300M` S1 winner, `2.5B` S3 winner) × **`4` regimes** (`base`, `frozen_head`, `full_sft`, `intermediate_reasoning`) × **`4` budgets** (`16, 64, 256, 1024`) × **`4` representative tasks** (entity extraction, state tracking, arithmetic, tool selection). Promote winners to `4,096 / 16,384` and distillation.
- **Compute Estimate (awaiting approval):** `~1.2 hr` H200 (`\$5.36`) for full screening subset (or `~20 min` on local M5 Pro for `30M` frozen-head/small-budget pilots).
- **Stopping Condition:** Stop scaling budget $D_f$ for any regime where ID gain `< +0.02` AND OOD gain `< +0.01` across a `4×` increase in examples, OR `dev_edu_bpb` forgetting exceeds `+0.15` BPB.

---

## Track C — Grounded Educational Curriculum

### 1. Audit of Existing TWL Generator & Literature
- **Existing TWL Asset:** [multi_rep_world_gen.py](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/multi_rep_world_gen.py) already generates `800` train / `100` dev / `100` frozen-test isolated synthetic worlds across **10 representations** (`stories`, `textbook`, `structured_facts`, `graph_triples`, `executable_ops`, `qa`, `counterfactuals`, `tool_calls`, `verified_derivations`, `abstention`), with zero entity overlap across splits.
- **Primary Literature:** **bAbI** (Weston et al. 2015), **CLUTRR** (Sinha et al. 2019 — systematic relational length generalization), **PrOntoQA** (`arXiv:2210.01240` — synthetic ontology deduction), **ProofWriter** (`arXiv:2012.13048`), **EWoK** (Ivanova et al. `arXiv:2405.09605` — world-knowledge minimal pairs), **SCAN / COGS** (Lake & Baroni; Kim & Linzen — compositional generalization), **Physics of LMs** (Allen-Zhu & Li — knowledge augmentation/rewriting required for extraction).

### 2. Controlling Information Exposure vs. Token Count vs. Compute
Different representations of the **exact same underlying world state** have very different token lengths (e.g., a structured triple `Entity=Vex, Rel=orbit, Val=420d` is `~12` tokens, whereas a story or textbook explanation of the same fact is `~60–120` tokens — a `5×–10×` disparity!). Therefore Track C enforces **two separate matched controls**:
1. **Matched Underlying World Exposure (`N_worlds = 500` identical worlds):** Measures learning per unit of *semantic information*.
2. **Matched Training Tokens & FLOPs (`T = 10M` tokens):** Measures learning per unit of *GPU compute*.

- **Hypothesis `H_C1`:** Under matched tokens (`10M`), `structured_facts + executable_ops + verified_derivations` yields **`≥ +15%`** higher held-out counterfactual grounding & abstention accuracy than `stories` or `textbook` prose alone.
- **Compute Estimate (awaiting approval):** `~0.8 hr` H200 (`\$3.58`) to compare 5 representation groups on a frozen `30M` & `125M` WSD pre-cooldown checkpoint (`5 × 10M` tokens each).
- **Stopping Condition:** Verify zero world/entity leakage between train and dev worlds before launch; stop any representation arm that degrades `dev_edu_bpb` by `> 0.10` without improving grounding.

---

## Track D — Composable Intelligence (Specialists vs. Monolithic Decoders)

### 1. Primary Literature & Existing TWL Baselines
- **GLiNER** (`arXiv:2311.08526`, bidirectional DeBERTa-v3 encoder for zero-shot NER, `50M–200M`), **ModernBERT** (`arXiv:2412.13663`, `149M` FlashAttn encoder), **LightGBM** (Ke et al., GBDT for structured/tabular features), **GNNs / Neural Algorithmic Reasoning** (CLRS-30; our own 5-seed proof in [local_phase3_5seed_rigorous.json](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/local_phase3_5seed_rigorous.json): `K12-StepSup GNN = 99.9% ± 0.2%` OOD on 12-hop reachability!), **TRM / Recursive Transformers**, and **Deterministic SQLite / Calculator / Datalog Verifiers**.

### 2. Matched-Budget Comparison Matrix
Compare on identical dev tasks (entity extraction, relation classification, multi-hop graph traversal, exact arithmetic, fail-closed verification) under **matched inference latency (`ms/query`)** and **matched weight memory (`MB`)**:
1. Monolithic `TWL-125M` / `SmolLM2-135M` decoder (`~250 MB` BF16)
2. Specialist Encoder (`ModernBERT-base` / `GLiNER-small` `~150M`)
3. Classical / Tabular (`LightGBM` + TF-IDF/n-gram features on host CPU, `< 5 MB`, `< 0.5 ms`)
4. Algorithmic GNN (`K12-StepSup`, `< 1 MB`, `99.9%` OOD)
5. Composable System (`TWL-30M/125M` intent/query parser + `GLiNER` extractor + deterministic SQLite/Python verifier)

- **Hypothesis `H_D1`:** A composable system (`TWL-30M` + specialist extractor + deterministic verifier) achieves **higher grounded accuracy and lower unsupported-answer rate (`< 2%`) at `< 50%` the latency and VRAM** of a monolithic `125M–600M` decoder.
- **Compute Estimate (awaiting approval):** `~0.0 hr` GPU for LightGBM/GNN/SQLite CPU baselines (runs locally on M5 Pro or H200's 20 free host vCPUs!) + `~0.5 hr` H200 (`\$2.24`) for encoder + composable end-to-end eval.

---

## Summary of Proposed Additional Compute (Strictly Gated — Zero Unauthorized Spend)

| Track | Local / Free CPU Work | Proposed H200 GPU Hours | Est. Cost (`$4.47/hr`) | Gate |
|---|---|---:|---:|---|
| **Track A** | External `≤160M` eval on M5 Pro (`\$0`) | `0.25 hr` | `\$1.12` | After `S1/S2` checkpoints saved |
| **Track B** | Screening harness + `30M` pilot on M5 Pro (`\$0`) | `1.20 hr` | `\$5.36` | After `S3` completes |
| **Track C** | World generation & leakage audit (`\$0`) | `0.80 hr` | `\$3.58` | Wave 3 `W3.1` mid-training |
| **Track D** | LightGBM + GNN + SQLite on host CPUs (`\$0`) | `0.50 hr` | `\$2.24` | Wave 3 `W3.2` composable eval |
| **Total** | **All 4 tracks** | **`2.75 hr`** | **`\$12.30`** | **Fits inside existing Wave 3 reserve; requires review before GPU execution** |
