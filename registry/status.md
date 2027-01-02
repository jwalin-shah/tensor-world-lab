# Tensor World Lab — Live Research Status View (LifeOps Mirror / Evidence Log)

**Last Updated:** 2026-12-26
**LifeOps Checkpoints:** `ckpt2-ceda762e9cff4084a3e2`, `ckpt2-d6e7e9ecdbba4c9da328`, `ckpt2-22485ed7fb4443bf9692`, `ckpt2-38bde4fc439c464f8d4d`, `ckpt2-4131f972a5e14f70bc8f`, `ckpt2-b0b2baa615f044e0a069`, & `ckpt2-1c202cb376cc4dd4b03f` — **Synchronized in TWL registry mirror** (production LifeOps untouched).
**Test Suite:** **40/40** `pytest` passing | **Cloud Spend:** `$0.00` (0 DigitalOcean droplets launched)
**Latest Reports:** `docs/robotics/expanded_physbench_and_100b_scaling_analysis.md` (**E14**: 1,984-episode 6-mechanism MuJoCo dataset in `9.44s`, 2-body collision MLP `10.0g` mass MAE beating analytical `17.1g`, Visual-JEPA RGB occlusion `3.30 cm` vs `29.90 cm`, and 60-ep 5-seed **R4 reaching `86.7%` `[75.8, 93.1]` / `3.70 cm` error**), `docs/robotics/cyberwave_physical_intelligence_report.md` (**E13**), `docs/pretrain/operator_mechanics_100k_1m_report.md` (**E12**).

---

## 1. Verified Results — Core Lab (WS01–WS12, `E01`–`E10`)
- All 10 local experiments (`E01`–`E10`) verified and logged in `registry/experiments.yaml` (total runtime 39.22s on Apple M5 Pro).
- 6 educational modules (`M01`–`M06`), 6 no-spoiler exercises, 6 references, 9/9 comprehension tests passing.

## 2. Verified Results — Small Model Pretraining Infrastructure (Sections 1–8)

### Completed & Verified Locally
1. **Exact Model Architectures (`src/twlab/pretrain/model.py`):**
   - Tied embeddings, RoPE, RMSNorm, SwiGLU verified with exact deduplicated parameter accounting:
     - `twl-10m`: **10,130,688** params (`vocab=8192`, `d=256`, `L=10`)
     - `twl-30m`: **29,699,712** params (`vocab=8192`, `d=384`, `L=15`)
     - `twl-125m`: **124,281,600** params (`vocab=8192`, `d=768`, `L=16`)
2. **AdamW vs. Muon MPS Smoke Test (`src/twlab/pretrain/{optimizers,trainer}.py`):**
   - Measured live on Apple M5 Pro MPS (`twl-10m`, 32,768 tokens, milestone checkpointing & resume verified):
     - **AdamW:** `8,198 tok/s`, val loss `9.0801` → `3.9945` (4.00s)
     - **Muon (5-step Newton-Schulz on 2D hidden weights + AdamW on emb/1D):** `8,146 tok/s`, val loss `9.0801` → `1.7603` (4.02s)
3. **Model Playground Live Verification (`src/twlab/pretrain/playground.py`):**
   - Loaded & evaluated `roneneldan/TinyStories-1M` via `transformers`: **3,745,984 actual params** (embedding overhead exposed!), **411.35 tok/s** CPU, **818.45 MB** peak RSS, **28.57%** on 9-domain MC suite (`40%` interpolation, `25%` OOD, `0%` arithmetic memorization).
   - Registry wired for TinyStories 1M/8M/33M/82M, SmolLM2-135M (base/instruct), MobileLLM-R1 140M/360M, Qwen3-0.6B, Looped GPT-BERT.
4. **Tokenizer Experiments (`src/twlab/pretrain/tokenizer_exp.py`):**
   - Verified `HuggingFaceTB/SmolLM2-135M` (49,152 vocab): **3.20 bytes/tok** across English/Python/Math/Lean/Tool-Calls, but its embedding table alone consumes **12.58M params (61.03% of a 10M-class tied model!)**.
   - Verified 4K/8K/16K byte-level BPE training strictly on train split (note: offline smoke subset capped at 962 merges; requires streaming real HF shards for full 4K vs 8K vs 16K divergence).
5. **Independent 9-Domain Executable Eval Suite (`src/twlab/pretrain/eval_suite.py`):**
   - Covers language, arithmetic (mem/interp/OOD), executable Python programming, algorithmic transfer, state tracking, logical deduction, uncertainty abstention, retrieval ranking, and tool selection. Deterministic non-neural baseline scores **100.0%** across all 16 tasks.
6. **Public Corpus Pipeline (`src/twlab/pretrain/corpus.py`):**
   - Streaming mixture (40/20/20/15/5%), exact SHA-256 deduplication, zero-leakage document-level splits, 100M/500M/1B/2B configs, `axioms_data_included: false`.
7. **Custom-Data Ablations (`configs/pretrain/custom_data_ablations_DISABLED.yaml`):**
   - Scenarios A/B/C/D scaffolded and **explicitly disabled** (`enabled: false`) until public baseline is established.

### Proposals / Pending Execution (Not Yet Executed)
- **Real HuggingFace streaming corpus pull** (requires `uv pip install datasets` to stream FineWeb-Edu / FinePDFs-Edu / python-edu / FineMath / Cosmopedia shards for full 4K/8K/16K tokenizer & 100M-token `twl-10m` run).
- **MLX backend benchmarks** (requires `uv pip install mlx mlx-lm`).
- **Full playground sweep** across SmolLM2-135M, MobileLLM-R1 140M/360M, Qwen3-0.6B.
- **DigitalOcean credit check & capped 2M-token CUDA calibration** (`scripts/do_pretrain_bootstrap.sh`; requires `doctl` / billing console check + explicit HomeBase/Bridge authorization).

## 3. Current Blockers
1. `datasets`, `mlx`, `mlx-lm` not yet installed in local Python environment.
2. `doctl` not installed / no `DIGITALOCEAN_ACCESS_TOKEN` set — cannot programmatically query DO credit expiration or GPU quota yet.
3. Production `lifeops` CLI not on PATH — status mirrored cleanly in `registry/status.md`.

---

## H200 language-model campaign (2026-12-29/30, droplet 634966512), reconstructed 2027-01-02

This section supersedes the "Cloud Spend: $0.00" line above for this period. The droplet's modelled spend was about $449 as of 2027-01-02 08:00Z.

- Reports: `docs/pretrain/h200_wave0_wave1_report.md` and `docs/posttrain/h200_posttrain_b_to_e_report.md`.
- Registry entries: `H200-W0` through `H200-DECISION-CPU` in `registry/experiments.yaml`.
- Rescued droplet-only files, with md5s: `campaign/h200_artifacts/README.md`.
- Supported:
  - BPE-16k is the best tokenizer at 30M.
  - The FW-edu 70/30 mix has the lowest dev-edu bpb (1.2052 at 125M / 2.5B tokens).
  - Throughput is 436k tok/s sustained at 125M.
- Invalidated or needing re-evaluation:
  - the S4 capability gate;
  - E5 100%;
  - 100% abstention;
  - the layer-26 localization;
  - the replay and retention results.
