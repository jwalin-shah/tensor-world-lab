# Tensor World Lab — Revised 96-Hour Stage-Gated Campaign & Pre-Execution Audit

**Date:** 2026-12-29 (`02:38 UTC` / `2026-12-28 18:38 PST`)  
**Project:** Tensor World Lab (`b445b431-6267-40b9-9eb0-cb166d0ed849`)  
**Cloud Status:** `0` active DigitalOcean droplets (`$0.00/hr`). **Do NOT launch until explicit owner authorization.**  
**Hard Teardown Deadline:** `2027-01-02 18:00 UTC` (`~111.4` hours remaining → `15.4`-hour safety buffer around a `96`-hour campaign).  
**Total 96h Planned Cost:** `96.0 hr × $4.47/hr = $429.12` (`48.2%` of `~$890` remaining DO credit; `~$460.88` reserve).

---

## 1. Exact DataDecide DCLM Quality Filtering & Reproducibility (Point 1)

Verified directly from `allenai/DataDecide-data-recipes/README.md` and repository file tree (`odc-by` license):

| DataDecide Recipe | 1B (`5xC`) Score | Exact Filtering Definition | Direct Obtainability & Reproducibility |
|---|---:|---|---|
| **`DCLM-Baseline (QC 7%, FW3)`** | **`0.5006`** (#1) | **Stage 1:** Top `7%` of `DCLM-Baseline` by DCLM fastText quality classifier. **Stage 2:** Filtered with **FineWeb-Edu classifier**, retaining only documents scored **`≥ 3`**. | **Directly obtainable:** `allenai/DataDecide-data-recipes` → `preprocessed/dclm/v0_rep32_ft7percentile_fw3/` (pre-tokenized `gpt-neox-olmo-dolma-v1_5` `.npy` shards). Lossless detokenization recovers exact UTF-8 text for TWL `4K–32K` tokenizers with zero classifier compute. Independently reproducible via `HuggingFaceFW/fineweb-edu-classifier` on `mlfoundations/dclm-baseline-1.0`. |
| **`DCLM-Baseline (QC 7%, FW2)`** | `0.4906` (#2) | Same top `7%` DCLM fastText + FineWeb-Edu classifier **`≥ 2`**. | Directly obtainable: `preprocessed/dclm/v0_rep32_ft7percentile_fw2/`. |
| **`DCLM-Baseline (QC FW 10%)`** | `0.4889` (#3) | `DCLM-Baseline` filtered directly by FineWeb-Edu classifier keeping **top `10%`**. | Directly obtainable: `preprocessed/dclm/v0_fw_top10p/`. |
| **`DCLM-Baseline (QC FW 3%)`** | `0.4844` (#4) | Same FineWeb-Edu classifier keeping **top `3%`**. | Directly obtainable: `preprocessed/dclm/v0_fw_top3p/`. |

**Actionable Result:** We include **`M_datadecide_dclm_qc7_fw3_exact`** directly in Stage S2 alongside our proposed **`M_edu_base_v1`** reference mixture and `M_smollm2_135m_adapted`, eliminating guesswork about whether raw `DCLM-Baseline` matches AllenAI's top-ranked recipe.

---

## 2. Multi-Budget, Per-Benchmark & Multi-Seed Proxy Validity Audit (Point 2)

Computed directly from `allenai/DataDecide-eval-results` (`task == 'olmes_10_macro_avg'` and all 10 individual tasks, `n = 25` recipes, `k = 3` seeds; saved in [datadecide_deep_audit.json](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/datadecide_deep_audit.json)):

### 2.1 Multi-Budget & Per-Seed `olmes_10_macro_avg` Proxy Correlations ($\to 150\text{M}$ & $1\text{B}$ at `5xC`)

| Proxy | `1xC` (~20% of 5xC): $\rho_{150M}$ / $\rho_{1B}$ (seed mean ± std) | `2.5xC` (~50% of 5xC): $\rho_{150M}$ / $\rho_{1B}$ (seed mean ± std) | `5xC` (100% final): $\rho_{150M}$ / $\rho_{1B}$ (seed mean ± std) |
|---|---|---|---|
| `4M` | `+0.224` / `+0.053` (`+0.045 ± 0.218`) | `-0.389` / `-0.372` (`-0.279 ± 0.087`) | `-0.561` / `-0.517` (`-0.345 ± 0.166`) |
| `10M` | `+0.145` / `-0.052` (`+0.004 ± 0.280`) | `+0.117` / `+0.161` (`+0.160 ± 0.123`) | `+0.379` / `+0.272` (`+0.264 ± 0.259`) |
| `16M` | `+0.377` / `+0.503` (`+0.295 ± 0.127`) | `+0.455` / `+0.296` (`+0.282 ± 0.155`) | `+0.707` / `+0.516` (`+0.363 ± 0.114`) |
| **`20M`** | `+0.410` / `+0.376` (`+0.308 ± 0.144`) | `+0.675` / `+0.576` (`+0.488 ± 0.267`) | **`+0.808` / `+0.637` (`+0.417 ± 0.240`)** |
| **`60M`** | `+0.652` / `+0.411` (`+0.235 ± 0.105`) | `+0.758` / `+0.542` (`+0.408 ± 0.130`) | **`+0.874` / `+0.728` (`+0.600 ± 0.015`)** |
| **`90M`** | `+0.835` / `+0.604` (`+0.461 ± 0.104`) | `+0.965` / `+0.728` (`+0.658 ± 0.069`) | **`+0.957` / `+0.731` (`+0.719 ± 0.060`)** |
| `150M` | `+0.891` / `+0.658` (`+0.573 ± 0.010`) | `+0.975` / `+0.731` (`+0.662 ± 0.039`) | `+1.000` / `+0.757` (`+0.732 ± 0.033`) |

### 2.2 Per-Benchmark (`5xC` final) Spearman $\rho \to 1\text{B}$
- **Predictable early (`10M–20M`):** `arc_easy` (`10M=+0.95, 20M=+0.93`), `mmlu` (`10M=+0.84, 20M=+0.86`), `arc_challenge` (`16M=+0.78, 20M=+0.78`).
- **Moderate (`20M–90M`):** `openbookqa` (`20M=+0.60, 90M=+0.76`), `piqa` (`20M=+0.58, 90M=+0.79`), `csqa` (`20M=+0.45, 90M=+0.65`).
- **Severe floor/noise effects (`<150M`):** `boolq` (`150M=+0.28`), `hellaswag` (`20M=-0.56, 150M=+0.57`), `winogrande` (`150M=-0.10`).

### 2.3 Critical Methodological Guardrails
1. **Single-seed `20M` variance is high (`±0.240`)** and **`1xC` is too short** (`20M` $\rho_{150M}=+0.410$). Therefore Stage S2 uses **`500M` tokens (`~1.6×–2.5×C` at `30M`) + 2 seeds** on the top 3 mixtures.
2. **Do NOT generalize DataDecide data-selection validity to architecture selection:** DataDecide holds architecture fixed. Therefore Stage S1 explicitly includes **three `125M` mini-transfer checks (`S1_X01/X02/X03`, `250M` tok each)** to empirically test whether `30M` depth-width and `16K→32K` vocabulary rankings transfer to `125M` before committing to Wave 2.

---

## 3. Local M5 Pro Evaluation: Exact Sample Counts, Chance Baselines & 95% Wilson CIs (Point 5)

**Diagnostic Pilot Caveat:** The local 11-model run in [local_1m_600m_bpb_grammar_eval.json](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/local_1m_600m_bpb_grammar_eval.json) used a fast smoke suite:
- **Edu BPB:** `N = 4` passages (`605` UTF-8 bytes total).
- **Grammar minimal pairs:** `N = 8` binary pairs (**chance = `0.500`**).
- **Grounding/reasoning probes:** `N = 6` items (`5 × 3-choice + 1 × 2-choice`, **exact chance = `0.361`**).

| Model | Edu BPB (`605B`) | Grammar (`k/8`, chance `0.50`) | Grammar 95% Wilson CI | Grounded (`k/6`, chance `0.361`) | Grounded 95% Wilson CI | Brier |
|---|---:|---:|---|---:|---|---:|
| `TinyStories-1M` | `2.698` | `5/8` (`0.625`) | `[0.31, 0.86]` | `1/6` (`0.167`) | `[0.03, 0.56]` | `0.264` |
| `TinyStories-33M` | `2.890` | `5/8` (`0.625`) | `[0.31, 0.86]` | `0/6` (`0.000`) | `[0.00, 0.39]` | `0.258` |
| `SmolLM2-135M` | **`0.692`** | `8/8` (`1.000`) | `[0.68, 1.00]` | `1/6` (`0.167`) | `[0.03, 0.56]` | `0.252` |
| `MobileLLM-R1-140M-base` | `0.808` | `8/8` (`1.000`) | `[0.68, 1.00]` | `2/6` (`0.333`) | `[0.10, 0.70]` | `0.256` |
| `mamba-130m-hf` | `0.899` | `8/8` (`1.000`) | `[0.68, 1.00]` | `3/6` (`0.500`) | `[0.19, 0.81]` | `0.253` |
| `rwkv-4-169m-pile` | `0.906` | `8/8` (`1.000`) | `[0.68, 1.00]` | `3/6` (`0.500`) | `[0.19, 0.81]` | `0.252` |
| `SmolLM2-360M` | `0.568` | `8/8` (`1.000`) | `[0.68, 1.00]` | `2/6` (`0.10–0.70`) | `[0.10, 0.70]` | `0.243` |
| `LFM2-350M` | `0.718` | `7/8` (`0.875`) | `[0.53, 0.98]` | **`5/6` (`0.833`)** | **`[0.44, 0.97]`** | **`0.212`** |
| `Qwen3-0.6B-Base` | **`0.541`** | `8/8` (`1.000`) | `[0.68, 1.00]` | **`5/6` (`0.833`)** | **`[0.44, 0.97]`** | `0.234` |

Because `N=6` and `N=8` produce wide CIs, all Stage S4 and Wave 3 H200 evaluations require **`N ≥ 200` items per capability** and **`≥ 1 MB` held-out educational BPB corpus** with Wilson 95% CIs.

---

## 4. Unique-Token, Disk & Download Throughput Verification (Point 9)

- **Verified HF unique-token availability (all ungated):**
  - `mlfoundations/dclm-baseline-1.0` (`7,196 GB`, `~3.8T` tok)
  - `HuggingFaceFW/fineweb-edu` (`5,836 GB`, `~1.3T` tok; `sample-10BT` = `10B` unique tok)
  - `HuggingFaceTB/smollm-corpus` (`673 GB`, Cosmopedia v2 `~28B` tok)
  - `HuggingFaceTB/finemath` (`149 GB`, `finemath-4plus` `~10B` tok)
  - `Avelina/python-edu-cleaned` (`6.05 GB`, `~2B` tok)
  - `allenai/DataDecide-data-recipes` (`v0_rep32_ft7percentile_fw3`, `odc-by`, tens of billions of tokens)
- **Disk & shard footprint:**
  - `15B` unique pretokenized `uint16` tokens (`V ≤ 65,536`) = **`30.0 GB`** on disk (`~60 GB` peak including raw parquet stream buffer).
  - `15` BF16 checkpoints of `TWL-125M` = **`3.75 GB`** per run (`<30 GB` across all 8 Wave 2 runs).
  - Fits with massive headroom on H200's **`3,840 GB` local NVMe scratch** (and even on the local Mac's **`176.5 GB` free SSD**).
- **Measured download throughput:** `15.9 MB/s` single-stream on local Mac (`Avelina/python-edu-cleaned`, `222.8 MB` in `14.02s`). On DO `atl1` (10 Gbps NIC) with parallel workers, `30 GB` downloads in `~3–8 minutes`, and CPU tokenization runs asynchronously on H200's `20+` vCPUs while S0/S1 execute.

---

## 5. Revised Full 96-Hour Stage-Gated Campaign (Points 3, 4, 6, 7, 8, 10)

All runs preserve dense early checkpoints at **`0, 1M, 5M, 10M, 25M, 50M, 100M` tokens**, then **`250M, 500M, 1B, 2.5B, 5B, 10B, 15B, 20B`** (plus `10%` WSD cooldown branches at `1B`, `5B`, and final step). Procedural worlds (`synthetic_worlds_10rep`) remain strictly separate until Wave 3.

| Wave / Stage | Scope & Controls | Planned Hours | Est. Cost | Stage Gate |
|---|---|---:|---:|---|
| **Wave 0 — `S0`** | Sustained H200 throughput matrix (`10M/30M/50M/125M` × `ctx 256/512/1024` × `V 4K/8K/16K/32K`, single vs `2× MPS`) | `0.75 hr` | `$3.35` | Recalibrate Wave 2 token budgets from measured `ctx=1024` rates |
| **Wave 1 — `S1`** | Controlled `30M` arch/vocab/BPE-vs-WP/tied-vs-untied/GQA/Muon screen (each run linked to `S1_CTRL_30M`) + **`3 × 125M` transfer checks** (`S1_X01–X03`) | `2.00 hr` | `$8.94` | Lock winning arch/vocab/opt per scale; verify `30M→125M` transfer |
| **Wave 1 — `S2`** | `30M` focused mixture screen (`500M` tok, 2 seeds on top 3): `M_edu_base_v1`, exact `DCLM-QC7-FW3`, `SmolLM2-135M`, `DCLM-QC7-FW3+Math/Code`, `FineWeb-heavy`, `TinyStories` neg-ctrl | `2.50 hr` | `$11.18` | Select winning foundation mixture (`M_edu_base_v1` vs `DCLM-QC7-FW3`) |
| **Wave 1 — `S3`** | Initial `125M` paired check (`2.5B` tok winner vs `SmolLM2-135M` control, `2× MPS`) | `4.25 hr` | `$19.00` | Verify `125M` loss curve, stability, and early checkpoint trajectory |
| **Wave 1 — `S4`** | Full-size frozen eval (`N≥200`/task, `≥1 MB` BPB, Wilson 95% CIs) | `2.50 hr` | `$11.18` | **Go/No-Go gate to unlock Wave 2** |
| **Wave 2 — Ext** | **Stage-gated large-token foundation training (`2× MPS`):** `10M` (`2×10B`, `3.1h`), `30M` (`2×20B`, `13.9h`), `50M` (`2×20B`, `18.0h`), `125M` (`2×13.5B`, `23.0h`) | **`58.00 hr`** | **`$259.26`** | Auto-bounded by S0 throughput & `58h` cap; continuous HF checkpoint sync |
| **Wave 3 — `W3.1`** | Controlled **10-rep synthetic-world mid-training** (text vs structured vs executable) from WSD pre-cooldown checkpoints | `8.00 hr` | `$35.76` | Measure counterfactual grounding & abstention transfer |
| **Wave 3 — `W3.2`** | Targeted **SFT / Distillation / bounded RLVR** on `TWL-125M` + `SmolLM2-135M` / `LFM2-350M` / `Qwen3-0.6B-Base` | `8.00 hr` | `$35.76` | Evaluate under strict fail-closed runtime |
| **Wave 3 — `W3.3`** | Full-size frozen final evals (`N≥200`, Wilson CIs) + early-checkpoint learning trajectories (`0→final`) + composable A–J matrix | `6.00 hr` | `$26.82` | Complete capability profiles & Pareto frontiers |
| **Wave 3 — `W3.4`** | Private HF artifact export, SHA256 verification, final LifeOps Next writeback, **verified droplet deletion** | `4.00 hr` | `$17.88` | **Hard teardown well before `2027-01-02 18:00 UTC`** |
| **TOTAL** | **Full 96-Hour Stage-Gated Campaign** | **`96.00 hr`** | **`$429.12`** | **`~$460.88` credit reserve + `15.4h` deadline buffer** |
