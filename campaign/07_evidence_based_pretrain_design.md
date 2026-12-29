# Tensor World Lab — Evidence-Based Architecture & Pretraining Design

**Date:** 2026-12-29  
**Project:** Tensor World Lab (`b445b431-6267-40b9-9eb0-cb166d0ed849`)  
**Status:** Non-billable design & local verification complete (`$0.00` cloud spend in this phase; `0` active DigitalOcean droplets).  
**Scope:** Scientifically justified architecture, tokenizer, dataset mixture, training schedule, and experimental proxy sizes for TWL `1M–125M` foundation-model research.

---

## 1. Primary-Source Evidence Matrix

All entries strictly separate **verified author findings**, **our local measurements/calculations**, and **open hypotheses**.

| Paper / Source | Provenance | Model Scale & Configs | Key Verified Findings | Limitations & Confounders | Implications for TWL |
|---|---|---|---|---|---|
| **DataDecide** (Magnusson et al., AI2 2025) | `arXiv:2504.11393`, `allenai/DataDecide-eval-results` (235,125 `macro_avg` rows downloaded & analyzed locally) | 14 sizes (`4M`–`1B`), 25 data recipes, 3 seeds, `1xC`–`5xC` Chinchilla, `V=50,280` tied | **Our calculation on raw parquet:** Proxy-to-150M / 1B Spearman $\rho$ collapses below `16M` (`10M`: $\rho_{150M}=-0.076$, $\rho_{1B}=+0.044$, coin flip). Sharp phase transition at **`16M–20M`** (`20M`: $\rho_{150M}=+0.842$, $\rho_{1B}=+0.779$, `pw=0.793`). Top 1B recipes are **DCLM-Baseline + FineWeb-Edu quality-filtered** (`0.5006` vs Dolma1.7 `0.3652`). | Fixed `50,280` vocab means `4M–14M` models are >70% embedding params; OLMES MC tasks have floor effects at `<16M`. | **Do NOT use `5M–10M` for data-mixture selection.** Minimum valid data-selection proxy is **`20M–30M` non-embedding** (or `30M` total with `V≤16K` tied). |
| **Scaling Laws with Vocabulary** (Tao et al., NeurIPS 2024) | `arXiv:2407.13623` | `33M`–`3B` non-embedding (`N_nv`), untied embeddings, Unigram-Normalized loss $\mathcal{L}_u$ (BPB-equivalent) | Optimal vocab params scale as $N_v^{\text{opt}} \propto N_{nv}^{\gamma}$ with $\gamma \approx 0.83$ (sublinear vs non-emb, so larger models need larger vocabs, smaller models need smaller vocabs). Compute-optimal $V$ is larger than param-optimal $V$ because embeddings cost 0 FLOPs per token in lookup. | Observed range starts at **`33M` non-emb**; predictions below `33M` are **extrapolations**. Untied embeddings used in main fit; weight tying halves param cost for a given $V$. | **8K vocab is NOT optimal at 125M** (Tao predicts `~28K` untied / `16K–32K` tied). Conversely, `50K–128K` vocabs waste `53%–92%` of params at `1M–30M`. Use **tokenizer-invariant BPB** for all cross-vocab comparisons. |
| **Gemstones** (McLeish et al., UMD 2025) | `arXiv:2502.06857`, `Gemstone-Models/Gemstone-*` (4,000+ checkpoints) | Width `256–3072`, depth `3–80`, up to `2B`, `V=50,304` untied (`Gemstone-512x13` verified via HF config: `51.51M` emb) | Systematic depth-vs-width and cooldown/WSD scaling grid shows wide-shallow models train faster (fewer sequential ops) while deeper-thinner models show better downstream reasoning at matched compute, with diminishing returns past aspect ratio $d/L \approx 24$–$32$. | Untied `50,304` vocab dominates `<100M` parameter counts; cooldown dynamics differ from pure cosine. | Test **deep-thin vs. balanced** at `30M` and `125M` under matched non-emb params and measure actual H200 `tok/s`, not just loss/step. |
| **MobileLLM / R1 / Pro / ParetoQ** (Meta, ICML 2024 & 2025) | `arXiv:2402.14905`, `facebook/MobileLLM-*` (verified HF configs + local M5 eval) | `125M` (`L=30, d=576, H=9/3, V=32K`), `R1-140M` (`L=15, V=128K`), `Pro-1B` (`L=30, d=1280, V=202K`) | Deep-thin (`L=30`) + GQA (`3:1`) + SwiGLU + embedding sharing beats shallow-wide at `125M/350M`. Immediate block-wise weight sharing adds `+0.7%–0.8%` accuracy at fixed weight memory (at higher FLOPs). **Our local eval:** `MobileLLM-R1-140M-base` wastes `52.7%` of weights on `128K` vocab (`BPB=0.808` vs `SmolLM2-135M` `0.692`). | `MobileLLM-125M` trained on `1T` tokens (extreme overtraining); `MobileLLM-Pro` breaks on `transformers 5.x` (`rope_theta=None`, requires `transformers>=4.51,<5`). | Adopt **deep-thin (`L=24–30` at `125M`), GQA (`3:1` or `4:1`), SwiGLU, tied embeddings** as TWL's primary architectural baseline; test block weight-sharing as a targeted ablation. |
| **SimpleStories** (Finke et al., 2025) | `arXiv:2504.09184`, `SimpleStories/SimpleStories-{1.25M..35M,125M}` | `1.25M` (`L=4,d=128`), `5M`, `11M`, `30M`, `35M` (`L=12,d=512`), `V=4,096` morphological WordPiece tied + GQA (`H=4/2..8/2`) | Replacing GPT-2's `50,257` BPE with a custom `4,096` WordPiece tokenizer reduces embedding overhead from `86%` to `14%–42%` at `1M–11M` and improves interpretability/feature monosemanticity. | Narrow synthetic story domain; `SimpleStories-125M` reverts to `V=50,257` GPT-2 config. | Directly motivates TWL's **4K vs 8K vs 16K** and **BPE vs WordPiece** controlled tokenizer ablation at `10M/30M/125M`. |
| **TinyStories** (Eldan & Li, 2023) | `arXiv:2305.07759`, `roneneldan/TinyStories-{1M,8M,33M}` | `1M` (`3.75M` total, `0.53M` non-emb), `33M` (`68.5M` total, `29.9M` non-emb), `V=50,257` | Fluent short-story generation emerges at `<10M` non-emb params on simplified vocabulary. **Our local M5 eval:** `TinyStories-33M` scores `Edu BPB=2.890`, `grammar=0.625`, **`grounded_acc=0.000`**! | Story fluency does **not** transfer to general English BPB, grammar, or grounded reasoning. | **Never use TinyStories as a primary foundation corpus** or treat story fluency as intelligence; use only as a controlled developmental ablation (`≤5%` or separate synthetic control). |
| **SmolLM / SmolLM2** (Allal et al., Hugging Face 2024–2025) | `arXiv:2502.02737`, `HuggingFaceTB/SmolLM2-{135M,360M}` | `135M` (`L=30, d=576, H=9/3, V=49,152` tied, `2T` tok); `360M` (`L=32, d=960, 4T` tok) | `135M` & `360M` use **single-stage** mixtures (`70%` FineWeb-Edu, `10%` Cosmopedia v2, `10%` Python-Edu, `10%` FineMath/Web — distinct from `1.7B`'s 4-stage `11T` curriculum). **Our local M5 eval:** `SmolLM2-135M` achieves `Edu BPB=0.692` and `grammar=1.000` (best in `<150M` class). | `2T` tokens is `~740x` Chinchilla; `135M` still struggles on strict grounded counterfactuals (`grnd=0.167` zero-shot). | Use `SmolLM2-135M` as the **gold-standard `135M` reference anchor** and distinguish its single-stage recipe from `1.7B` multi-stage recipes. |
| **RegMix / DoReMi / DoGE / Data Mixing Laws** | `arXiv:2407.01492` (RegMix), `2305.10429` (DoReMi), `2312.15035` (DoGE), `2403.16952` (DML) | RegMix: `512` runs of `1M` proxy + LightGBM surrogate → `1B` target; DoReMi: `280M` proxy | RegMix achieves `~90%` of target-scale mixing gains with `1M` proxies **only when fitting a surrogate over 512 simplex samples** (not 16!). DoReMi excess-loss reweighting is sensitive to reference-model choice and underperforms DCLM+FineWeb-Edu quality filtering in DataDecide. | Fitting a regression surrogate to only 16 mixtures overfits badly. RegMix `1M` proxies work for broad web domains, less verified for reasoning/grounding emergence. | Do **not** fit a LightGBM surrogate on 16 runs; instead use **targeted hypothesis-driven mixtures** screened at **`30M` (`20M+` non-emb)** with `300M–500M` tokens. |
| **Chinchilla / Beyond Chinchilla / Data-Constrained Scaling** | `arXiv:2203.15556`, `2305.16264` (Muennighoff), `2401.00448` (Sardana) | `70M`–`70B` | Compute-optimal training is `~20 tok/param` (`1xC`); inference-optimal small models benefit hugely from `5xC–100xC` overtraining (`125M` at `10B` tok = `4xC` total / `~4.2xC` non-emb). Repeating unique data up to **4 epochs** causes negligible degradation vs fresh tokens; past 4 epochs returns decay rapidly. | Applies to standard web text; high-density synthetic/educational repetition tolerance may be lower (memorization risk). | Keep unique tokens `≥ 2.5B` for a `10B`-token `125M` run (`≤ 4` epochs). Our H200 budget supports `1B–5B` tokens cleanly for `125M` (`~0.9–4.5 hrs` on H200). |
| **$\mu$P, Muon & WSD Scheduling** | Yang et al. (`2203.03466`), Keller Jordan (Muon 2024), Hu et al. (MiniCPM WSD `2404.06395`) | `10M`–`16B` | **WSD (Warmup-Stable-Decay)** matches Cosine while enabling branch-off cooldowns at any token budget (ideal for multi-horizon checkpoints). **Muon** (Newton-Schulz orthogonalized momentum on 2D hidden weights, AdamW on embeddings/1D) yields `1.3x–1.5x` compute speedup over AdamW on transformers when LR/weight-decay are tuned. | Muon requires careful LR decoupling (`lr_muon` vs `lr_adamw`) and can destabilize if applied to embeddings/LM head. | Use **WSD schedule** by default for all TWL runs (save stable-phase checkpoints + cooldown branches); run a controlled **AdamW vs. Muon** ablation at `30M` before `125M`. |

---

## 2. Quantitative Analysis of Released DataDecide & Vocabulary Scaling

All metrics below were computed directly from `allenai/DataDecide-eval-results` (`data/macro_avg-00000-of-00001.parquet`, saved in [datadecide_and_vocab_quantitative.json](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/datadecide_and_vocab_quantitative.json)).

### 2.1 DataDecide `5xC` Proxy-to-Target Correlation Across All 25 Recipes

| Proxy Size | Recipes ($n$) | Spearman $\rho \to 150\text{M}$ | Pairwise Acc $\to 150\text{M}$ | Spearman $\rho \to 1\text{B}$ | Pairwise Acc $\to 1\text{B}$ | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `4M` | 25 | `+0.489` | `66.3%` | `+0.344` | `62.0%` | Unreliable |
| `6M` | 25 | `+0.440` | `65.3%` | `+0.257` | `57.7%` | Unreliable |
| `8M` | 25 | `+0.237` | `57.3%` | `+0.124` | `54.3%` | Near-noise |
| **`10M`** | 25 | **`-0.076`** | **`46.7%`** | **`+0.044`** | **`51.0%`** | **Coin flip — do NOT use for data selection** |
| `14M` | 25 | `+0.405` | `64.0%` | `+0.469` | `66.0%` | Weak |
| **`16M`** | 25 | **`+0.755`** | **`78.0%`** | **`+0.781`** | **`80.7%`** | **Phase transition begins** |
| **`20M`** | 25 | **`+0.842`** | **`82.7%`** | **`+0.779`** | **`79.3%`** | **Minimum valid proxy** |
| **`60M`** | 25 | **`+0.953`** | **`91.7%`** | **`+0.851`** | **`82.7%`** | **High-fidelity proxy** |
| **`90M`** | 25 | **`+0.924`** | **`89.0%`** | **`+0.937`** | **`90.0%`** | **Near-ceiling** |
| `150M` | 25 | `+1.000` | `100.0%` | `+0.882` | `85.0%` | Target scale |
| `300M` | 25 | `+0.909` | `88.0%` | `+0.966` | `92.3%` | Reference |
| `750M` | 25 | `+0.896` | `87.3%` | `+0.975` | `94.3%` | Reference |

**Top vs. Bottom DataDecide Recipes at `1B` (`5xC`):**
- **#1:** `DCLM-Baseline (QC 7%, FW3)` — `1B=0.5006`, `150M=0.3569`, `20M=0.2420`
- **#2:** `DCLM-Baseline (QC 7%, FW2)` — `1B=0.4906`, `150M=0.3390`, `20M=0.2366`
- **#3:** `DCLM-Baseline (QC FW 10%)` — `1B=0.4889`, `150M=0.3493`, `20M=0.2423`
- **#4:** `DCLM-Baseline (QC FW 3%)` — `1B=0.4844`, `150M=0.3763`, `20M=0.2483`
- **#6:** `FineWeb-Edu` — `1B=0.4653`, `150M=0.3365`, `20M=0.2446`
- **Bottom:** `Dolma1.7` (`0.3652`), `Dolma1.6++` (`0.3598`).

### 2.2 Tao et al. (NeurIPS 2024) Vocabulary Scaling Applied to TWL Scales

Using Tao et al.'s empirical power law $N_v^{\text{opt}} \propto N_{nv}^{0.83}$ (anchored at $N_{nv}=100\text{M}, d=768, V_{\text{untied}}=24\text{K}$):

| TWL Scale ($N_{nv}$) | $d_{\text{model}}$ | Regime | Tao $V_{\text{opt}}$ (untied) | Tied Emb % @ `4K` | Tied Emb % @ `8K` | Tied Emb % @ `16K` | Tied Emb % @ `32K` |
|---|---:|---|---:|---:|---:|---:|---:|
| `1M` | 192 | **EXTRAPOLATION (<33M)** | `~2,048` | `44.0%` | `61.1%` | `75.9%` | `86.3%` |
| `5M` | 256 | **EXTRAPOLATION (<33M)** | `~6,144` | `17.3%` | `29.5%` | `45.6%` | `62.7%` |
| `10M` | 384 | **EXTRAPOLATION (<33M)** | `~7,168` | `13.6%` | `23.9%` | `38.6%` | `55.7%` |
| `20M` | 512 | **EXTRAPOLATION (<33M)** | `~9,216` | `9.5%` | `17.3%` | `29.5%` | `45.6%` |
| `30M` | 512 | **EXTRAPOLATION (<33M)** | `~13,312` | `6.5%` | `12.3%` | `21.9%` | `35.9%` |
| `50M` | 512 | **IN-RANGE** | `~20,480` | `4.0%` | `7.7%` | `14.4%` | `25.1%` |
| **`125M`** | 768 | **IN-RANGE** | **`~28,672`** | `2.5%` | `4.8%` | **`9.1%`** | **`16.8%`** |
| `300M` | 1024 | **IN-RANGE** | `~45,056` | `1.4%` | `2.7%` | `5.3%` | `10.1%` |

**Key Design Takeaway:** `V=8,192` is reasonable for `10M–30M` proxy experiments (`12%–24%` tied embedding fraction), **but is likely under-parameterized for `125M`**, where Tao et al. predict **`16K–32K`**. Conversely, `V=4,096` is superior for `1M–5M`. We must test `4K / 8K / 16K` (and `32K` at `125M`) using **tokenizer-invariant BPB** rather than raw per-token cross-entropy.

---

## 3. Unified Model Registry (`1M–2B`) & Local M5 Pro Evaluation

Verified directly from Hugging Face `config.json` ([unified_model_registry_1m_2b.json](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/unified_model_registry_1m_2b.json)) and evaluated locally on the Apple M5 Pro ([local_1m_600m_bpb_grammar_eval.json](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/local_1m_600m_bpb_grammar_eval.json)):

| Bucket | Repository | Arch | $V$ | $d$ | $L$ | $H / H_{kv}$ | Tied | Emb Params | Local Eval: Edu BPB | Grammar (8p) | Grounded | Brier |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `1M–5M` | `SimpleStories/SimpleStories-1.25M` | Llama/GQA | 4,096 | 128 | 4 | 4/2 | Yes | `0.52M` | — | — | — | — |
| `1M–5M` | `SimpleStories/SimpleStories-5M` | Llama/GQA | 4,096 | 256 | 6 | 4/2 | Yes | `1.05M` | — | — | — | — |
| `1M–5M` | `roneneldan/TinyStories-1M` | GPT-Neo | 50,257 | 64 | 8 | 16/16 | Yes | `3.22M` (**85.9%**) | `2.698` | `0.625` | `0.167` | `0.264` |
| `10M–15M` | `SimpleStories/SimpleStories-11M` | Llama/GQA | 4,096 | 384 | 6 | 6/2 | Yes | `1.57M` | — | — | — | — |
| `10M–15M` | `EleutherAI/pythia-14m` | GPT-NeoX | 50,304 | 128 | 6 | 4/4 | No | `12.88M` (**91.5%**) | — | — | — | — |
| `10M–15M` | `allenai/DataDecide-dclm-baseline-10M` | OLMo | 50,280 | 144 | 8 | 4/4 | Yes | `7.24M` | — | — | — | — |
| `20M–35M` | `SimpleStories/SimpleStories-30M` | Llama/GQA | 4,096 | 512 | 10 | 8/2 | Yes | `2.10M` | — | — | — | — |
| `20M–35M` | `EleutherAI/pythia-31m` | GPT-NeoX | 50,304 | 256 | 6 | 8/8 | No | `25.76M` (**83.1%**) | — | — | — | — |
| `20M–35M` | `allenai/DataDecide-dclm-baseline-20M` | OLMo | 50,280 | 192 | 8 | 4/4 | Yes | `9.65M` | — | — | — | — |
| `50M–70M` | `roneneldan/TinyStories-33M` (`68.5M` tot) | GPT-Neo | 50,257 | 768 | 4 | 16/16 | Yes | `38.60M` (**56.3%**) | `2.890` | `0.625` | **`0.000`** | `0.258` |
| `50M–70M` | `EleutherAI/pythia-70m-deduped` | GPT-NeoX | 50,304 | 512 | 6 | 8/8 | No | `51.51M` (**73.1%**) | — | — | — | — |
| `50M–70M` | `Gemstone-Models/Gemstone-512x13` | Llama/GQA | 50,304 | 512 | 13 | 4/2 | No | `51.51M` | — | — | — | — |
| `90M–150M` | `allenai/DataDecide-dclm-baseline-150M` | OLMo | 50,280 | 768 | 12 | 12/12 | Yes | `38.62M` | — | — | — | — |
| `90M–150M` | `HuggingFaceTB/SmolLM2-135M` | Llama/GQA | 49,152 | 576 | 30 | 9/3 | Yes | `28.31M` (21.0%) | **`0.692`** | **`1.000`** | `0.167` | `0.252` |
| `90M–150M` | `facebook/MobileLLM-125M` | MobileLLM | 32,000 | 576 | 30 | 9/3 | No | `36.86M` | — | — | — | — |
| `90M–150M` | `facebook/MobileLLM-R1-140M-base` | Llama/GQA | 128,256 | 576 | 15 | 9/3 | Yes | `73.88M` (**52.7%**) | `0.808` | `1.000` | `0.333` | `0.256` |
| `90M–150M` | `state-spaces/mamba-130m-hf` | Mamba SSM | 50,280 | 768 | 24 | — | Yes | `38.62M` (29.9%) | `0.899` | `1.000` | `0.500` | `0.253` |
| `150M–2B` | `RWKV/rwkv-4-169m-pile` | RWKV-4 | 50,277 | 768 | 12 | — | No | `77.22M` (45.6%) | `0.906` | `1.000` | `0.500` | `0.252` |
| `150M–2B` | `HuggingFaceTB/SmolLM2-360M` | Llama/GQA | 49,152 | 960 | 32 | 15/5 | Yes | `47.19M` (13.0%) | `0.629` | `1.000` | `0.333` | `0.243` |
| `150M–2B` | `LiquidAI/LFM2-350M` | LFM2 Hybrid | 65,536 | 1024 | 16 | 16/8 | Yes | `67.11M` (18.9%) | `0.718` | `0.875` | **`0.833`** | **`0.212`** |
| `150M–2B` | `Qwen/Qwen3-0.6B-Base` | Qwen3 GQA | 151,936 | 1024 | 28 | 16/8 | Yes | `155.58M` (26.1%) | **`0.541`** | **`1.000`** | **`0.833`** | `0.234` |
| `150M–2B` | `facebook/MobileLLM-Pro-base` | MobileLLM | 202,048 | 1280 | 30 | 20/4 | Yes | `258.62M` | *(needs tf<5)* | — | — | — |

---

## 4. Proposed TWL Architecture & Tokenizer Search

To avoid confounding embedding size with backbone capacity, every ablation is run under **two explicit controls**:
1. **Matched-Total-Parameters** (fixed weight memory / deployment footprint).
2. **Matched-Non-Embedding-Parameters** (fixed compute FLOPs/token in the transformer body).

### Recommended Search Grid (Screened at `30M`, Validated at `125M`)

| Axis | Candidates | Control Metric | Primary Hypothesis to Test |
|---|---|---|---|
| **Vocabulary Size** | `4,096` vs `8,192` vs `16,384` (and `32,768` at `125M`) | **Held-out Edu BPB**, fertility (`tok/word`), bytes/tok, H200 `bytes/s` | `16K` tied beats `8K` on BPB & H200 `bytes/s` at `125M`; `8K` or `4K` wins at `10M–30M`. |
| **Tokenizer Algorithm** | Byte-level BPE vs. Morphological WordPiece (SimpleStories-style) | Edu BPB, arithmetic digit-splitting accuracy, code token fertility | BPE with single-digit splitting matches or beats WordPiece on mixed Edu+Math+Code. |
| **Embedding Tying** | Tied vs. Untied | Matched-total & matched-non-emb BPB | Weight tying strictly dominates at `≤125M` under matched-total params. |
| **Depth vs. Width** | **Deep-thin** (`30M`: `L=18, d=384`; `125M`: `L=30, d=576`) vs **Balanced** (`30M`: `L=10, d=512`; `125M`: `L=16, d=768`) vs **Shallow-wide** (`30M`: `L=6, d=640`) | Held-out BPB, multi-hop reasoning, H200 `tok/s` & `bytes/s` | Deep-thin improves reasoning per param (MobileLLM), while balanced achieves `1.2x–1.4x` higher H200 throughput. |
| **Attention & Sharing** | MHA vs GQA (`3:1` / `4:1`) vs Immediate Block Weight-Sharing (`MobileLLM` style) | BPB, KV-cache footprint, H200 `tok/s` | GQA (`3:1`–`4:1`) preserves BPB while cutting KV-cache `3x–4x`; block sharing trades FLOPs for weight efficiency. |
| **Context Length** | `512` vs `1,024` (with `256` fast-screen control) | BPB on long docs, supplied-context grounding, H200 `tok/s` | `1,024` is needed for grounded multi-fact context without losing H200 utilization. |
| **Optimizer & Schedule** | **AdamW** vs **Muon** (2D weights) + **WSD** (Warmup-Stable-Decay) vs Cosine | Validation BPB at matched wall-clock & matched tokens | Muon + WSD yields `≥1.2x` faster wall-clock convergence than AdamW + Cosine at `30M` and `125M`. |

---

## 5. Optimal Experimental Proxy-Size Matrix (No Single Proxy Fits All)

| Research Question | Recommended Proxy Size | Token Budget / Run | Predictive Validity Evidence | Why Not Smaller? |
|---|---|---|---|---|
| **Data-mixture selection** | **`30M`** (`~26M` non-emb w/ `8K`–`16K` tied) | `300M–500M` tok (`1.5x–2.5xC`) | DataDecide `5xC`: `20M` achieves $\rho_{150M}=0.842$, $\rho_{1B}=0.779$; `60M` reaches `0.953`. | `4M–14M` are noise/coin-flip (`10M` $\rho_{150M}=-0.076$). |
| **Tokenizer & vocab size** | **`30M`** + **`125M`** spot check | `200M` tok (`30M`), `500M` tok (`125M`) | Tao et al. (2024): $V_{\text{opt}}$ shifts with $N_{nv}^{0.83}$; `30M` underestimates `125M` optimal $V$. | `5M–10M` severely penalizes `16K–32K` vocabs. |
| **Architecture (depth/width/GQA)** | **`30M`** (`2` seeds) → **`50M/125M`** confirm | `300M` tok | Gemstones & MobileLLM show depth-width rankings stabilize by `30M–50M` non-emb. | `5M–10M` is kernel-launch / HBM-overhead bound on H200. |
| **Optimizer & LR schedule (AdamW vs Muon)** | **`10M`** (stability) → **`30M`** (speedup) | `150M–300M` tok | Muon orthogonalization benefits grow with matrix rank ($d \ge 384$). | Tiny matrices (`d≤256`) understate Muon gains. |
| **Grounded reasoning & post-training learnability** | **`50M–125M`** (+ existing `135M–600M` baselines) | `1B–5B` pretrain + SFT probe | Our local M5 eval: `135M` hits `1.000` grammar but only `0.167` zero-shot grounding; `350M–600M` hit `0.833`. | `<30M` suffers floor effects on multi-step grounding. |

---

## 6. Recommended Foundation Corpus, Checkpoint Schedule & Novel Questions

### 6.1 Recommended Foundation Corpus (Educational Pretraining — Synthetic Worlds Kept Separate Initially)
Grounded in **DataDecide** (`DCLM-Baseline QC + FineWeb-Edu` = #1 across `150M–1B`) and **SmolLM2-135M** (single-stage `135M` champion):

| Component | Exact HF Source | Target Share (Base `M_edu_base`) | Evidence / Rationale |
|---|---|---:|---|
| **DCLM-Baseline (Edu/QC filtered)** | `mlfoundations/dclm-baseline-1.0` | **40%** | #1–#4 in DataDecide `150M` & `1B` (`0.5006` macro_avg); strong linguistic diversity. |
| **FineWeb-Edu (`score>=3`)** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | **35%** | #6 standalone in DataDecide (`0.4653`); core of `SmolLM2-135M` (`BPB=0.692`). |
| **Cosmopedia v2** | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | **10%** | Structured textbook/explanation density; proven in `SmolLM2-135M`. |
| **FineMath-4plus** | `HuggingFaceTB/finemath` (`finemath-4plus`) | **7.5%** | Highest-quality mathematical reasoning web text; avoids Dolma no-math degradation. |
| **Python-Edu** | `Avelina/python-edu-cleaned` | **7.5%** | Algorithmic/symbolic structure; improves structured query & tool-call learnability. |
| **TWL Procedural Worlds (`10-rep`)** | Local `campaign/synthetic_worlds_10rep/` | **0% in Base** *(controlled mid-train / post-train ablation only!)* | Kept strictly separate initially so foundation language competence is never confounded with synthetic world memorization. |

*Note:* Preserve `campaign/05_pretrain_16_mixtures.yaml` untouched as a historical archive, and run only **4–6 targeted mixtures** at `30M` (`300M` tok each) instead of 16 runs at `100M` tok.

### 6.2 Checkpoint Schedule (WSD Branching)
- **At `30M` proxy runs (`300M–500M` tok):** Save at `0` (init), `50M`, `150M`, `300M`, and `500M` (with final `10%` WSD cooldown).
- **At `125M` flagship runs (`2.5B–5B` tok):** Save at `0`, `100M`, `250M`, `500M`, `1B`, `2.5B`, `5B` (plus `10%` WSD cooldown branches at `1B`, `2.5B`, and `5B`) to mirror Pythia/DataDecide developmental trajectories and test **H8** (emergence of grounding & post-training learnability).

### 6.3 Remaining Genuinely Novel Research Questions (Not Answered by Prior Art)
1. **Tokenizer-controlled `10M–125M` proxy validity:** Does DataDecide's `<16M` collapse disappear when vocabulary size is scaled down from `50K` to `4K–8K` (removing the `70%–92%` embedding-parameter distortion)?
2. **Matched-non-emb vs. matched-total optimal architecture under H200 `bytes/sec`:** Does deep-thin (`L=30, d=576`) beat balanced (`L=16, d=768`) on **wall-clock-normalized** BPB and grounded reasoning at `125M`?
3. **Educational pretraining → strict fail-closed grounding transfer:** Holding base educational pretraining constant (`M_edu_base`), how much more sample-efficient is structured/executable mid-training (`synthetic_worlds_10rep`) vs. natural-language story/QA mid-training for **counterfactual adherence & abstention** at `30M–125M`?
4. **Muon + WSD at sub-150M with tied embeddings:** Does Muon's speedup hold when embeddings are tied and comprise `9%–20%` of weights?

---

## 7. Measured H200 Compute Economics (Zero Extrapolation From Synthetic TFLOPS)

Using our **verified H200 real-training measurements** (`campaign/h200_real_training_report.json`; `$4.47/hr`, `2× MPS` confirmed `+13.6%` faster than sequential):

| Experiment Stage | Config | Runs × Tokens | Measured H200 Rate | Est. Wall Time | Est. DO Cost |
|---|---|---|---:|---:|---:|
| **S1: Tokenizer & Arch Screen** | `TWL-30M`, `2× MPS` (`4K/8K/16K`, deep-thin vs balanced, AdamW vs Muon) | `8 runs × 300M` (`2.4B` tok) | `797k tok/s` agg (`2× MPS`) | `~0.84 hr` | **`$3.75`** |
| **S2: Focused Data-Mixture Screen** | `TWL-30M`, `2× MPS` (4–6 mixtures: `M_edu_base`, `SmolLM2-135M`, `DCLM-heavy`, `FineWeb-heavy`, `Math+Code+`, `TinyStories-ctrl`) | `6 runs × 400M` (`2.4B` tok) | `797k tok/s` agg (`2× MPS`) | `~0.84 hr` | **`$3.75`** |
| **S3: `125M` Flagship Pretrain (Winner + Control)** | `TWL-125M`, `2× MPS` (`M_edu_base` winner vs `SmolLM2-135M` adapted control, `V=16K` tied) | `2 runs × 3.0B` (`6.0B` tok) | `324k tok/s` agg (`2× MPS`) | `~5.14 hr` | **`$22.99`** |
| **S4: Grounding Mid-Train & Post-Train (10-rep)** | `TWL-125M` checkpoints + `SmolLM2-135M` / `Qwen3-0.6B` baselines | `~2.5 hr` mixed train+eval | Measured H200 | `~2.50 hr` | **`$11.18`** |
| **Total Proposed Phase Budget** | **All 4 stages** | **`10.8B+` fresh tokens** | **Measured H200** | **`~9.32 hr`** | **`~$41.67`** *(4.7% of `~$890` remaining credit)* |

> **Authorization Gate:** Zero cloud instances are running (`$0.00/hr`). No H200 droplet will be launched until explicit owner approval of [08_pretrain_design_manifest.json](file:///Users/jwalinshah/projects/tensor-world-lab/campaign/08_pretrain_design_manifest.json). Hard teardown deadline remains **`2027-01-02 18:00 UTC`**.
