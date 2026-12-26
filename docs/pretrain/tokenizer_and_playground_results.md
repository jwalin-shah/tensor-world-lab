# Live Measured Results: Tokenizer Study (4K/8K/16K vs. SmolLM2) & Small Model Playground

**Hardware:** Apple M5 Pro (48 GiB Unified Memory), PyTorch 2.12.1 (MPS/CPU), MLX 0.33.0 / `mlx-lm` 0.32.2, `transformers` 5.27.1, `datasets` 5.2.0.
**Cloud Spend:** `$0.00`

---

## 1. Real HuggingFace Streaming Tokenizer Study (1,358 Streamed Train Docs)

Streamed live via `datasets(..., streaming=True)` (manifest `twl-corpus-s42-8eecc5a6055b6b8c`, 1,500 docs total, 0 duplicates, zero full-corpus downloads).
- **Streamed sources:** `fineweb-edu` (762), `finepdfs-edu` (388), `finemath-4plus` (266), `cosmopedia-v2` (84).
- **Verified limitation:** `HuggingFaceTB/smollm-corpus/python-edu` returned `0` text docs because it stores Software Heritage SWHIDs requiring S3/SWH hydration; use an inline-text code subset for live code streaming.

| Tokenizer | Vocab | English (B/tok) | Python (B/tok) | Math (B/tok) | Lean (B/tok) | Tool Calls (B/tok) | Mean (B/tok) | Tied Emb @ $d=256$ (% of 10M) | Untied Emb @ $d=256$ |
| --------- | ----- | --------------- | -------------- | ------------ | ------------ | ------------------ | ------------ | ----------------------------- | -------------------- |
| `twl-bpe-4k` | 4,096 | 3.325 | 2.385 | 1.984 | 1.924 | 1.745 | **2.273** | 1.05M (**11.55%**) | 2.10M |
| `twl-bpe-8k` | 8,192 | 4.290 | 2.487 | 2.068 | 1.984 | 1.894 | **2.545** | 2.10M (**20.70%**) | 4.19M |
| `twl-bpe-16k` | 16,384 | 4.926 | 2.694 | 2.142 | 2.228 | **2.342** | **2.866** | 4.19M (**34.30%**) | 8.39M |
| `smollm2-49k` | 49,152 | **6.333** | **3.031** | **2.305** | **2.352** | 1.978 | **3.200** | 12.58M (**61.03%**) | 25.17M |

**Key Finding:** For a **10M-parameter model**, `smollm2-49k`'s embedding table alone consumes **61% of total parameters** even when tied. **`twl-bpe-8k` (8,192 vocab)** is the sweet spot for `twl-10m` (20.7% tied embedding share), while **`twl-bpe-16k`** is strong for `twl-30m` / `twl-125m` (and already beats SmolLM2 on JSON tool calls: `2.34` vs `1.98` B/tok).

---

## 2. Small Model Playground Sweep (Actual Measured Parameters, Speed & 9-Domain MC Scores)

| Model | Backend / Device | Actual Params | Peak RSS (MB) | Gen tok/s | MC Overall | Mem | Interp | OOD | Status / Notes |
| ----- | ---------------- | ------------- | ------------- | --------- | ---------- | --- | ------ | --- | -------------- |
| `TinyStories-1M` | Transformers / CPU | **3,745,984** | 818 | 411.4 | 28.6% | 0% | 40% | 25.0% | GPT-2 50K vocab inflates "1M" to 3.75M |
| `TinyStories-8M` | Transformers / CPU | **19,702,528** | 754 | 444.3 | 42.9% | 100% | 40% | 37.5% | GPT-2 50K vocab inflates "8M" to 19.7M |
| `TinyStories-33M` | Transformers / MPS | **68,514,048** | 976 | 14.3 | 21.4% | 100% | 20% | 12.5% | Inflated to 68.5M total |
| `TinyStories-2Layers-33M` | Transformers / MPS | **78,748,672** | 1,233 | 52.2 | 35.7% | 0% | 60% | 25.0% | `TinyStories-82M` does not exist under `roneneldan/` |
| `SmolLM2-135M` (base) | Transformers / MPS | **134,515,008** | 3,953 | 10.5 | **57.1%** | **100%** | **60%** | **50.0%** | Strongest base MC score on 9-domain suite |
| `SmolLM2-135M` (base) | **MLX / Metal** | **134,515,008** | 3,953 | **42.4** | — | — | — | — | **4.0× faster** than Transformers MPS, 0.35s load |
| `SmolLM2-135M-Instruct` | Transformers / MPS | **134,515,008** | 2,171 | 46.7 | 35.7% | 100% | 40% | 25.0% | Base log-prob completion style favors base over instruct |
| `SmolLM2-135M-Instruct` | **MLX / Metal** | **134,515,008** | 2,171 | 22.2 | — | — | — | — | 0.56s load |
| `Qwen3-0.6B` | Transformers / MPS | **596,049,920** | 5,680 | 23.1 | 50.0% | 100% | 60% | 37.5% | Coherent counting & strong interpolation |
| `Qwen3-0.6B` | **MLX / Metal** | **596,049,920** | 5,680 | **67.7** | — | — | — | — | **2.9× faster** than Transformers MPS, 0.56s load |
| `MobileLLM-R1-140M` (base & reasoning) & `360M` | Transformers | — | — | — | — | — | — | — | **Gated on HF (HTTP 403)**: requires accepting FAIR Noncommercial license at `huggingface.co/facebook/MobileLLM-R1-140M` + `HF_TOKEN` |
| `Looped GPT-BERT` | Transformers | — | — | — | — | — | — | — | Declined uninspected `trust_remote_code=True` prompt (`Survivor613/BabyLM2026-Strict-Small-looped_GPT-BERT` registered for inspected load) |
