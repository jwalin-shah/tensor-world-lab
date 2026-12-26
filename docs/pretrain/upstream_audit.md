# Section 1: Upstream Pretraining Infrastructure & Model Audit

> **Status:** Initial audit complete. Upstream commit hashes should be pinned at clone/submodule time before any multi-hour confirmatory run.

## 1. Reusable Open-Source Training Implementations

| Project | Upstream URL | License | Key Reusable Components | Reuse Decision in `twlab` |
| ------- | ------------ | ------- | ----------------------- | ------------------------- |
| **Nanochat** (Karpathy) | https://github.com/karpathy/nanochat | MIT | Clean end-to-end minimal LLM pretraining + BPE tokenizer + Muon/AdamW + eval harness | **Primary reference** for clean single-repo pretraining + tokenizer + eval structure |
| **modded-nanogpt** (KellerJordan) | https://github.com/KellerJordan/modded-nanogpt | MIT | **Muon optimizer** (5-step quintic Newton-Schulz orthogonalization), RoPE, RMSNorm, zero-overhead speedrun tricks | **Reused algorithmically** in `src/twlab/pretrain/optimizers.py` (`newton_schulz_5` + `Muon`) |
| **SmolLM2** (HuggingFaceTB) | https://github.com/huggingface/smollm | Apache-2.0 | `HuggingFaceTB/SmolLM2-135M` tokenizer (49,152 BPE), FineWeb-Edu / FineMath / Cosmopedia mixture curation & nanotron configs | **Reused directly** for tokenizer comparison (`tokenizer_exp.py`), corpus sourcing, and 135M playground baseline |
| **MobileLLM-R1** (Meta) | https://huggingface.co/facebook/MobileLLM-R1-140M | FAIR Non-Commercial / MobileLLM License (verify exact terms before commercial use) | Deep-and-thin GQA architecture, tied embeddings, 140M/360M reasoning checkpoints | **Reused in playground** (`playground.py`) as sub-400M reasoning reference |
| **L20-Edu-135M** | https://github.com/yinli-systems/l20-edu-135m-pretrain (`arXiv:2606.22189`) | Apache-2.0 | Single-GPU (NVIDIA L20) 13B-token study (10B FineWeb-Edu + 3B edu/code/math/reasoning), cross-source MinHash/LSH dedup, negative-result audit of GRPO RLVR at 135M scale | **Reference** for single-GPU 135M data-efficiency & RLVR limits |
| **BabyLM** | https://github.com/babylm/evaluation-pipeline-2025 | Apache-2.0 | Sample-efficient eval harness (`lm-evaluation-harness` wrapper) for Strict (100M-word) / Strict-Small (10M-word) tracks | **Design reference** for 100M-token developmental pretraining & `Survivor613/BabyLM2026-Strict-Small-looped_GPT-BERT` (12.18M params, 4 layers × 12 loops) |
| **Tiny Recursive Models (TRM)** | https://github.com/SamsungSAILMontreal/TinyRecursiveModels | MIT | 2-layer recursive latent+answer refinement with deep supervision (`arXiv:2510.04871`) | **Already adapted & verified** in `WS03` (`E03`: 98.67% OOD reachability with 4.2k params) |

## 2. Pretrained Playground Model Registry (`src/twlab/pretrain/playground.py`)

- **Verified Live Locally:** `roneneldan/TinyStories-1M` — loaded via `transformers`, measured **3,745,984 actual parameters** (due to 50,257-token GPT-2 vocab embedding table), **411.35 tok/s** CPU, **818.45 MB** peak RSS, **28.57%** on the 9-domain MC suite.
- **Registered & Ready for Local Pull/Eval:** `TinyStories-8M`, `TinyStories-33M`, `TinyStories-82M` (verify exact community 82M GPT-2-small HF ID), `SmolLM2-135M` (base & instruct), `MobileLLM-R1-140M` (base & reasoning), `MobileLLM-R1-360M`, `Qwen3-0.6B`, and `ltg/gpt-bert-babylm-small`.
- **Backends:** `transformers` (PyTorch CPU/MPS) verified live; `mlx` / `mlx-lm` adapter wired and gated on optional `uv pip install mlx mlx-lm`.
