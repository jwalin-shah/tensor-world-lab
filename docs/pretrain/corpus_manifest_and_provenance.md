# Section 3: Public Pretraining Corpus Manifest, Licensing & Provenance

> **Strict Baseline Policy:** Custom/private Axioms data is **excluded** (`axioms_data_included: false`). Never download entire trillion-token corpora; always stream capped subsets into versioned manifests.

## 1. Candidate Public Mixture (v1)

| Weight | Component | HuggingFace Dataset ID / Config | License | Provenance | Contamination Risk & Mitigation |
| ------ | --------- | ------------------------------- | ------- | ---------- | ------------------------------- |
| **40%** | FineWeb-Edu | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | ODC-By-1.0 | Educational web pages filtered from CommonCrawl | Medium — require 13-gram decontamination against held-out eval prompts |
| **20%** | FinePDFs-Edu | `HuggingFaceFW/finepdfs-edu` (`eng_Latn`) | ODC-By-1.0 | Educational PDFs (lecture notes, textbooks, reports) | Medium — potential overlap with textbook math/science; pair with procedural `SciKnow-TWL` & OOD arithmetic |
| **20%** | Educational Code | `HuggingFaceTB/smollm-corpus` (`python-edu`) | Permissive OSS (The Stack v2 edu) | Educational Python filtered from The Stack v2 | Low–Medium — potential overlap with classic coding puzzles; use novel executable Python tests |
| **15%** | FineMath / OpenWebMath | `HuggingFaceTB/finemath` (`finemath-4plus`) | ODC-By-1.0 | Educational math web pages | Medium — use procedurally generated interpolation & 4-digit OOD arithmetic |
| **5%** | Cosmopedia | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | Apache-2.0 | Synthetic textbooks/stories (Mixtral-8x7B) | Low — synthetic, but monitor stylistic overfitting |

## 2. Implemented Pipeline Guarantees (`src/twlab/pretrain/corpus.py`)
- **Deterministic interleaved sampling** by configurable `weights` and `seed`.
- **Exact SHA-256 normalized deduplication** before split assignment.
- **Document-level train/val/test split** (`assign_document_split`) verified by unit test (`test_public_corpus_streaming_dedup_and_no_split_leakage`) to guarantee zero cross-split document leakage.
- **Token-budget presets:** `100M`, `500M`, `1B`, and `2B` tokens defined in `configs/pretrain/corpus_100m_500m_1b_2b.yaml`.
- **Offline Smoke Manifest:** Generated at `runs/pretrain_smoke/corpus_manifest.json` (`axioms_data_included: false`).
- **Streaming HF Prerequisite:** Install `datasets` (`uv pip install datasets`) when ready to stream real HuggingFace shards (`load_dataset(..., streaming=True)`).
