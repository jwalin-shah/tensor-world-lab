#!/usr/bin/env python3
"""Production Corpus Preparation Pipeline (Strictly Separate from Wave 0 Calibration Shards).

Streams raw datasets from Hugging Face onto local NVMe scratch, keeps `dclm_baseline`
(mlfoundations/dclm-baseline-1.0) and `dclm_qc7_fw3_exact` (allenai/DataDecide-data-recipes
v0_rep32_ft7percentile_fw3) as SEPARATE sources, runs O(1) StreamingMinHashLSHDeduplicator
with strict train/dev isolation, trains/applies TWL tokenizers, and writes packed uint16
shards with exact unique_tokens_per_source accounting.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.trainers import BpeTrainer, WordPieceTrainer

from twl_trainer import StreamingMinHashLSHDeduplicator, canonical_doc_record

DATADECIDE_EOS_ID = 50279

ALL_SOURCES = (
    "dclm_baseline",
    "dclm_qc7_fw3_exact",
    "fineweb_edu",
    "cosmopedia_v2",
    "finemath_4plus",
    "python_edu",
    "tinystories",
)


def reconstruct_datadecide_raw_uint16(raw_bytes: bytes, olmo_tok) -> List[str]:
    arr = np.frombuffer(raw_bytes, dtype=np.uint16)
    eos_pos = np.where(arr == DATADECIDE_EOS_ID)[0]
    docs = []
    prev = 0
    for pos in eos_pos:
        if pos > prev:
            docs.append(
                olmo_tok.decode(
                    arr[prev:pos].tolist(),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
        prev = int(pos) + 1
    return docs


def _generate_distinct_fixture_corpus(docs_per_source: int = 80) -> Dict[str, List[Dict[str, object]]]:
    """Distinct multi-source fixture corpus keeping dclm_baseline and dclm_qc7_fw3_exact strictly separate."""
    domain_words = {
        "dclm_baseline": ["web", "journal", "history", "civics", "economics", "geography", "culture", "industry"],
        "dclm_qc7_fw3_exact": ["curated", "curriculum", "pedagogy", "explanation", "proof", "synthesis", "theorem", "analysis"],
        "fineweb_edu": ["textbook", "biology", "chemistry", "physics", "mechanics", "genetics", "optics", "ecology"],
        "cosmopedia_v2": ["lecture", "chapter", "exercise", "derivation", "concept", "summary", "tutorial", "example"],
        "finemath_4plus": ["integral", "matrix", "eigenvalue", "prime", "polynomial", "lemma", "corollary", "inequality"],
        "python_edu": ["function", "iterator", "dictionary", "recursion", "algorithm", "complexity", "module", "unittest"],
        "tinystories": ["meadow", "rabbit", "lantern", "forest", "whisper", "blanket", "puddle", "acorn"],
    }
    mults = {"dclm_baseline": 4, "dclm_qc7_fw3_exact": 4, "fineweb_edu": 3, "cosmopedia_v2": 3, "finemath_4plus": 2, "python_edu": 2, "tinystories": 2}
    out: Dict[str, List[Dict[str, object]]] = {}
    for s_idx, src in enumerate(ALL_SOURCES):
        words = domain_words[src]
        docs = []
        for i in range(docs_per_source):
            sents = []
            for j in range(mults[src] * 4):
                w1 = words[(i + j) % len(words)]
                w2 = words[(i * 3 + j + 1) % len(words)]
                sents.append(f"Src_{src}_d{i}_s{j} explores {w1} with {w2} giving measure {i*97 + j*13 + s_idx}.")
            docs.append(canonical_doc_record(src, " ".join(sents)))
        out[src] = docs
    return out


def _stream_live_source_docs(target_chars_per_source: Dict[str, int]) -> Dict[str, List[Dict[str, object]]]:
    """Stream real Hugging Face datasets directly to local NVMe scratch for production shard packing."""
    import requests
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    hf_specs = {
        "dclm_baseline": ("mlfoundations/dclm-baseline-1.0", None),
        "fineweb_edu": ("HuggingFaceFW/fineweb-edu", None),  # Full 1.3T repo, not sample-10BT
        "cosmopedia_v2": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),
        "finemath_4plus": ("HuggingFaceTB/finemath", "finemath-4plus"),
        "python_edu": ("Avelina/python-edu-cleaned", None),
        "tinystories": ("roneneldan/TinyStories", None),
    }
    by_src: Dict[str, List[Dict[str, object]]] = {}
    for src, (repo, cfg) in hf_specs.items():
        budget_chars = target_chars_per_source.get(src, 0)
        if budget_chars <= 0:
            by_src[src] = []
            continue
        ds = load_dataset(repo, cfg, split="train", streaming=True)
        docs, got_chars = [], 0
        for row in ds:
            txt = row.get("text") or row.get("content") or ""
            if isinstance(txt, str) and len(txt) > 64:
                docs.append(canonical_doc_record(src, txt))
                got_chars += len(txt)
                if got_chars >= budget_chars:
                    break
        by_src[src] = docs

    # Separate exact DataDecide QC7-FW3 shards (headerless raw uint16, EOS=50279)
    fw3_chars = target_chars_per_source.get("dclm_qc7_fw3_exact", 0)
    by_src["dclm_qc7_fw3_exact"] = []
    if fw3_chars > 0:
        olmo_tok = AutoTokenizer.from_pretrained("allenai/OLMo-1B-0724-hf")
        api = HfApi()
        prefix = "preprocessed/dclm/v0_rep32_ft7percentile_fw3/"
        shards = sorted(f for f in api.list_repo_files("allenai/DataDecide-data-recipes", repo_type="dataset") if f.startswith(prefix) and f.endswith(".npy"))
        got_chars = 0
        chunk_bytes = 16 * 1024 * 1024  # 16MB range chunks
        for sf in shards:
            url = f"https://huggingface.co/datasets/allenai/DataDecide-data-recipes/resolve/main/{sf}"
            offset = 0
            while got_chars < fw3_chars:
                r = requests.get(url, headers={"Range": f"bytes={offset}-{offset + chunk_bytes - 1}"}, allow_redirects=True, timeout=60)
                if r.status_code not in (200, 206) or not r.content:
                    break
                for txt in reconstruct_datadecide_raw_uint16(r.content, olmo_tok):
                    if len(txt) > 64:
                        by_src["dclm_qc7_fw3_exact"].append(canonical_doc_record("dclm_qc7_fw3_exact", txt))
                        got_chars += len(txt)
                        if got_chars >= fw3_chars:
                            break
                if len(r.content) < chunk_bytes:
                    break
                offset += chunk_bytes
            if got_chars >= fw3_chars:
                break
    return by_src


def prepare_production_corpus(
    out_dir: Path,
    mode: str = "fixture",
    target_unique_tokens_per_source: int = 10_000,
    vocab_specs: Tuple[Tuple[str, int], ...] = (("bpe", 4096), ("bpe", 8192), ("bpe", 16384), ("wordpiece", 8192)),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = out_dir / "tokenizers"
    shard_dir = out_dir / "shards"
    tok_dir.mkdir(exist_ok=True)
    shard_dir.mkdir(exist_ok=True)

    t0 = time.time()
    if mode == "live":
        # ~4.2 UTF-8 chars per token + 20% headroom for dedup & dev split
        char_budgets = {s: int(target_unique_tokens_per_source * 5.0) for s in ALL_SOURCES}
        by_src = _stream_live_source_docs(char_budgets)
    else:
        by_src = _generate_distinct_fixture_corpus(docs_per_source=max(60, target_unique_tokens_per_source // 120))

    # Split 85% train / 15% dev per source BEFORE dedup so dev is strictly isolated
    train_raw, dev_docs = [], []
    for src, docs in by_src.items():
        n_dev = max(4, int(0.15 * len(docs)))
        dev_docs.extend(docs[:n_dev])
        train_raw.extend(docs[n_dev:])

    deduper = StreamingMinHashLSHDeduplicator(eval_docs=dev_docs, num_perm=64, bands=16, shingle_k=8)
    train_clean_by_src: Dict[str, List[Dict[str, object]]] = {s: [] for s in ALL_SOURCES}
    for d in train_raw:
        if deduper.accept(d):
            train_clean_by_src[str(d["source"])].append(d)

    all_train_texts = [str(d["text"]) for docs in train_clean_by_src.values() for d in docs]
    dev_raw_bytes = sum(int(d["raw_utf8_bytes"]) for d in dev_docs)
    dev_doc_ids = [str(d["doc_id"]) for d in dev_docs]

    tok_manifests = {}
    for kind, vs in vocab_specs:
        key = f"{kind}_{vs}"
        if kind == "bpe":
            tok = Tokenizer(BPE())
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tok.train_from_iterator(all_train_texts, trainer=BpeTrainer(vocab_size=vs, min_frequency=1, special_tokens=["<|eos|>"]))
        else:
            tok = Tokenizer(WordPiece(unk_token="[UNK]"))
            tok.pre_tokenizer = Whitespace()
            tok.train_from_iterator(all_train_texts, trainer=WordPieceTrainer(vocab_size=vs, min_frequency=1, special_tokens=["[UNK]", "<|eos|>"]))
        tok_path = tok_dir / f"{key}.json"
        tok.save(str(tok_path))
        eos_id = tok.token_to_id("<|eos|>")

        src_entries = {}
        for src, docs in train_clean_by_src.items():
            ids: List[int] = []
            for d in docs:
                ids.extend(tok.encode(str(d["text"])).ids)
                ids.append(eos_id)
            arr = np.array(ids, dtype=np.uint16)
            sp = shard_dir / f"train_{key}_{src}.bin"
            arr.tofile(sp)
            src_entries[src] = {
                "path": str(sp),
                "unique_tokens": int(len(arr)),
                "sha256": hashlib.sha256(arr.tobytes()).hexdigest()[:16],
            }

        dev_ids: List[int] = []
        for d in dev_docs:
            dev_ids.extend(tok.encode(str(d["text"])).ids)
            dev_ids.append(eos_id)
        dev_arr = np.array(dev_ids, dtype=np.uint16)
        dp = shard_dir / f"dev_{key}.bin"
        dev_arr.tofile(dp)

        tok_manifests[key] = {
            "tokenizer_path": str(tok_path),
            "vocab_size": int(tok.get_vocab_size()),
            "requested_vocab": vs,
            "sources": src_entries,
            "dev_bin": str(dp),
            "dev_tokens": int(len(dev_arr)),
            "dev_raw_utf8_bytes": dev_raw_bytes,
            "dev_doc_ids_sha256": hashlib.sha256(",".join(dev_doc_ids).encode()).hexdigest()[:16],
        }

    manifest = {
        "purpose": "production_training",
        "mode": mode,
        "elapsed_s": round(time.time() - t0, 2),
        "dedup_stats": deduper.stats,
        "sources_separated": list(ALL_SOURCES),
        "tokenizers": tok_manifests,
    }
    out_file = out_dir / "production_corpus_manifest.json"
    out_file.write_text(json.dumps(manifest, indent=2))
    print(f"[Production Corpus] Prepared {len(tok_manifests)} tokenizers across {len(ALL_SOURCES)} distinct sources -> {out_file}")
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Prepare production training shards (separate from Wave 0 calibration)")
    ap.add_argument("--out-dir", default="prod_corpus")
    ap.add_argument("--mode", choices=["live", "fixture"], default="live")
    ap.add_argument("--target-unique-tokens-per-source", type=int, default=500_000_000)
    args = ap.parse_args()
    prepare_production_corpus(Path(args.out_dir), mode=args.mode, target_unique_tokens_per_source=args.target_unique_tokens_per_source)


if __name__ == "__main__":
    main()
