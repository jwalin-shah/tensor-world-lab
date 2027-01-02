#!/usr/bin/env python3
import hashlib, json, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import requests
from datasets import load_dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.trainers import BpeTrainer, WordPieceTrainer
from transformers import AutoTokenizer

import sys
sys.path.insert(0, "/mnt/nvme/tensor-world-lab/campaign")
from prepare_production_corpus import reconstruct_datadecide_raw_uint16, ALL_SOURCES
from twl_trainer import StreamingMinHashLSHDeduplicator, canonical_doc_record

OUT_DIR = Path("/mnt/scratch/prod_corpus")
RAW_DIR = OUT_DIR / "raw_jsonl"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Target UTF-8 chars per source (~4.2 chars/tok + headroom for dedup & dev split)
# Wave 1 needs: S1=300M (ref mix), S2=500M/mix (up to 500M of single source), S3=2.5B (up to 1.75B fineweb_edu / 1.0B dclm)
TARGETS_M_TOKS = {
    "dclm_baseline": 650,
    "dclm_qc7_fw3_exact": 650,
    "fineweb_edu": 1850,
    "cosmopedia_v2": 320,
    "finemath_4plus": 320,
    "python_edu": 320,
    "tinystories": 550,
}

HF_SPECS = {
    "dclm_baseline": ("mlfoundations/dclm-baseline-1.0", None),
    "fineweb_edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "cosmopedia_v2": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),
    "finemath_4plus": ("HuggingFaceTB/finemath", "finemath-4plus"),
    "python_edu": ("Avelina/python-edu-cleaned", None),
    "tinystories": ("roneneldan/TinyStories", None),
}

def fetch_source(src):
    t0 = time.time()
    out_p = RAW_DIR / f"{src}.jsonl"
    target_chars = int(TARGETS_M_TOKS[src] * 1_000_000 * 4.5)
    got_chars = 0
    n_docs = 0
    if src == "dclm_qc7_fw3_exact":
        olmo_tok = AutoTokenizer.from_pretrained("allenai/OLMo-1B-0724-hf")
        api = HfApi()
        prefix = "preprocessed/dclm/v0_rep32_ft7percentile_fw3/"
        shards = sorted(f for f in api.list_repo_files("allenai/DataDecide-data-recipes", repo_type="dataset") if f.startswith(prefix) and f.endswith(".npy"))
        chunk_bytes = 32 * 1024 * 1024
        with open(out_p, "w") as fout:
            for sf in shards:
                url = f"https://huggingface.co/datasets/allenai/DataDecide-data-recipes/resolve/main/{sf}"
                offset = 0
                while got_chars < target_chars:
                    r = requests.get(url, headers={"Range": f"bytes={offset}-{offset + chunk_bytes - 1}"}, allow_redirects=True, timeout=60)
                    if r.status_code not in (200, 206) or not r.content:
                        break
                    for txt in reconstruct_datadecide_raw_uint16(r.content, olmo_tok):
                        if len(txt) > 64:
                            fout.write(json.dumps({"s": src, "t": txt}) + "\n")
                            got_chars += len(txt)
                            n_docs += 1
                            if got_chars >= target_chars:
                                break
                    if len(r.content) < chunk_bytes:
                        break
                    offset += chunk_bytes
                if got_chars >= target_chars:
                    break
    else:
        repo, cfg = HF_SPECS[src]
        ds = load_dataset(repo, cfg, split="train", streaming=True)
        with open(out_p, "w") as fout:
            for row in ds:
                txt = row.get("text") or row.get("content") or ""
                if isinstance(txt, str) and len(txt) > 64:
                    fout.write(json.dumps({"s": src, "t": txt}) + "\n")
                    got_chars += len(txt)
                    n_docs += 1
                    if got_chars >= target_chars:
                        break
    dt = time.time() - t0
    print(f"FETCH_DONE {src:20s} | docs={n_docs:8d} | chars={got_chars/1e9:.2f}GB | {dt:.1f}s ({got_chars/1e6/max(dt,1):.1f} MB/s)", flush=True)
    return src, n_docs, got_chars

if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=7) as ex:
        res = list(ex.map(fetch_source, ALL_SOURCES))
    print(f"ALL 7 SOURCES FETCHED in {time.time()-t0:.1f}s: {res}", flush=True)
