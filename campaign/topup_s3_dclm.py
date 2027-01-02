#!/usr/bin/env python3
"""Concurrent CPU top-up for S3 unique-token requirements (dclm_baseline >= 1.2B, dclm_qc7_fw3 >= 2.7B)."""
import hashlib, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import requests
from datasets import load_dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer
from transformers import AutoTokenizer
import sys
sys.path.insert(0, "/mnt/nvme/tensor-world-lab/campaign")
from prepare_production_corpus import reconstruct_datadecide_raw_uint16

OUT = Path("/mnt/scratch/prod_corpus")
TOK_DIR = OUT / "tokenizers"
SHARD_DIR = OUT / "shards"
TOKS = ["bpe_8192", "bpe_16384", "bpe_32768"]  # S3 candidate tokenizers (125M)

def topup_dclm_baseline():
    t0 = time.time()
    toks = {k: Tokenizer.from_file(str(TOK_DIR / f"{k}.json")) for k in TOKS}
    eos = {k: t.token_to_id("<|eos|>") for k, t in toks.items()}
    # Write separate topup files first, then atomically append when done (zero race!)
    fps = {k: open(SHARD_DIR / f"topup_{k}_dclm_baseline.bin", "wb") for k in TOKS}
    added = {k: 0 for k in TOKS}
    target_tok_32k = 450_000_000  # enough to push bpe_32768 from 698M -> 1,148M (>1,000M!)
    ds = load_dataset("mlfoundations/dclm-baseline-1.0", split="train", streaming=True)
    batch = []
    skip_docs = 560_000  # strictly past the 534,024 docs already in Wave 1!
    for idx, row in enumerate(ds):
        if idx < skip_docs:
            continue
        txt = row.get("text") or ""
        if len(txt) > 64:
            batch.append(txt)
            if len(batch) >= 512:
                for k, t in toks.items():
                    e = eos[k]
                    ids = [tid for enc in t.encode_batch(batch) for tid in (enc.ids + [e])]
                    arr = np.array(ids, dtype=np.uint16)
                    arr.tofile(fps[k])
                    added[k] += len(arr)
                batch.clear()
                if added["bpe_32768"] >= target_tok_32k:
                    break
    for fp in fps.values(): fp.close()
    print(f"TOPUP_DONE dclm_baseline | added_32k={added['bpe_32768']/1e6:.1f}M | {time.time()-t0:.1f}s", flush=True)
    return "dclm_baseline", added

def topup_dclm_qc7_fw3():
    t0 = time.time()
    olmo_tok = AutoTokenizer.from_pretrained("allenai/OLMo-1B-0724-hf")
    toks = {k: Tokenizer.from_file(str(TOK_DIR / f"{k}.json")) for k in TOKS}
    eos = {k: t.token_to_id("<|eos|>") for k, t in toks.items()}
    fps = {k: open(SHARD_DIR / f"topup_{k}_dclm_qc7_fw3_exact.bin", "wb") for k in TOKS}
    added = {k: 0 for k in TOKS}
    target_tok_32k = 2_000_000_000  # pushes bpe_32768 from 657M -> 2,657M (>2,500M!)

    api = HfApi()
    prefix = "preprocessed/dclm/v0_rep32_ft7percentile_fw3/"
    # Start at shard index 1 (part-00-00001.npy) -> strictly disjoint from shard 0 used in Wave 1!
    shards = sorted(f for f in api.list_repo_files("allenai/DataDecide-data-recipes", repo_type="dataset") if f.startswith(prefix) and f.endswith(".npy"))[1:]
    chunk_bytes = 32 * 1024 * 1024
    batch = []
    for sf in shards:
        url = f"https://huggingface.co/datasets/allenai/DataDecide-data-recipes/resolve/main/{sf}"
        offset = 0
        while added["bpe_32768"] < target_tok_32k:
            r = requests.get(url, headers={"Range": f"bytes={offset}-{offset + chunk_bytes - 1}"}, allow_redirects=True, timeout=60)
            if r.status_code not in (200, 206) or not r.content:
                break
            for txt in reconstruct_datadecide_raw_uint16(r.content, olmo_tok):
                if len(txt) > 64:
                    batch.append(txt)
                    if len(batch) >= 512:
                        for k, t in toks.items():
                            e = eos[k]
                            ids = [tid for enc in t.encode_batch(batch) for tid in (enc.ids + [e])]
                            arr = np.array(ids, dtype=np.uint16)
                            arr.tofile(fps[k])
                            added[k] += len(arr)
                        batch.clear()
            if len(r.content) < chunk_bytes:
                break
            offset += chunk_bytes
        if added["bpe_32768"] >= target_tok_32k:
            break
    for fp in fps.values(): fp.close()
    print(f"TOPUP_DONE dclm_qc7_fw3_exact | added_32k={added['bpe_32768']/1e6:.1f}M | {time.time()-t0:.1f}s", flush=True)
    return "dclm_qc7_fw3_exact", added

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(topup_dclm_baseline)
        f2 = ex.submit(topup_dclm_qc7_fw3)
        print("S3_TOPUPS_COMPLETE:", f1.result(), f2.result(), flush=True)
