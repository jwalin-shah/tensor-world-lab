#!/usr/bin/env python3
"""Train/dev contamination check: share of dev n-gram windows (token ids, bpe_16384) that also occur
anywhere in each training shard. Exact rolling hash (uint64 wraparound), parallel over chunks.

Output: result.json with, per dev source and n, the fraction of dev windows found in each train
shard, in the MemoryDecide training mix (fineweb_edu + dclm_baseline), and in any shard.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SHARDS = Path("/mnt/scratch/prod_corpus/shards")
TOK = "bpe_16384"
SOURCES = ["dclm_baseline", "dclm_qc7_fw3_exact", "fineweb_edu", "cosmopedia_v2",
           "finemath_4plus", "python_edu", "tinystories"]
MIX = ("fineweb_edu", "dclm_baseline")
NS = (13, 32)
CHUNK = 40_000_000
P = np.uint64(1_000_003)


def window_hashes(t: np.ndarray, n: int) -> np.ndarray:
    t = t.astype(np.uint64)
    L = len(t) - n + 1
    if L <= 0:
        return np.zeros(0, np.uint64)
    h = np.zeros(L, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * P + t[j:j + L]
    return h


def load(kind: str, src: str) -> np.ndarray:
    return np.memmap(SHARDS / f"{kind}_{TOK}_{src}.bin", dtype=np.uint16, mode="r")


DEV = {}  # n -> sorted unique hashes of all dev windows (set in parent, inherited by fork)


def scan(job):
    src, start, n = job
    arr = load("train", src)
    t = np.asarray(arr[start:min(start + CHUNK + n - 1, len(arr))])
    h = window_hashes(t, n)
    return src, n, np.unique(h[np.isin(h, DEV[n], assume_unique=False)])


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev_h = {n: {s: window_hashes(np.asarray(load("dev", s)), n) for s in SOURCES} for n in NS}
    for n in NS:
        DEV[n] = np.unique(np.concatenate(list(dev_h[n].values())))
    jobs = [(s, st, n) for s in SOURCES for n in NS for st in range(0, len(load("train", s)), CHUNK)]
    print(f"{len(jobs)} chunks, dev windows n13={len(DEV[13]):,}", flush=True)
    found = {(s, n): [] for s in SOURCES for n in NS}
    with Pool(12) as pool:
        for i, (s, n, hits) in enumerate(pool.imap_unordered(scan, jobs)):
            found[(s, n)].append(hits)
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    found = {k: np.unique(np.concatenate(v)) if v else np.zeros(0, np.uint64) for k, v in found.items()}
    res = {"tokenizer": TOK, "ns": NS, "train_tokens": {s: len(load("train", s)) for s in SOURCES},
           "dev_tokens": {s: len(load("dev", s)) for s in SOURCES}, "by_n": {}}
    for n in NS:
        rows = {}
        for d in SOURCES:
            h = dev_h[n][d]
            per = {s: float(np.isin(h, found[(s, n)]).mean()) for s in SOURCES}
            mix = np.isin(h, np.concatenate([found[(s, n)] for s in MIX]))
            anyh = np.isin(h, np.concatenate([found[(s, n)] for s in SOURCES]))
            rows[d] = {"windows": int(len(h)), "in_train_shard": per,
                       "in_memorydecide_mix": float(mix.mean()), "in_any_train": float(anyh.mean())}
        res["by_n"][str(n)] = rows
    res["elapsed_s"] = round(time.time() - t0, 1)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    for n in NS:
        print(f"n={n}")
        for d, r in res["by_n"][str(n)].items():
            print(f"  dev {d:20s} mix {r['in_memorydecide_mix']:.4%}  any {r['in_any_train']:.4%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
