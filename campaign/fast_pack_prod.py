#!/usr/bin/env python3
"""Parallel CPU dedup + TWL tokenizer training + uint16 shard packing for all 7 Wave 1 sources."""
import hashlib, json, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.trainers import BpeTrainer, WordPieceTrainer

OUT_DIR = Path("/mnt/scratch/prod_corpus")
RAW_DIR = OUT_DIR / "raw_jsonl"
TOK_DIR = OUT_DIR / "tokenizers"
SHARD_DIR = OUT_DIR / "shards"
TOK_DIR.mkdir(parents=True, exist_ok=True)
SHARD_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = ["dclm_baseline", "dclm_qc7_fw3_exact", "fineweb_edu", "cosmopedia_v2", "finemath_4plus", "python_edu", "tinystories"]
VOCAB_SPECS = [("bpe", 4096), ("bpe", 8192), ("bpe", 16384), ("bpe", 32768), ("wordpiece", 8192)]

def sample_texts_for_tokenizer():
    # Take 40k docs across all 7 sources (excluding first 2000 dev docs per source!)
    texts = []
    for src in SOURCES:
        cnt = 0
        with open(RAW_DIR / f"{src}.jsonl") as f:
            for idx, line in enumerate(f):
                if idx < 2000:
                    continue
                texts.append(json.loads(line)["t"][:4096])
                cnt += 1
                if cnt >= 6000:
                    break
    return texts

def train_one_tok(spec):
    kind, vs = spec
    key = f"{kind}_{vs}"
    tp = TOK_DIR / f"{key}.json"
    if tp.exists():
        return key, str(tp)
    texts = sample_texts_for_tokenizer()
    if kind == "bpe":
        tok = Tokenizer(BPE())
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(texts, trainer=BpeTrainer(vocab_size=vs, min_frequency=2, special_tokens=["<|eos|>"]))
    else:
        tok = Tokenizer(WordPiece(unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        tok.train_from_iterator(texts, trainer=WordPieceTrainer(vocab_size=vs, min_frequency=2, special_tokens=["[UNK]", "<|eos|>"]))
    tok.save(str(tp))
    print(f"TOK_TRAINED {key} (vocab={tok.get_vocab_size()})", flush=True)
    return key, str(tp)

def pack_source_for_all_toks(src):
    t0 = time.time()
    toks = {f"{k}_{v}": Tokenizer.from_file(str(TOK_DIR / f"{k}_{v}.json")) for k, v in VOCAB_SPECS}
    eos = {k: t.token_to_id("<|eos|>") for k, t in toks.items()}
    dev_f = {k: open(SHARD_DIR / f"dev_{k}_{src}.bin", "wb") for k in toks}
    tr_f  = {k: open(SHARD_DIR / f"train_{k}_{src}.bin", "wb") for k in toks}
    tr_cnt = {k: 0 for k in toks}
    dev_cnt = {k: 0 for k in toks}
    dev_bytes = 0
    seen_hash = set()
    dups = 0
    batch_tr, batch_dev = [], []

    def flush(batch, files, counter):
        if not batch: return
        for k, t in toks.items():
            encs = t.encode_batch(batch)
            e = eos[k]
            ids = []
            for enc in encs:
                ids.extend(enc.ids)
                ids.append(e)
            arr = np.array(ids, dtype=np.uint16)
            arr.tofile(files[k])
            counter[k] += len(arr)

    with open(RAW_DIR / f"{src}.jsonl") as f:
        for idx, line in enumerate(f):
            txt = json.loads(line)["t"]
            h = hashlib.blake2b(txt.encode("utf-8"), digest_size=8).digest()
            if h in seen_hash:
                dups += 1
                continue
            seen_hash.add(h)
            if idx < 1500:
                dev_bytes += len(txt.encode("utf-8"))
                batch_dev.append(txt)
                if len(batch_dev) >= 256:
                    flush(batch_dev, dev_f, dev_cnt); batch_dev.clear()
            else:
                batch_tr.append(txt)
                if len(batch_tr) >= 512:
                    flush(batch_tr, tr_f, tr_cnt); batch_tr.clear()
    flush(batch_dev, dev_f, dev_cnt)
    flush(batch_tr, tr_f, tr_cnt)
    for fp in list(dev_f.values()) + list(tr_f.values()):
        fp.close()
    dt = time.time() - t0
    print(f"PACK_DONE {src:20s} | bpe_8192_tr={tr_cnt['bpe_8192']/1e6:6.1f}M tok | dups={dups} | {dt:.1f}s", flush=True)
    return src, tr_cnt, dev_cnt, dev_bytes, dups

if __name__ == "__main__":
    t0 = time.time()
    # Train all 5 tokenizers in parallel
    with ProcessPoolExecutor(max_workers=5) as ex:
        list(ex.map(train_one_tok, VOCAB_SPECS))
    # Pack all 7 sources in parallel across 7 workers (each using Rust fast tokenizers!)
    with ProcessPoolExecutor(max_workers=7) as ex:
        res = list(ex.map(pack_source_for_all_toks, SOURCES))

    # Concatenate per-source dev shards into unified dev_{tok}.bin and write production_corpus_manifest.json
    tok_manifests = {}
    total_dev_bytes = sum(r[3] for r in res)
    for kind, vs in VOCAB_SPECS:
        key = f"{kind}_{vs}"
        tok_obj = Tokenizer.from_file(str(TOK_DIR / f"{key}.json"))
        dev_out = SHARD_DIR / f"dev_{key}.bin"
        dev_tot = 0
        with open(dev_out, "wb") as dout:
            for src in SOURCES:
                data = (SHARD_DIR / f"dev_{key}_{src}.bin").read_bytes()
                dout.write(data)
                dev_tot += len(data) // 2
        src_entries = {}
        for src, tr_cnt, _, _, _ in res:
            sp = SHARD_DIR / f"train_{key}_{src}.bin"
            src_entries[src] = {"path": str(sp), "unique_tokens": int(tr_cnt[key]), "size_gb": round(sp.stat().st_size / 1e9, 3)}
        tok_manifests[key] = {
            "tokenizer_path": str(TOK_DIR / f"{key}.json"),
            "vocab_size": int(tok_obj.get_vocab_size()),
            "requested_vocab": vs,
            "sources": src_entries,
            "dev_bin": str(dev_out),
            "dev_tokens": int(dev_tot),
            "dev_raw_utf8_bytes": int(total_dev_bytes),
        }
    manifest = {
        "purpose": "production_training",
        "mode": "live",
        "elapsed_s": round(time.time() - t0, 1),
        "sources_separated": SOURCES,
        "tokenizers": tok_manifests,
    }
    (OUT_DIR / "production_corpus_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"PROD_CORPUS_READY in {time.time()-t0:.1f}s -> {OUT_DIR / 'production_corpus_manifest.json'}", flush=True)
