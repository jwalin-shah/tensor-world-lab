#!/usr/bin/env python3
"""Wave 0 (S0): Complete Live H200 Throughput Roofline & Cloud Data-Pipeline Calibration Runner.

Executes two real phases (no scaffolds, no hardcoded Mac paths):
  Phase A — Cloud Data-Pipeline Benchmark & Shard Packing:
    - live mode: streams real shards from HuggingFace (FineWeb-Edu, Python-Edu, and DataDecide
      v0_rep32_ft7percentile_fw3 headerless raw uint16 with EOS=50279 lossless detokenization).
    - fixture mode: uses real local fixture documents for miniature end-to-end validation.
    - Runs O(1) StreamingMinHashLSHDeduplicator, trains/applies TWL BPE & WordPiece tokenizers,
      packs uint16 train/dev shards preserving canonical doc_id + raw_utf8_bytes, and measures
      actual download MB/s, decode docs/s, dedup docs/s, tokenize Mtok/s, and pack MB/s.
  Phase B — Representative H200 Sustained Throughput & Roofline Benchmark:
    - Instantiates TWLTransformer for every representative config in manifest (10M/30M/50M/125M x
      ctx 256/512/1024 x V 4K/8K/16K/32K, single and 2x CUDA MPS, eager or torch.compile).
    - Runs real warmup + timed forward/backward/optimizer steps on real packed shards.
    - Reports tok/s, bytes/s, achieved TFLOPS (6*N_non_emb*tok/s), H200 BF16 MFU %, VRAM GiB,
      data_stall_pct, and nvidia-smi telemetry (SM%, Mem%, Power W).
"""
import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.trainers import BpeTrainer, WordPieceTrainer

from twl_trainer import (
    DeterministicTokenCursor,
    StreamingMinHashLSHDeduplicator,
    TWLModelConfig,
    TWLTransformer,
    canonical_doc_record,
)

DATADECIDE_EOS_ID = 50279
H200_BF16_PEAK_TFLOPS = 989.0
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "campaign" / "08_pretrain_design_manifest.json"

SCALE_SHAPES = {
    "10M":  {"L": 10, "d": 256, "H": 4,  "KV": 2, "d_ff": 704},
    "30M":  {"L": 10, "d": 512, "H": 8,  "KV": 4, "d_ff": 1408},
    "50M":  {"L": 14, "d": 512, "H": 8,  "KV": 4, "d_ff": 1408},
    "125M": {"L": 16, "d": 768, "H": 12, "KV": 4, "d_ff": 2048},
}


def reconstruct_datadecide_shard_slice(raw_uint16_bytes: bytes, olmo_tok):
    """Losslessly reconstruct documents from headerless raw uint16 DataDecide .npy shards."""
    arr = np.frombuffer(raw_uint16_bytes, dtype=np.uint16)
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
    return docs, int(len(arr)), int(len(eos_pos))


def query_nvidia_smi() -> Optional[Dict[str, float]]:
    if not torch.cuda.is_available():
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,power.draw,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        sm, mem, pwr, vram_mb = [float(x.strip()) for x in out.split(",")]
        return {"sm_util_pct": sm, "mem_bw_util_pct": mem, "power_w": pwr, "vram_used_gib": round(vram_mb / 1024.0, 2)}
    except Exception:
        return None


def _build_fixture_docs() -> Dict[str, List[Dict[str, object]]]:
    """Deterministic multi-source fixture corpus with genuinely distinct variable-length docs (1x-5x)."""
    topics = [
        "astronomy", "thermodynamics", "genetics", "algorithms", "topology", "optics",
        "ecology", "cryptography", "acoustics", "metallurgy", "hydrology", "botany",
        "geology", "immunology", "linguistics", "kinematics", "electrochemistry", "virology",
        "oceanography", "seismology", "neurobiology", "photonics", "tribology", "combinatorics",
    ]
    verbs = ["measures", "transforms", "stabilizes", "computes", "predicts", "integrates", "verifies", "encodes"]
    nouns = ["lattice", "gradient", "spectrum", "catalyst", "manifold", "operator", "protocol", "equation"]
    mults = {"dclm_baseline": 5, "fineweb_edu": 4, "cosmopedia_v2": 3, "finemath_4plus": 2, "python_edu": 1}
    by_src: Dict[str, List[Dict[str, object]]] = {}
    for s_idx, (src, mult) in enumerate(mults.items()):
        docs = []
        for i in range(40):
            sents = []
            for j in range(mult * 3):
                t = topics[(i * 7 + j * 3 + s_idx) % len(topics)]
                v = verbs[(i * 5 + j + s_idx) % len(verbs)]
                n = nouns[(i * 3 + j * 2 + s_idx) % len(nouns)]
                sents.append(f"Study {src}_{i}_{j} in {t} {v} the {n} with constant {i*31 + j*17 + s_idx}.")
            docs.append(canonical_doc_record(src, " ".join(sents)))
        by_src[src] = docs
    return by_src


def run_data_pipeline_benchmark(work_dir: Path, mode: str = "fixture", vocab_sizes=(4096, 8192)) -> Dict[str, object]:
    """Download/load, decode, O(1) LSH deduplicate, tokenize, and pack uint16 shards with canonical byte metadata."""
    data_dir = work_dir / "data"
    tok_dir = work_dir / "tokenizers"
    data_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    raw_bytes_total = 0
    if mode == "live":
        from datasets import load_dataset
        import requests
        from transformers import AutoTokenizer

        by_src: Dict[str, List[Dict[str, object]]] = {}
        # Stream bounded real slices from HF to benchmark actual cloud download + decode
        specs = [
            ("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", 500),
            ("python_edu", "Avelina/python-edu-cleaned", None, 300),
            ("finemath_4plus", "HuggingFaceTB/finemath", "finemath-4plus", 300),
            ("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 300),
        ]
        for name, repo, cfg, limit in specs:
            ds = load_dataset(repo, cfg, split="train", streaming=True)
            docs = []
            for row in ds:
                txt = row.get("text") or row.get("content") or ""
                if len(txt) > 64:
                    rec = canonical_doc_record(name, txt[:8192])
                    docs.append(rec)
                    raw_bytes_total += int(rec["raw_utf8_bytes"])
                if len(docs) >= limit:
                    break
            by_src[name] = docs

        # Live DataDecide QC7-FW3 4MB range-slice lossless reconstruction
        olmo_tok = AutoTokenizer.from_pretrained("allenai/OLMo-1B-0724-hf")
        url = "https://huggingface.co/datasets/allenai/DataDecide-data-recipes/resolve/main/preprocessed/dclm/v0_rep32_ft7percentile_fw3/gpt-neox-olmo-dolma-v1_5/part-00-00000.npy"
        r = requests.get(url, headers={"Range": "bytes=0-4194303"}, allow_redirects=True, timeout=60)
        r.raise_for_status()
        dd_texts, _, _ = reconstruct_datadecide_shard_slice(r.content, olmo_tok)
        by_src["dclm_baseline"] = [canonical_doc_record("dclm_baseline", t) for t in dd_texts if len(t) > 64]
        raw_bytes_total += sum(int(d["raw_utf8_bytes"]) for d in by_src["dclm_baseline"])
    else:
        by_src = _build_fixture_docs()
        raw_bytes_total = sum(int(d["raw_utf8_bytes"]) for docs in by_src.values() for d in docs)

    t_dl = max(time.time() - t0, 1e-6)

    # Split 85% train / 15% dev per source BEFORE dedup so dev is strictly isolated
    train_raw, dev_docs = [], []
    for src, docs in by_src.items():
        n_dev = max(4, int(0.15 * len(docs)))
        dev_docs.extend(docs[:n_dev])
        train_raw.extend(docs[n_dev:])

    t_dedup0 = time.time()
    deduper = StreamingMinHashLSHDeduplicator(eval_docs=dev_docs, num_perm=64, bands=16, shingle_k=8)
    train_clean_by_src: Dict[str, List[Dict[str, object]]] = {s: [] for s in by_src}
    for d in train_raw:
        if deduper.accept(d):
            train_clean_by_src[str(d["source"])].append(d)
    t_dedup = max(time.time() - t_dedup0, 1e-6)

    all_train_texts = [str(d["text"]) for docs in train_clean_by_src.values() for d in docs]
    dev_raw_bytes = sum(int(d["raw_utf8_bytes"]) for d in dev_docs)
    dev_doc_ids = [str(d["doc_id"]) for d in dev_docs]

    # Train & apply BPE + WordPiece tokenizers and pack uint16 shards
    t_tok0 = time.time()
    total_toks_packed = 0
    total_packed_bytes = 0
    tok_manifests = {}
    for vs in vocab_sizes:
        for kind in ("bpe", "wordpiece"):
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

            src_paths = {}
            for src, docs in train_clean_by_src.items():
                ids: List[int] = []
                for d in docs:
                    ids.extend(tok.encode(str(d["text"])).ids)
                    ids.append(eos_id)
                arr = np.array(ids, dtype=np.uint16)
                sp = data_dir / f"train_{key}_{src}.bin"
                arr.tofile(sp)
                src_paths[src] = str(sp)
                total_toks_packed += len(arr)
                total_packed_bytes += arr.nbytes

            dev_ids: List[int] = []
            for d in dev_docs:
                dev_ids.extend(tok.encode(str(d["text"])).ids)
                dev_ids.append(eos_id)
            dev_arr = np.array(dev_ids, dtype=np.uint16)
            dp = data_dir / f"dev_{key}.bin"
            dev_arr.tofile(dp)
            tok_manifests[key] = {
                "tokenizer_path": str(tok_path),
                "vocab_size": tok.get_vocab_size(),
                "train_by_source": src_paths,
                "dev_bin": str(dp),
                "dev_tokens": len(dev_arr),
                "dev_raw_utf8_bytes": dev_raw_bytes,
                "dev_doc_ids_sha256": __import__("hashlib").sha256(",".join(dev_doc_ids).encode()).hexdigest()[:16],
            }
    t_tok = max(time.time() - t_tok0, 1e-6)

    meta = {
        "mode": mode,
        "download_and_decode_mb_s": round((raw_bytes_total / 1e6) / t_dl, 2),
        "dedup_docs_per_sec": round(len(train_raw) / t_dedup, 1),
        "dedup_stats": deduper.stats,
        "tokenize_mtok_per_sec": round((total_toks_packed / 1e6) / t_tok, 3),
        "pack_write_mb_s": round((total_packed_bytes / 1e6) / t_tok, 2),
        "dev_raw_utf8_bytes": dev_raw_bytes,
        "tokenizers": tok_manifests,
    }
    (work_dir / "dataprep_manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


def _single_gpu_bench_worker(cfg_dict: dict, shard_path: str, steps: int, warmup: int, use_compile: bool, ret_q=None):
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    tokens = np.fromfile(shard_path, dtype=np.uint16)
    mcfg = TWLModelConfig(
        vocab_size=cfg_dict["V"],
        d_model=cfg_dict["d"],
        n_layers=cfg_dict["L"],
        n_heads=cfg_dict["H"],
        n_kv_heads=cfg_dict["KV"],
        d_ff=cfg_dict["d_ff"],
        max_seq_len=cfg_dict["ctx"],
        tied_embeddings=True,
    )
    model = TWLTransformer(mcfg).to(dev)
    if use_compile and dev.type == "cuda":
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=(dev.type == "cuda"))
    bs = cfg_dict["batch_size"]
    cursor = DeterministicTokenCursor(tokens % cfg_dict["V"], batch_size=bs, seq_len=cfg_dict["ctx"])
    use_bf16 = dev.type in ("cuda", "mps")

    def run_step():
        td0 = time.time()
        x, y = cursor.next_batch(dev)
        dt_d = time.time() - td0
        opt.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                loss = model(x, y)
        else:
            loss = model(x, y)
        loss.backward()
        opt.step()
        return dt_d, float(loss.item())

    for _ in range(warmup):
        run_step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    data_t = 0.0
    last_loss = 0.0
    for _ in range(steps):
        dt_d, last_loss = run_step()
        data_t += dt_d
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()
    elapsed = max(time.time() - t0, 1e-6)

    toks = steps * bs * cfg_dict["ctx"]
    tok_s = toks / elapsed
    non_emb = model.param_breakdown()["non_emb"]
    tflops = (6.0 * non_emb * tok_s) / 1e12
    res = {
        "scale": cfg_dict["scale"],
        "ctx": cfg_dict["ctx"],
        "V": cfg_dict["V"],
        "mode": cfg_dict["mode"],
        "device": str(dev),
        "batch_size": bs,
        "tok_per_sec": round(tok_s, 1),
        "achieved_tflops": round(tflops, 2),
        "h200_mfu_pct": round(100.0 * tflops / H200_BF16_PEAK_TFLOPS, 2) if dev.type == "cuda" else None,
        "data_stall_pct": round(100.0 * data_t / elapsed, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if dev.type == "cuda" else None,
        "nvidia_smi": query_nvidia_smi(),
        "last_loss": round(last_loss, 4),
    }
    if ret_q is not None:
        ret_q.put(res)
    return res


def run_gpu_throughput_matrix(manifest: dict, shard_path: str, steps: int = 20, warmup: int = 3, max_configs: Optional[int] = None, miniature: bool = False, use_compile: bool = False) -> List[dict]:
    expanded = []
    for item in manifest["waves"][0]["representative_gpu_configs"]:
        for mode in item["modes"]:
            shape = SCALE_SHAPES[item["scale"]] if not miniature else {"L": 2, "d": 64, "H": 4, "KV": 2, "d_ff": 128}
            ctx = item["ctx"] if not miniature else min(item["ctx"], 64)
            bs = 4 if miniature else (32 if item["scale"] in ("10M", "30M") else (16 if item["scale"] == "50M" else 8))
            expanded.append({"scale": item["scale"], "ctx": ctx, "V": item["V"], "mode": mode, "batch_size": bs, **shape})
    if max_configs is not None:
        expanded = expanded[:max_configs]

    results = []
    for cfg in expanded:
        if cfg["mode"] == "2x_mps" and not miniature:
            ctx_mp = mp.get_context("spawn")
            q = ctx_mp.Queue()
            procs = [ctx_mp.Process(target=_single_gpu_bench_worker, args=(cfg, shard_path, steps, warmup, use_compile, q)) for _ in range(2)]
            for p in procs:
                p.start()
            sub = [q.get() for _ in range(2)]
            for p in procs:
                p.join()
            agg = dict(sub[0])
            agg["tok_per_sec"] = round(sum(r["tok_per_sec"] for r in sub), 1)
            agg["achieved_tflops"] = round(sum(r["achieved_tflops"] for r in sub), 2)
            if agg["h200_mfu_pct"] is not None:
                agg["h200_mfu_pct"] = round(sum(r["h200_mfu_pct"] for r in sub), 2)
            results.append(agg)
        else:
            results.append(_single_gpu_bench_worker(cfg, shard_path, steps, warmup, use_compile))
    return results


def main():
    ap = argparse.ArgumentParser(description="Wave 0 (S0): Live H200 Roofline & Cloud Data-Pipeline Calibration")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--work-dir", default="wave0_out")
    ap.add_argument("--mode", choices=["live", "fixture"], default="live")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max-configs", type=int, default=None)
    ap.add_argument("--miniature", action="store_true", help="Use tiny shapes/ctx for fast local E2E verification")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())

    vocab_sizes = (4096, 8192) if args.miniature else (4096, 8192, 16384, 32768)
    dp_meta = run_data_pipeline_benchmark(work_dir, mode=args.mode, vocab_sizes=vocab_sizes)
    first_tok = next(iter(dp_meta["tokenizers"].values()))
    sample_shard = next(iter(first_tok["train_by_source"].values()))

    gpu_results = run_gpu_throughput_matrix(
        manifest,
        shard_path=sample_shard,
        steps=args.steps,
        warmup=args.warmup,
        max_configs=args.max_configs,
        miniature=args.miniature,
        use_compile=args.compile,
    )
    report = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "miniature": args.miniature,
        "data_pipeline": dp_meta,
        "gpu_throughput_matrix": gpu_results,
    }
    out_path = work_dir / "wave0_s0_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Wave 0 S0] COMPLETE: {len(gpu_results)} configs benchmarked -> {out_path}")


if __name__ == "__main__":
    main()
