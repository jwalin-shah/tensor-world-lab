#!/usr/bin/env python3
"""Wave 0 (S0): Complete Live H200 Roofline & Cloud Data-Pipeline Calibration Runner.

Key scientific safeguards:
  - Strictly tags output as `purpose: "calibration_only_do_not_train"` (Wave 1 refuses to train on it).
  - Keeps `dclm_baseline` and `dclm_qc7_fw3_exact` as separate sources.
  - Uses exact tokenizer-specific shards for every vocabulary config (ZERO modulo remapping!).
  - Verifies NVIDIA CUDA MPS daemon is active before 2x_mps runs and measures aggregate
    throughput using synchronized common wall-clock timing (mp.Barrier + max(t_end) - min(t_start)).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from prepare_production_corpus import _generate_distinct_fixture_corpus, reconstruct_datadecide_raw_uint16
from twl_trainer import DeterministicTokenCursor, StreamingMinHashLSHDeduplicator, TWLModelConfig, TWLTransformer, canonical_doc_record

H200_BF16_PEAK_TFLOPS = 989.0
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "campaign" / "08_pretrain_design_manifest.json"

SCALE_SHAPES = {
    "10M":  {"L": 10, "d": 256, "H": 4,  "KV": 2, "d_ff": 704},
    "30M":  {"L": 10, "d": 512, "H": 8,  "KV": 4, "d_ff": 1408},
    "50M":  {"L": 14, "d": 512, "H": 8,  "KV": 4, "d_ff": 1408},
    "125M": {"L": 16, "d": 768, "H": 12, "KV": 4, "d_ff": 2048},
}


def ensure_cuda_mps_active() -> Tuple[bool, str]:
    """Verify NVIDIA CUDA MPS daemon is running on CUDA hosts; start if inactive."""
    if not torch.cuda.is_available():
        return False, "non_cuda_host"
    try:
        out = subprocess.check_output("echo get_server_list | nvidia-cuda-mps-control", shell=True, text=True, timeout=5).strip()
        if out:
            return True, f"mps_active_pids={out}"
        subprocess.run("nvidia-cuda-mps-control -d", shell=True, check=True, timeout=10)
        return True, "mps_started_successfully"
    except Exception as e:
        return False, f"mps_unavailable:{str(e)[:100]}"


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


def run_calibration_dataprep(work_dir: Path, mode: str = "fixture", vocab_sizes=(4096, 8192, 16384, 32768)) -> dict:
    """Prepare tokenizer-specific calibration shards (explicitly marked calibration-only)."""
    cal_dir = work_dir / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if mode == "live":
        import requests
        from datasets import load_dataset
        from transformers import AutoTokenizer

        by_src = {}
        for name, repo, cfg, lim in [
            ("dclm_baseline", "mlfoundations/dclm-baseline-1.0", None, 400),
            ("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", 400),
            ("python_edu", "Avelina/python-edu-cleaned", None, 250),
        ]:
            ds = load_dataset(repo, cfg, split="train", streaming=True)
            docs = []
            for row in ds:
                txt = row.get("text") or row.get("content") or ""
                if len(txt) > 64:
                    docs.append(canonical_doc_record(name, txt[:8192]))
                if len(docs) >= lim:
                    break
            by_src[name] = docs

        olmo_tok = AutoTokenizer.from_pretrained("allenai/OLMo-1B-0724-hf")
        url = "https://huggingface.co/datasets/allenai/DataDecide-data-recipes/resolve/main/preprocessed/dclm/v0_rep32_ft7percentile_fw3/gpt-neox-olmo-dolma-v1_5/part-00-00000.npy"
        r = requests.get(url, headers={"Range": "bytes=0-4194303"}, allow_redirects=True, timeout=60)
        r.raise_for_status()
        by_src["dclm_qc7_fw3_exact"] = [canonical_doc_record("dclm_qc7_fw3_exact", t) for t in reconstruct_datadecide_raw_uint16(r.content, olmo_tok) if len(t) > 64]
    else:
        by_src = _generate_distinct_fixture_corpus(docs_per_source=40)

    raw_bytes = sum(int(d["raw_utf8_bytes"]) for docs in by_src.values() for d in docs)
    t_dl = max(time.time() - t0, 1e-6)

    all_docs = [d for docs in by_src.values() for d in docs]
    t_dedup0 = time.time()
    deduper = StreamingMinHashLSHDeduplicator(eval_docs=[], num_perm=64, bands=16, shingle_k=8)
    clean_docs = [d for d in all_docs if deduper.accept(d)]
    t_dedup = max(time.time() - t_dedup0, 1e-6)
    texts = [str(d["text"]) for d in clean_docs]
    total_raw_bytes = sum(int(d["raw_utf8_bytes"]) for d in clean_docs)

    t_tok0 = time.time()
    shards_by_vocab = {}
    total_toks = 0
    for vs in vocab_sizes:
        tok = Tokenizer(BPE())
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(texts, trainer=BpeTrainer(vocab_size=vs, min_frequency=1, special_tokens=["<|eos|>"]))
        eos_id = tok.token_to_id("<|eos|>")
        ids = []
        for txt in texts:
            ids.extend(tok.encode(txt).ids)
            ids.append(eos_id)
        arr = np.array(ids, dtype=np.uint16)
        assert int(arr.max()) < vs, f"Token ID {arr.max()} >= vocab {vs}"
        sp = cal_dir / f"cal_bpe_{vs}.bin"
        arr.tofile(sp)
        total_toks += len(arr)
        shards_by_vocab[str(vs)] = {
            "path": str(sp),
            "vocab_size": int(tok.get_vocab_size()),
            "tokens": int(len(arr)),
            "bytes_per_tok": round(total_raw_bytes / max(1, len(arr)), 3),
        }
    t_tok = max(time.time() - t_tok0, 1e-6)

    meta = {
        "purpose": "calibration_only_do_not_train",
        "mode": mode,
        "download_and_decode_mb_s": round((raw_bytes / 1e6) / t_dl, 2),
        "dedup_docs_per_sec": round(len(all_docs) / t_dedup, 1),
        "tokenize_mtok_per_sec": round((total_toks / 1e6) / t_tok, 3),
        "shards_by_vocab": shards_by_vocab,
    }
    (cal_dir / "calibration_manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


def _bench_worker(cfg_dict: dict, shard_path: str, steps: int, warmup: int, use_compile: bool, barrier=None, ret_q=None):
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    tokens = np.fromfile(shard_path, dtype=np.uint16)
    # Strictly assert tokenizer-specific shard — ZERO modulo remapping!
    assert int(tokens.max()) < cfg_dict["V"], f"Shard max ID {tokens.max()} >= V={cfg_dict['V']}; modulo remapping forbidden"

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
    cursor = DeterministicTokenCursor(tokens, batch_size=bs, seq_len=cfg_dict["ctx"])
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
    elif dev.type == "mps":
        torch.mps.synchronize()

    if barrier is not None:
        barrier.wait()
    t_start = time.time()
    data_t = 0.0
    last_loss = 0.0
    for _ in range(steps):
        dt_d, last_loss = run_step()
        data_t += dt_d
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()
    t_end = time.time()

    toks = steps * bs * cfg_dict["ctx"]
    elapsed = max(t_end - t_start, 1e-6)
    non_emb = model.param_breakdown()["non_emb"]
    res = {
        "scale": cfg_dict["scale"],
        "ctx": cfg_dict["ctx"],
        "V": cfg_dict["V"],
        "mode": cfg_dict["mode"],
        "device": str(dev),
        "batch_size": bs,
        "tokens": toks,
        "t_start": t_start,
        "t_end": t_end,
        "tok_per_sec": round(toks / elapsed, 1),
        "non_emb_params": non_emb,
        "achieved_tflops": round((6.0 * non_emb * (toks / elapsed)) / 1e12, 2),
        "h200_mfu_pct": round(100.0 * ((6.0 * non_emb * (toks / elapsed)) / 1e12) / H200_BF16_PEAK_TFLOPS, 2) if dev.type == "cuda" else None,
        "data_stall_pct": round(100.0 * data_t / elapsed, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if dev.type == "cuda" else None,
        "nvidia_smi": query_nvidia_smi(),
        "last_loss": round(last_loss, 4),
    }
    if ret_q is not None:
        ret_q.put(res)
    return res


def run_gpu_throughput_matrix(manifest: dict, cal_meta: dict, steps: int = 20, warmup: int = 3, max_configs: Optional[int] = None, miniature: bool = False, use_compile: bool = False) -> List[dict]:
    mps_ok, mps_status = ensure_cuda_mps_active()
    expanded = []
    for item in manifest["waves"][0]["representative_gpu_configs"]:
        if str(item["V"]) not in cal_meta["shards_by_vocab"]:
            continue
        for mode in item["modes"]:
            shape = SCALE_SHAPES[item["scale"]] if not miniature else {"L": 2, "d": 64, "H": 4, "KV": 2, "d_ff": 128}
            ctx = item["ctx"] if not miniature else min(item["ctx"], 64)
            bs = 4 if miniature else (32 if item["scale"] in ("10M", "30M") else (16 if item["scale"] == "50M" else 8))
            expanded.append({"scale": item["scale"], "ctx": ctx, "V": item["V"], "mode": mode, "batch_size": bs, **shape})
    if max_configs is not None:
        expanded = expanded[:max_configs]

    results = []
    for cfg in expanded:
        shard_info = cal_meta["shards_by_vocab"][str(cfg["V"])]
        shard_path = shard_info["path"]
        bpt = shard_info["bytes_per_tok"]
        if cfg["mode"] == "2x_mps":
            if torch.cuda.is_available() and not mps_ok:
                raise RuntimeError(f"2x_mps requested on CUDA but MPS daemon inactive: {mps_status}")
            ctx_mp = mp.get_context("spawn")
            q = ctx_mp.Queue()
            barrier = ctx_mp.Barrier(2)
            procs = [ctx_mp.Process(target=_bench_worker, args=(cfg, shard_path, steps, warmup, use_compile, barrier, q)) for _ in range(2)]
            for p in procs:
                p.start()
            sub = [q.get() for _ in range(2)]
            for p in procs:
                p.join()
            # Common wall-clock timing across both concurrent processes!
            common_wall = max(r["t_end"] for r in sub) - min(r["t_start"] for r in sub)
            tot_toks = sum(r["tokens"] for r in sub)
            agg_tok_s = tot_toks / max(common_wall, 1e-6)
            agg_tflops = (6.0 * sub[0]["non_emb_params"] * agg_tok_s) / 1e12
            agg = dict(sub[0])
            agg["mps_status"] = mps_status
            agg["common_wall_s"] = round(common_wall, 4)
            agg["tok_per_sec"] = round(agg_tok_s, 1)
            agg["bytes_per_sec"] = round(agg_tok_s * bpt, 1)
            agg["achieved_tflops"] = round(agg_tflops, 2)
            if agg["h200_mfu_pct"] is not None:
                agg["h200_mfu_pct"] = round(100.0 * agg_tflops / H200_BF16_PEAK_TFLOPS, 2)
            results.append(agg)
        else:
            r = _bench_worker(cfg, shard_path, steps, warmup, use_compile)
            r["bytes_per_sec"] = round(r["tok_per_sec"] * bpt, 1)
            results.append(r)
    return results


def main():
    ap = argparse.ArgumentParser(description="Wave 0 (S0): Live H200 Roofline & Calibration Runner")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--work-dir", default="wave0_out")
    ap.add_argument("--mode", choices=["live", "fixture"], default="live")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max-configs", type=int, default=None)
    ap.add_argument("--miniature", action="store_true")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())
    vocab_sizes = (4096, 8192) if args.miniature else (4096, 8192, 16384, 32768)
    cal_meta = run_calibration_dataprep(work_dir, mode=args.mode, vocab_sizes=vocab_sizes)
    gpu_results = run_gpu_throughput_matrix(manifest, cal_meta, steps=args.steps, warmup=args.warmup, max_configs=args.max_configs, miniature=args.miniature, use_compile=args.compile)
    report = {"completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "purpose": "calibration_only_do_not_train", "calibration_dataprep": cal_meta, "gpu_throughput_matrix": gpu_results}
    out_path = work_dir / "wave0_s0_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Wave 0 S0] COMPLETE: {len(gpu_results)} tokenizer-specific configs benchmarked -> {out_path}")


if __name__ == "__main__":
    main()
