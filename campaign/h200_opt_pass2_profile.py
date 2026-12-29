#!/usr/bin/env python3
"""H200 Optimization Pass 2: Vectorized bmm, Grad-Accum vs Physical Batch, BF16 Params,
GPU-Resident Shards, Persistent Inductor Cache, Async Checkpointing & Top-5 Profiler Bottlenecks.
"""
import gc
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from h200_opt_pass_bench import OptimizedTWLModel, full_flops_per_token
from twl_trainer import DeterministicTokenCursor, TWLModelConfig


class VectorizedMLPBlock(nn.Module):
    """K independent small transformer blocks executed via batched torch.bmm."""

    def __init__(self, K: int, d: int, d_ff: int):
        super().__init__()
        self.K, self.d, self.d_ff = K, d, d_ff
        self.w12 = nn.Parameter(torch.randn(K, d, 2 * d_ff) * 0.02)
        self.w3 = nn.Parameter(torch.randn(K, d_ff, d) * 0.02)
        self.wqkv = nn.Parameter(torch.randn(K, d, 3 * d) * 0.02)
        self.wo = nn.Parameter(torch.randn(K, d, d) * 0.02)

    def forward(self, x):
        # x: (K, B*T, d)
        qkv = torch.bmm(x, self.wqkv)
        q, k, v = qkv.chunk(3, dim=-1)
        # Lightweight scaled dot-product per model (K, 1, N, d)
        att = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(1)
        x = x + torch.bmm(att, self.wo)
        a, b = torch.bmm(x, self.w12).chunk(2, dim=-1)
        return x + torch.bmm(F.silu(a) * b, self.w3)


def bench_vectorized_k_models(K: int = 8, L: int = 6, d: int = 256, d_ff: int = 704, V: int = 8192, bs: int = 16, ctx: int = 512, steps: int = 30):
    dev = torch.device("cuda")
    torch.manual_seed(42)
    emb = nn.Parameter(torch.randn(K, V, d, device=dev) * 0.02)
    blocks = nn.ModuleList([VectorizedMLPBlock(K, d, d_ff).to(dev) for _ in range(L)])
    params = [emb] + list(blocks.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, fused=True)
    idx = torch.randint(0, V, (K, bs * ctx), device=dev)
    tgt = torch.roll(idx, shifts=-1, dims=1)

    def fwd_bwd():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            # Gather K independent embeddings: (K, B*T, d)
            h = torch.gather(emb, 1, idx.unsqueeze(-1).expand(-1, -1, d))
            for blk in blocks:
                h = blk(h)
            logits = torch.bmm(h, emb.transpose(1, 2))
            loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
        loss.backward()
        opt.step()
        return float(loss.item())

    for _ in range(5):
        fwd_bwd()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        last_l = fwd_bwd()
    torch.cuda.synchronize()
    dt = time.time() - t0
    agg_toks = steps * K * bs * ctx
    return {
        "K_models": K,
        "agg_tok_per_sec": round(agg_toks / dt, 1),
        "per_model_tok_per_sec": round((agg_toks / K) / dt, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "last_loss": round(last_l, 4),
    }


def main():
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/mnt/scratch/inductor_cache"
    dev = torch.device("cuda")
    raw = np.fromfile("/mnt/scratch/wave0_out/calibration/cal_bpe_16384.bin", dtype=np.uint16)
    tr_np, va_np = raw[: int(0.9 * len(raw))], raw[int(0.9 * len(raw)) :]
    tr_gpu = torch.from_numpy(tr_np.astype(np.int64)).to(dev)
    cfg_125m = TWLModelConfig(vocab_size=16384, d_model=768, n_layers=16, n_heads=12, n_kv_heads=4, d_ff=2048, max_seq_len=1024, tied_embeddings=True)

    out = {}

    # 1. Vectorized K=4 and K=8 independent tiny models via torch.bmm
    print("=== 1. Vectorized Independent Models (torch.bmm) ===", flush=True)
    out["vectorized_bmm"] = {}
    for K in (4, 8):
        r = bench_vectorized_k_models(K=K)
        out["vectorized_bmm"][f"K{K}"] = r
        print(f"  K={K}: agg={r['agg_tok_per_sec']:,.1f} tok/s | per_model={r['per_model_tok_per_sec']:,.1f} tok/s | VRAM={r['peak_vram_gib']}G", flush=True)

    # 2. Physical Batch vs Grad Accum + GPU-Resident Shard + BF16 Weights vs FP32 Master Weights
    print("\n=== 2. Physical Batch vs Grad Accum, GPU-Resident Shard, and BF16 Params (125M) ===", flush=True)
    modes = [
        ("fp32_master_bs32_ga1_cpu_shard",  32, 1, False, False),
        ("fp32_master_bs32_ga1_gpu_shard",  32, 1, True,  False),
        ("fp32_master_bs16_ga2_gpu_shard",  16, 2, True,  False),
        ("pure_bf16_params_bs32_ga1",       32, 1, True,  True),
    ]
    out["batch_and_precision_checks"] = {}
    for label, bs, ga, gpu_res, pure_bf16 in modes:
        gc.collect(); torch.cuda.empty_cache(); torch.manual_seed(42)
        m = OptimizedTWLModel(cfg_125m, use_liger_norms=False, use_liger_flce=False).to(dev)
        if pure_bf16:
            m = m.to(torch.bfloat16)
        cm = torch.compile(m)
        opt = torch.optim.AdamW(cm.parameters(), lr=3e-4, fused=True)
        cur = DeterministicTokenCursor(tr_np, batch_size=bs, seq_len=1024)
        g_off = 0
        span = bs * 1024

        def get_b():
            nonlocal g_off
            if gpu_res:
                if g_off + span + 1 >= len(tr_gpu):
                    g_off = 0
                c = tr_gpu[g_off : g_off + span + 1]
                g_off += span
                return c[:-1].view(bs, 1024), c[1:].view(bs, 1024)
            return cur.next_batch(dev)

        t_c0 = time.time()
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                x, y = get_b()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    (cm(x, y) / ga).backward()
            opt.step()
        torch.cuda.synchronize()
        compile_s = time.time() - t_c0

        t0 = time.time()
        losses = []
        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            sl = 0.0
            for _ in range(ga):
                x, y = get_b()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    l = cm(x, y) / ga
                l.backward()
                sl += float(l.item())
            opt.step()
            losses.append(sl)
        torch.cuda.synchronize()
        dt = time.time() - t0
        tok_s = (25 * bs * ga * 1024) / dt
        out["batch_and_precision_checks"][label] = {
            "tok_per_sec": round(tok_s, 1),
            "compile_warmup_s": round(compile_s, 2),
            "loss_start": round(losses[0], 4),
            "loss_end": round(losses[-1], 4),
        }
        print(f"  {label:32s} | {tok_s:9.1f} tok/s | compile={compile_s:5.2f}s | loss {losses[0]:.4f}->{losses[-1]:.4f}", flush=True)
        del m, cm, opt

    # 3. Sync vs Async Checkpointing Stall (125M)
    print("\n=== 3. Sync vs Async Checkpointing Stall (125M) ===", flush=True)
    m = OptimizedTWLModel(cfg_125m).to(dev)
    with tempfile.TemporaryDirectory() as td:
        t0 = time.time()
        torch.save(m.state_dict(), Path(td) / "sync.pt")
        sync_s = time.time() - t0

        t0 = time.time()
        cpu_sd = {k: v.detach().to("cpu", non_blocking=True) for k, v in m.state_dict().items()}
        torch.cuda.synchronize()
        copy_s = time.time() - t0
        th = threading.Thread(target=torch.save, args=(cpu_sd, Path(td) / "async.pt"))
        th.start()
        async_main_stall_s = time.time() - t0
        th.join()
    out["checkpoint_stall"] = {"sync_save_s": round(sync_s, 3), "async_main_thread_stall_s": round(async_main_stall_s, 3), "speedup_x": round(sync_s / max(async_main_stall_s, 1e-4), 2)}
    print(f"  Sync save={sync_s:.3f}s | Async main-thread stall={async_main_stall_s:.3f}s ({out['checkpoint_stall']['speedup_x']}x lower stall)", flush=True)

    # 4. PyTorch Profiler: Top 5 Remaining Bottlenecks on Winning 125M_native_gqa_bs32
    print("\n=== 4. Top 5 Remaining Wall-Clock Bottlenecks (125M Native GQA bs=32 torch.compile) ===", flush=True)
    cm = torch.compile(m)
    opt = torch.optim.AdamW(cm.parameters(), lr=3e-4, fused=True)
    x = tr_gpu[: 32 * 1024].view(32, 1024)
    y = tr_gpu[1 : 32 * 1024 + 1].view(32, 1024)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            cm(x, y).backward()
        opt.step()
    torch.cuda.synchronize()

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                cm(x, y).backward()
            opt.step()
        torch.cuda.synchronize()

    evts = sorted(prof.key_averages(), key=lambda e: e.self_device_time_total, reverse=True)
    tot_cuda_us = max(1.0, sum(e.self_device_time_total for e in evts))
    top5 = []
    for e in evts[:8]:
        if e.self_device_time_total <= 0:
            continue
        pct = 100.0 * e.self_device_time_total / tot_cuda_us
        item = {"op": e.key[:70], "cuda_ms": round(e.self_device_time_total / 1000.0, 2), "pct_cuda_time": round(pct, 2), "calls": e.count}
        top5.append(item)
        if len(top5) == 5:
            break
    out["top5_bottlenecks_125m_bs32"] = top5
    for i, b in enumerate(top5, 1):
        print(f"  #{i} {b['op']:55s} | {b['cuda_ms']:6.2f} ms ({b['pct_cuda_time']:5.2f}%) | calls={b['calls']}", flush=True)

    out_p = Path("/mnt/scratch/wave0_out/h200_opt_pass2_profile.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
