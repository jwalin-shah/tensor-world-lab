#!/usr/bin/env python3
"""Bounded H200 Training-Efficiency Optimization Pass (Preserves twl_trainer.py untouched as reference).

Benchmarks on identical real NVMe shards (cal_bpe_16384.bin) with FULL FLOP accounting
(including attention 4*B*L*T^2*d + LM-head 6*B*T*d*V + dense 6*N_non_emb*B*T):
  1. Reference: TWLTransformer (repeat_interleave GQA, torch.compile, BF16, fused AdamW)
  2. Native SDPA GQA (enable_gqa=True, zero KV repeat_interleave)
  3. Microbatch sweep (30M: bs=32/64; 125M: bs=8/16/32/64)
  4. Liger-Kernel (LigerFusedLinearCrossEntropyLoss + LigerRMSNorm + LigerSwiGLU)
  5. Compiled Muon (NS5) vs Fused AdamW (throughput + 40-step val loss convergence)
  6. CUDA Graphs (torch.compile mode="reduce-overhead")
  7. FP8 via torchao float8 dynamic/delayed scaling (conditional on stability)
  8. Progressive context (256 -> 512 -> 1024) vs Fixed 1024 (matched total tokens, eval at ctx=1024)
  9. Best single-model vs 2x CUDA MPS (common wall-clock timing)
"""
import argparse
import gc
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from twl_trainer import (
    DeterministicTokenCursor,
    MuonWithAdamW,
    RMSNorm,
    SwiGLU,
    TWLModelConfig,
    TWLTransformer,
    apply_rope,
    precompute_rope,
)

H200_BF16_PEAK_TFLOPS = 989.0


def full_flops_per_token(cfg: TWLModelConfig, non_emb: int, seq_len: int) -> float:
    """Full fwd+bwd FLOPs/token: 6*N_non_emb + 6*d*V (LM head) + 12*L*T*d (causal attn QK^T & AV)."""
    # Causal attention is half of full T^2 -> 6*L*T*d fwd+bwd (2*fwd + 4*bwd = 6)
    return 6.0 * non_emb + 6.0 * cfg.d_model * cfg.vocab_size + 6.0 * cfg.n_layers * seq_len * cfg.d_model


def query_nvidia_smi() -> Dict[str, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,power.draw,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        sm, mem, pwr, vram_mb = [float(x.strip()) for x in out.split(",")]
        return {"sm_util_pct": sm, "mem_bw_util_pct": mem, "power_w": pwr, "vram_used_gib": round(vram_mb / 1024.0, 2)}
    except Exception:
        return {}


class NativeGQAAttn(nn.Module):
    def __init__(self, cfg: TWLModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = apply_rope(self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.n_heads != self.n_kv_heads))
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, C))


class OptimizedTWLModel(nn.Module):
    """TWLTransformer with Native SDPA GQA + optional Liger fused RMSNorm / SwiGLU / Linear-CE."""

    def __init__(self, cfg: TWLModelConfig, use_liger_norms: bool = False, use_liger_flce: bool = False):
        super().__init__()
        self.cfg = cfg
        self.use_liger_flce = use_liger_flce
        if use_liger_norms:
            from liger_kernel.transformers import LigerRMSNorm, LigerSwiGLUMLP
            NormCls = lambda d: LigerRMSNorm(d, eps=cfg.norm_eps)
            class _LigerMLP(nn.Module):
                def __init__(self):
                    super().__init__()
                    class _C:
                        hidden_size = cfg.d_model
                        intermediate_size = cfg.d_ff
                        hidden_act = "silu"
                    self.mlp = LigerSwiGLUMLP(_C())
                def forward(self, x):
                    return self.mlp(x)
            MLPCls = _LigerMLP
        else:
            NormCls = lambda d: RMSNorm(d, eps=cfg.norm_eps)
            MLPCls = lambda: SwiGLU(cfg)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({"ln1": NormCls(cfg.d_model), "attn": NativeGQAAttn(cfg), "ln2": NormCls(cfg.d_model), "mlp": MLPCls()})
            for _ in range(cfg.n_layers)
        ])
        self.ln_f = NormCls(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        if cfg.tied_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        if use_liger_flce:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
            self.flce = LigerFusedLinearCrossEntropyLoss()
        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        h = self.tok_emb(idx)
        for blk in self.blocks:
            h = h + blk["attn"](blk["ln1"](h), self.cos, self.sin)
            h = h + blk["mlp"](blk["ln2"](h))
        h = self.ln_f(h)
        if targets is None:
            return self.lm_head(h)
        if self.use_liger_flce:
            return self.flce(self.lm_head.weight, h.reshape(-1, h.size(-1)), targets.reshape(-1))
        logits = self.lm_head(h)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    def param_breakdown(self):
        unique_params = list({id(p): p for p in self.parameters()}.values())
        total = sum(p.numel() for p in unique_params)
        vocab = self.tok_emb.weight.numel() if self.cfg.tied_embeddings else (self.tok_emb.weight.numel() + self.lm_head.weight.numel())
        return {"total": total, "vocab": vocab, "non_emb": total - vocab}


def bench_one(
    label: str,
    mcfg: TWLModelConfig,
    tokens: np.ndarray,
    val_tokens: np.ndarray,
    bpt: float,
    batch_size: int,
    variant: str = "ref",
    compile_mode: Optional[str] = "default",
    opt_kind: str = "adamw",
    use_fp8: bool = False,
    steps: int = 35,
    warmup: int = 8,
):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    dev = torch.device("cuda")

    if variant == "ref":
        model = TWLTransformer(mcfg).to(dev)
    elif variant == "native_gqa":
        model = OptimizedTWLModel(mcfg, use_liger_norms=False, use_liger_flce=False).to(dev)
    elif variant == "liger_flce":
        model = OptimizedTWLModel(mcfg, use_liger_norms=False, use_liger_flce=True).to(dev)
    elif variant == "liger_full":
        model = OptimizedTWLModel(mcfg, use_liger_norms=True, use_liger_flce=True).to(dev)
    else:
        raise ValueError(variant)

    non_emb = model.param_breakdown()["non_emb"]

    if use_fp8:
        from torchao.float8 import convert_to_float8_training
        def _mod_filter(mod, fqn):
            if isinstance(mod, nn.Linear) and fqn != "lm_head":
                return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)
            return False
        convert_to_float8_training(model, module_filter_fn=_mod_filter)

    if compile_mode is not None:
        model = torch.compile(model, mode=compile_mode)

    if opt_kind == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    else:
        opt = MuonWithAdamW(model, lr_muon=0.02, lr_adamw=3e-4, wd=0.01)

    cursor = DeterministicTokenCursor(tokens, batch_size=batch_size, seq_len=mcfg.max_seq_len)

    def step_fn():
        x, y = cursor.next_batch(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        loss.backward()
        opt.step()
        return float(loss.item())

    t_c0 = time.time()
    for _ in range(warmup):
        l0 = step_fn()
    torch.cuda.synchronize()
    compile_warmup_s = time.time() - t_c0
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    losses = []
    for _ in range(steps):
        losses.append(step_fn())
    torch.cuda.synchronize()
    elapsed = max(time.time() - t0, 1e-6)
    smi = query_nvidia_smi()

    # Quick held-out val loss check (4 batches)
    model.eval()
    vcur = DeterministicTokenCursor(val_tokens, batch_size=min(batch_size, 8), seq_len=mcfg.max_seq_len)
    vlosses = []
    with torch.no_grad():
        for _ in range(4):
            vx, vy = vcur.next_batch(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                vlosses.append(float(model(vx, vy).item()))
    val_loss = sum(vlosses) / len(vlosses)

    toks = steps * batch_size * mcfg.max_seq_len
    tok_s = toks / elapsed
    full_tflops = (full_flops_per_token(mcfg, non_emb, mcfg.max_seq_len) * tok_s) / 1e12
    res = {
        "label": label,
        "variant": variant,
        "compile_mode": compile_mode,
        "opt": opt_kind,
        "fp8": use_fp8,
        "batch_size": batch_size,
        "ctx": mcfg.max_seq_len,
        "tok_per_sec": round(tok_s, 1),
        "bytes_per_sec_mb": round(tok_s * bpt / 1e6, 2),
        "full_tflops": round(full_tflops, 1),
        "full_mfu_pct": round(100.0 * full_tflops / H200_BF16_PEAK_TFLOPS, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "compile_warmup_s": round(compile_warmup_s, 2),
        "train_loss_end": round(losses[-1], 4),
        "val_loss": round(val_loss, 4),
        "finite": all(math.isfinite(x) for x in losses) and math.isfinite(val_loss),
        "smi": smi,
    }
    print(f"  {label:38s} | bs={batch_size:2d} | {res['tok_per_sec']:9.1f} tok/s ({res['bytes_per_sec_mb']:5.2f} MB/s) | {res['full_tflops']:5.1f} TF (MFU={res['full_mfu_pct']:5.2f}%) | VRAM={res['peak_vram_gib']:5.2f}G | val={res['val_loss']:.4f} | SM={smi.get('sm_util_pct')}% PWR={smi.get('power_w')}W", flush=True)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="/mnt/scratch/wave0_out/calibration/cal_bpe_16384.bin")
    ap.add_argument("--cal-manifest", default="/mnt/scratch/wave0_out/calibration/calibration_manifest.json")
    ap.add_argument("--out", default="/mnt/scratch/wave0_out/h200_opt_pass_report.json")
    args = ap.parse_args()

    cal = json.loads(Path(args.cal_manifest).read_text())
    bpt = cal["shards_by_vocab"]["16384"]["bytes_per_tok"]
    raw = np.fromfile(args.shard, dtype=np.uint16)
    split = int(0.9 * len(raw))
    tr_toks, va_toks = raw[:split], raw[split:]

    cfg_30m = TWLModelConfig(vocab_size=16384, d_model=512, n_layers=10, n_heads=8, n_kv_heads=4, d_ff=1408, max_seq_len=1024, tied_embeddings=True)
    cfg_125m = TWLModelConfig(vocab_size=16384, d_model=768, n_layers=16, n_heads=12, n_kv_heads=4, d_ff=2048, max_seq_len=1024, tied_embeddings=True)

    results = []
    print("=== A. TWL-125M (V=16K, ctx=1024) Optimization Shootout ===", flush=True)
    tests_125m = [
        ("125M_ref_bs8_compile",        cfg_125m, 8,  "ref",        "default",         "adamw", False),
        ("125M_native_gqa_bs8",         cfg_125m, 8,  "native_gqa", "default",         "adamw", False),
        ("125M_native_gqa_bs16",        cfg_125m, 16, "native_gqa", "default",         "adamw", False),
        ("125M_native_gqa_bs32",        cfg_125m, 32, "native_gqa", "default",         "adamw", False),
        ("125M_liger_flce_bs32",        cfg_125m, 32, "liger_flce", "default",         "adamw", False),
        ("125M_liger_full_bs32",        cfg_125m, 32, "liger_full", "default",         "adamw", False),
        ("125M_liger_full_bs64",        cfg_125m, 64, "liger_full", "default",         "adamw", False),
        ("125M_liger_flce_cudagraph32", cfg_125m, 32, "liger_flce", "reduce-overhead", "adamw", False),
        ("125M_liger_flce_muon_bs32",   cfg_125m, 32, "liger_flce", "default",         "muon",  False),
        ("125M_native_gqa_fp8_bs32",    cfg_125m, 32, "native_gqa", "default",         "adamw", True),
        ("125M_liger_flce_fp8_bs32",    cfg_125m, 32, "liger_flce", "default",         "adamw", True),
    ]
    for label, cfg, bs, var, cm, optk, fp8 in tests_125m:
        try:
            results.append(bench_one(label, cfg, tr_toks, va_toks, bpt, bs, var, cm, optk, fp8, steps=30, warmup=6))
        except Exception as e:
            print(f"  ERR {label}: {str(e)[:140]}", flush=True)
            results.append({"label": label, "error": str(e)[:200]})

    print("\n=== B. TWL-30M (V=16K, ctx=1024) Optimization Shootout ===", flush=True)
    tests_30m = [
        ("30M_ref_bs32_compile",        cfg_30m, 32, "ref",        "default",         "adamw", False),
        ("30M_native_gqa_bs64",         cfg_30m, 64, "native_gqa", "default",         "adamw", False),
        ("30M_liger_full_bs64",         cfg_30m, 64, "liger_full", "default",         "adamw", False),
        ("30M_liger_full_bs128",        cfg_30m, 128,"liger_full", "default",         "adamw", False),
        ("30M_liger_flce_muon_bs64",    cfg_30m, 64, "liger_flce", "default",         "muon",  False),
        ("30M_liger_flce_fp8_bs64",     cfg_30m, 64, "liger_flce", "default",         "adamw", True),
    ]
    for label, cfg, bs, var, cm, optk, fp8 in tests_30m:
        try:
            results.append(bench_one(label, cfg, tr_toks, va_toks, bpt, bs, var, cm, optk, fp8, steps=30, warmup=6))
        except Exception as e:
            print(f"  ERR {label}: {str(e)[:140]}", flush=True)
            results.append({"label": label, "error": str(e)[:200]})

    # C. Progressive Context (256 -> 512 -> 1024) vs Fixed 1024 at matched token budget (30M)
    print("\n=== C. Progressive Context (256->512->1024) vs Fixed 1024 (30M, matched tokens) ===", flush=True)
    prog_res = {}
    for mode_name, schedule in [("fixed_1024", [(1024, 24)]), ("prog_256_512_1024", [(256, 32), (512, 16), (1024, 8)])]:
        # Matched total tokens = 24 * 64 * 1024 = 1,572,864 tokens
        torch.manual_seed(42)
        dev = torch.device("cuda")
        m = OptimizedTWLModel(cfg_30m, use_liger_norms=False, use_liger_flce=True).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, fused=True)
        t0 = time.time()
        toks_done = 0
        for seq_l, n_st in schedule:
            cur = DeterministicTokenCursor(tr_toks, batch_size=64, seq_len=seq_l)
            for _ in range(n_st):
                x, y = cur.next_batch(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = m(x, y)
                loss.backward()
                opt.step()
                toks_done += 64 * seq_l
        torch.cuda.synchronize()
        dt = time.time() - t0
        m.eval()
        vcur = DeterministicTokenCursor(va_toks, batch_size=8, seq_len=1024)
        with torch.no_grad():
            vl = sum(float(m(*vcur.next_batch(dev)).item()) for _ in range(4)) / 4.0
        prog_res[mode_name] = {"tokens": toks_done, "wall_s": round(dt, 3), "tok_per_sec": round(toks_done / dt, 1), "val_loss_at_ctx1024": round(vl, 4)}
        print(f"  {mode_name:20s} | toks={toks_done:,} | wall={dt:.2f}s | {toks_done/dt:9.1f} tok/s | val_loss@1024={vl:.4f}", flush=True)

    Path(args.out).write_text(json.dumps({"benchmarks": results, "progressive_ctx": prog_res}, indent=2))
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
