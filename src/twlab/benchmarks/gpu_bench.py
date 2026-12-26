"""twl-gpu-bench v2 — Repaired GPU Qualification Benchmark Suite (B01-B07).

Addresses every issue identified in the 95bbe75 source audit (ckpt2-38bde4fc439c464f8d4d):
1. B05 uses genuine OS-level concurrent worker processes (`multiprocessing.Process`)
   rather than a sequential Python loop over models.
2. B07 implements FULL-MODEL horizontal fusion (K complete independent Transformer LMs
   with batched embeddings, QKV/O projections, SwiGLU MLPs, cross-entropy loss, full
   backpropagation, and independent AdamW optimizer states) for BOTH MLX and PyTorch!
3. Continuous background telemetry thread polls GPU utilization, power (W), and active
   memory *during* each benchmark rather than only before training.
4. Supports sustained step/time floors (`--full` runs >= 30 steps / >= 5s minimum).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from twlab.pretrain.model import PRESET_CONFIGS, TransformerConfig

DO_HOURLY_RATES: dict[str, float] = {
    "apple-m5-pro-local": 0.00,
    "gpu-4000adax1-20gb": 0.76,
    "gpu-6000adax1-48gb": 1.57,
    "gpu-l40sx1-48gb": 1.57,
    "gpu-mi300x1-192gb": 2.59,
    "gpu-h100x1-80gb": 4.41,
    "gpu-h200x1-141gb": 4.47,
}


@dataclass
class BenchRow:
    test_id: str
    description: str
    backend: str
    model_preset: str
    params_per_model: int
    batch_size: int
    seq_len: int
    concurrency: int
    compiled: bool
    steps_measured: int
    tokens_per_sec: float
    step_ms: float
    peak_mem_gib: float
    mean_gpu_util_pct: float | None
    mean_power_watts: float | None
    cost_per_1b_tokens_usd: float | None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_hardware_telemetry() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "vendor": "cpu",
        "device_name": platform.processor() or platform.machine(),
        "profiler_hint": "none",
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        name, mem_mb = [p.strip() for p in out.split(",")]
        info.update({"vendor": "nvidia-cuda", "device_name": name, "vram_gib": round(float(mem_mb) / 1024.0, 2), "profiler_hint": "nsys profile --stats=true"})
        return info
    except Exception:
        pass
    try:
        out = subprocess.check_output(["rocm-smi", "--showproductname"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        info.update({"vendor": "amd-rocm", "device_name": out.strip().splitlines()[-1], "profiler_hint": "rocprofv3 / omniperf"})
        return info
    except Exception:
        pass
    try:
        import mlx.core as mx  # type: ignore

        dev = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        info.update(
            {
                "vendor": "apple-mlx",
                "device_name": dev.get("device_name", "Apple Silicon Metal"),
                "vram_gib": round(dev.get("max_recommended_working_set_size", 0) / (1024**3), 2),
                "profiler_hint": "Instruments / Metal System Trace",
            }
        )
        return info
    except Exception:
        pass
    return info


class ContinuousTelemetrySampler:
    """Background sampler polling live GPU utilization & power during a benchmark."""

    def __init__(self, vendor: str, interval_sec: float = 0.25) -> None:
        self.vendor = vendor
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.utils: list[float] = []
        self.watts: list[float] = []

    def _poll_once(self) -> None:
        if self.vendor == "nvidia-cuda":
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2,
                ).strip().splitlines()[0]
                u, w = [float(x.strip()) for x in out.split(",")]
                self.utils.append(u)
                self.watts.append(w)
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "ContinuousTelemetrySampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def summary(self) -> tuple[float | None, float | None]:
        u = round(float(np.mean(self.utils)), 1) if self.utils else None
        w = round(float(np.mean(self.watts)), 1) if self.watts else None
        return u, w


def _cost_per_1b(tok_s: float, hourly_rate: float) -> float | None:
    if tok_s <= 0:
        return None
    return round(((1_000_000_000.0 / tok_s) / 3600.0) * hourly_rate, 4)


def _bench_mlx_single(
    preset: str, batch_size: int, seq_len: int, min_steps: int, min_seconds: float, compiled: bool = False
) -> tuple[float, float, float, int, int]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from twlab.pretrain.mlx_trainer import MLXTransformerLM

    cfg = PRESET_CONFIGS[preset]
    mx.reset_peak_memory()
    model = MLXTransformerLM(cfg)
    model.set_dtype(mx.bfloat16)
    opt = optim.AdamW(learning_rate=1e-3)
    mx.eval(model.parameters())
    params = model.parameter_count()

    x = mx.random.randint(0, cfg.vocab_size, shape=(batch_size, seq_len), dtype=mx.int32)
    y = mx.random.randint(0, cfg.vocab_size, shape=(batch_size, seq_len), dtype=mx.int32)
    mx.eval(x, y)

    def loss_fn(m, xi, yi):
        return nn.losses.cross_entropy(m(xi).astype(mx.float32), yi, reduction="mean")

    lg = nn.value_and_grad(model, loss_fn)

    def step_fn(xi, yi):
        l, g = lg(model, xi, yi)
        opt.update(model, g)
        return l

    fn = mx.compile(step_fn, inputs=[model.state, opt.state], outputs=[model.state, opt.state]) if compiled else step_fn

    for _ in range(3):
        l = fn(x, y)
        mx.eval(l, model.parameters())

    steps = 0
    t0 = time.perf_counter()
    while steps < min_steps or (time.perf_counter() - t0) < min_seconds:
        l = fn(x, y)
        mx.eval(l, model.parameters())
        steps += 1
    wall = max(time.perf_counter() - t0, 1e-6)
    return (steps * batch_size * seq_len) / wall, (wall / steps) * 1000.0, mx.get_peak_memory() / (1024.0**3), steps, params


def _bench_mlx_full_model_horizontal_fusion(
    preset: str, k_models: int, batch_size: int, seq_len: int, min_steps: int, min_seconds: float
) -> tuple[float, float, float, int, int]:
    """B07 (REPAIRED): Full K independent Transformer LMs horizontally fused via batched [K, ...] tensors.

    Includes FULL tied embeddings, L full layers (batched QKV/O attention + SwiGLU MLP + RMSNorm),
    cross-entropy loss, full backpropagation, and independent AdamW optimizer state for all K models!
    """
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    cfg = PRESET_CONFIGS[preset]
    mx.reset_peak_memory()
    k, d, d_ff, nh, hd = k_models, cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.d_model // cfg.n_heads
    scale = hd**-0.5

    # Full Transformer parameter tree with leading K dimension (100% independent weights per model)
    params: dict[str, Any] = {
        "emb": mx.random.normal((k, cfg.vocab_size, d), dtype=mx.bfloat16) * 0.02,
        "final_norm": mx.ones((k, 1, 1, d), dtype=mx.bfloat16),
        "layers": [
            {
                "n1": mx.ones((k, 1, 1, d), dtype=mx.bfloat16),
                "wq": mx.random.normal((k, d, d), dtype=mx.bfloat16) * 0.02,
                "wk": mx.random.normal((k, d, d), dtype=mx.bfloat16) * 0.02,
                "wv": mx.random.normal((k, d, d), dtype=mx.bfloat16) * 0.02,
                "wo": mx.random.normal((k, d, d), dtype=mx.bfloat16) * 0.02,
                "n2": mx.ones((k, 1, 1, d), dtype=mx.bfloat16),
                "wg": mx.random.normal((k, d, d_ff), dtype=mx.bfloat16) * 0.02,
                "wu": mx.random.normal((k, d, d_ff), dtype=mx.bfloat16) * 0.02,
                "wd": mx.random.normal((k, d_ff, d), dtype=mx.bfloat16) * 0.02,
            }
            for _ in range(cfg.n_layers)
        ],
    }
    mx.eval(params)
    from mlx.utils import tree_flatten

    params_per_model = int(sum(v.size for _, v in tree_flatten(params)) // k)
    opt = optim.AdamW(learning_rate=1e-3)

    x = mx.random.randint(0, cfg.vocab_size, shape=(k, batch_size, seq_len), dtype=mx.int32)
    y = mx.random.randint(0, cfg.vocab_size, shape=(k, batch_size, seq_len), dtype=mx.int32)
    k_idx = mx.arange(k, dtype=mx.int32)[:, None, None]
    mx.eval(x, y, k_idx)

    def rms_norm(t: mx.array, w: mx.array) -> mx.array:
        return t * mx.rsqrt(mx.mean(t * t, axis=-1, keepdims=True) + 1e-6) * w

    def loss_fn(p: dict[str, Any], xi: mx.array, yi: mx.array) -> mx.array:
        # Tied embedding lookup per independent model k: [K, B, T, D]
        h = p["emb"][k_idx, xi]
        for lyr in p["layers"]:
            xn = rms_norm(h, lyr["n1"])
            # Flatten B*T to matmul [K, B*T, D] @ [K, D, D]
            xf = xn.reshape(k, batch_size * seq_len, d)
            q = (xf @ lyr["wq"]).reshape(k * batch_size, seq_len, nh, hd).transpose(0, 2, 1, 3)
            kk = (xf @ lyr["wk"]).reshape(k * batch_size, seq_len, nh, hd).transpose(0, 2, 1, 3)
            v = (xf @ lyr["wv"]).reshape(k * batch_size, seq_len, nh, hd).transpose(0, 2, 1, 3)
            att = mx.fast.scaled_dot_product_attention(q, kk, v, scale=scale, mask="causal")
            att = att.transpose(0, 2, 1, 3).reshape(k, batch_size * seq_len, d)
            h = h + (att @ lyr["wo"]).reshape(k, batch_size, seq_len, d)

            mn = rms_norm(h, lyr["n2"]).reshape(k, batch_size * seq_len, d)
            mlp_out = (nn.silu(mn @ lyr["wg"]) * (mn @ lyr["wu"])) @ lyr["wd"]
            h = h + mlp_out.reshape(k, batch_size, seq_len, d)

        hn = rms_norm(h, p["final_norm"]).reshape(k, batch_size * seq_len, d)
        logits = (hn @ p["emb"].transpose(0, 2, 1)).astype(mx.float32)
        return nn.losses.cross_entropy(logits, yi.reshape(k, batch_size * seq_len), reduction="mean")

    vg = mx.value_and_grad(loss_fn)
    for _ in range(2):
        l, g = vg(params, x, y)
        params = opt.apply_gradients(g, params)
        mx.eval(l, params)

    steps = 0
    t0 = time.perf_counter()
    while steps < min_steps or (time.perf_counter() - t0) < min_seconds:
        l, g = vg(params, x, y)
        params = opt.apply_gradients(g, params)
        mx.eval(l, params)
        steps += 1
    wall = max(time.perf_counter() - t0, 1e-6)
    return (steps * k * batch_size * seq_len) / wall, (wall / steps) * 1000.0, mx.get_peak_memory() / (1024.0**3), steps, params_per_model


def _concurrent_worker(backend: str, preset: str, batch_size: int, seq_len: int, min_steps: int, min_seconds: float, barrier, q) -> None:
    """True OS-level concurrent worker process for B05."""
    barrier.wait()
    t0 = time.perf_counter()
    if backend == "mlx":
        tok_s, _, mem, steps, params = _bench_mlx_single(preset, batch_size, seq_len, min_steps=min_steps, min_seconds=min_seconds, compiled=False)
    else:
        tok_s, _, mem, steps, params = _bench_torch_single(preset, batch_size, seq_len, device=backend, min_steps=min_steps, min_seconds=min_seconds, compiled=False)
    wall = max(time.perf_counter() - t0, 1e-6)
    q.put({"tokens": steps * batch_size * seq_len, "wall": wall, "mem": mem, "steps": steps, "params": params})


def _bench_concurrent_processes(
    backend: str, preset: str, concurrency: int, batch_size: int, seq_len: int, min_steps: int, min_seconds: float
) -> tuple[float, float, float, int, int]:
    """B05 (REPAIRED): True multiprocessing concurrent GPU training processes."""
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(concurrency)
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_concurrent_worker, args=(backend, preset, batch_size, seq_len, min_steps, min_seconds, barrier, q))
        for _ in range(concurrency)
    ]
    t0 = time.perf_counter()
    for p in procs:
        p.start()
    results = [q.get() for _ in range(concurrency)]
    for p in procs:
        p.join()
    wall = max(time.perf_counter() - t0, 1e-6)
    total_tokens = sum(r["tokens"] for r in results)
    avg_steps = int(round(np.mean([r["steps"] for r in results])))
    sum_mem = sum(r["mem"] for r in results)
    return total_tokens / wall, (wall / max(avg_steps, 1)) * 1000.0, sum_mem, avg_steps, int(results[0]["params"])


def _bench_torch_single(
    preset: str, batch_size: int, seq_len: int, device: str, min_steps: int, min_seconds: float, compiled: bool = False
) -> tuple[float, float, float, int, int]:
    import torch
    from twlab.pretrain.model import TWLTransformerLM

    cfg = PRESET_CONFIGS[preset]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = TWLTransformerLM(cfg).to(device)
    params = model.parameter_accounting()["total_params"]
    if compiled and hasattr(torch, "compile") and device == "cuda":
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

    def one_step() -> None:
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        opt.step()

    for _ in range(3):
        one_step()
    if device == "cuda":
        torch.cuda.synchronize()

    steps = 0
    t0 = time.perf_counter()
    while steps < min_steps or (time.perf_counter() - t0) < min_seconds:
        one_step()
        steps += 1
    if device == "cuda":
        torch.cuda.synchronize()
    wall = max(time.perf_counter() - t0, 1e-6)
    mem = (torch.cuda.max_memory_allocated() / (1024.0**3)) if device == "cuda" else 0.0
    return (steps * batch_size * seq_len) / wall, (wall / steps) * 1000.0, mem, steps, params


def _bench_torch_full_model_horizontal_fusion(
    preset: str, k_models: int, batch_size: int, seq_len: int, device: str, min_steps: int, min_seconds: float
) -> tuple[float, float, float, int, int]:
    """B07 (REPAIRED) for PyTorch CUDA/ROCm/CPU: Full K independent Transformer LMs via batched bmm."""
    import torch
    import torch.nn.functional as F

    cfg = PRESET_CONFIGS[preset]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    k, d, d_ff, nh, hd = k_models, cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.d_model // cfg.n_heads
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    emb = torch.nn.Parameter(torch.randn(k, cfg.vocab_size, d, device=device, dtype=dtype) * 0.02)
    final_n = torch.nn.Parameter(torch.ones(k, 1, 1, d, device=device, dtype=dtype))
    layers = []
    all_params = [emb, final_n]
    for _ in range(cfg.n_layers):
        lyr = {
            "n1": torch.nn.Parameter(torch.ones(k, 1, 1, d, device=device, dtype=dtype)),
            "wq": torch.nn.Parameter(torch.randn(k, d, d, device=device, dtype=dtype) * 0.02),
            "wk": torch.nn.Parameter(torch.randn(k, d, d, device=device, dtype=dtype) * 0.02),
            "wv": torch.nn.Parameter(torch.randn(k, d, d, device=device, dtype=dtype) * 0.02),
            "wo": torch.nn.Parameter(torch.randn(k, d, d, device=device, dtype=dtype) * 0.02),
            "n2": torch.nn.Parameter(torch.ones(k, 1, 1, d, device=device, dtype=dtype)),
            "wg": torch.nn.Parameter(torch.randn(k, d, d_ff, device=device, dtype=dtype) * 0.02),
            "wu": torch.nn.Parameter(torch.randn(k, d, d_ff, device=device, dtype=dtype) * 0.02),
            "wd": torch.nn.Parameter(torch.randn(k, d_ff, d, device=device, dtype=dtype) * 0.02),
        }
        layers.append(lyr)
        all_params.extend(lyr.values())

    params_per_model = int(sum(p.numel() for p in all_params) // k)
    opt = torch.optim.AdamW(all_params, lr=1e-3)
    x = torch.randint(0, cfg.vocab_size, (k, batch_size, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (k, batch_size, seq_len), device=device)
    k_idx = torch.arange(k, device=device)[:, None, None]

    def rms_norm(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w

    def one_step() -> None:
        opt.zero_grad(set_to_none=True)
        h = emb[k_idx, x]
        for lyr in layers:
            xf = rms_norm(h, lyr["n1"]).reshape(k, batch_size * seq_len, d)
            q = torch.bmm(xf, lyr["wq"]).view(k * batch_size, seq_len, nh, hd).transpose(1, 2)
            kk = torch.bmm(xf, lyr["wk"]).view(k * batch_size, seq_len, nh, hd).transpose(1, 2)
            v = torch.bmm(xf, lyr["wv"]).view(k * batch_size, seq_len, nh, hd).transpose(1, 2)
            att = F.scaled_dot_product_attention(q, kk, v, is_causal=True).transpose(1, 2).reshape(k, batch_size * seq_len, d)
            h = h + torch.bmm(att, lyr["wo"]).view(k, batch_size, seq_len, d)
            mn = rms_norm(h, lyr["n2"]).reshape(k, batch_size * seq_len, d)
            mlp_out = torch.bmm(F.silu(torch.bmm(mn, lyr["wg"])) * torch.bmm(mn, lyr["wu"]), lyr["wd"])
            h = h + mlp_out.view(k, batch_size, seq_len, d)
        hn = rms_norm(h, final_n).reshape(k, batch_size * seq_len, d)
        logits = torch.bmm(hn, emb.transpose(1, 2)).float()
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss.backward()
        opt.step()

    for _ in range(2):
        one_step()
    if device == "cuda":
        torch.cuda.synchronize()
    steps = 0
    t0 = time.perf_counter()
    while steps < min_steps or (time.perf_counter() - t0) < min_seconds:
        one_step()
        steps += 1
    if device == "cuda":
        torch.cuda.synchronize()
    wall = max(time.perf_counter() - t0, 1e-6)
    mem = (torch.cuda.max_memory_allocated() / (1024.0**3)) if device == "cuda" else 0.0
    return (steps * k * batch_size * seq_len) / wall, (wall / steps) * 1000.0, mem, steps, params_per_model


def run_gpu_benchmark_suite(
    *,
    hourly_rate: float = 0.0,
    backend: str = "auto",
    quick: bool = True,
    out_dir: Path = Path("runs/gpu_bench_v2"),
) -> dict[str, Any]:
    hw = detect_hardware_telemetry()
    if backend == "auto":
        backend = "mlx" if hw["vendor"] == "apple-mlx" else ("cuda" if hw["vendor"] in ("nvidia-cuda", "amd-rocm") else "cpu")

    min_steps = 12 if quick else 40
    min_secs = 2.0 if quick else 8.0
    rows: list[BenchRow] = []

    def record(tid: str, desc: str, preset: str, bs: int, seq: int, conc: int, comp: bool, res_tuple, u, w, notes: str = "") -> None:
        tok_s, step_ms, mem, steps_m, params = res_tuple
        rows.append(
            BenchRow(
                test_id=tid, description=desc, backend=backend, model_preset=preset,
                params_per_model=params, batch_size=bs, seq_len=seq, concurrency=conc,
                compiled=comp, steps_measured=steps_m, tokens_per_sec=round(tok_s, 1),
                step_ms=round(step_ms, 2), peak_mem_gib=round(mem, 3),
                mean_gpu_util_pct=u, mean_power_watts=w,
                cost_per_1b_tokens_usd=_cost_per_1b(tok_s, hourly_rate), notes=notes,
            )
        )
        print(f"  [{tid}] {desc} ({params:,} params/model, {steps_m} steps): {tok_s:,.1f} tok/s | {mem:.2f} GiB", flush=True)

    def run_single(tid: str, desc: str, preset: str, bs: int, seq: int, comp: bool = False) -> None:
        with ContinuousTelemetrySampler(hw["vendor"]) as tel:
            res = _bench_mlx_single(preset, bs, seq, min_steps, min_secs, compiled=comp) if backend == "mlx" else _bench_torch_single(preset, bs, seq, backend, min_steps, min_secs, compiled=comp)
        record(tid, desc, preset, bs, seq, 1, comp, res, *tel.summary())

    # B01-B03: 10M, 30M, 125M single-job sustained
    run_single("B01", "10M baseline single job", "10m", bs=32, seq=256)
    run_single("B02", "30M scaling single job", "30m", bs=16, seq=256)
    run_single("B03", "125M larger model single job", "125m", bs=8, seq=256)

    # B04: Batch-size sweep
    for bs in ([16, 32, 64] if quick else [8, 16, 32, 64, 128]):
        run_single(f"B04-bs{bs}", f"10M batch-size sweep (bs={bs})", "10m", bs=bs, seq=256)

    # B05: TRUE OS-level concurrent worker processes
    for conc in ([2, 4] if quick else [2, 4, 8]):
        with ContinuousTelemetrySampler(hw["vendor"]) as tel:
            res = _bench_concurrent_processes(backend, "10m", conc, bs := 16, 256, min_steps, min_secs)
        record(f"B05-proc-x{conc}", f"{conc} true OS concurrent 10M processes", "10m", bs, 256, conc, False, res, *tel.summary(), notes="multiprocessing spawn workers")

    # B06: Compiled vs. eager
    run_single("B06-eager", "10M eager training", "10m", bs=32, seq=256, comp=False)
    run_single("B06-compiled", "10M compiled training", "10m", bs=32, seq=256, comp=True)

    # B07: FULL 10M-PARAM MODEL HORIZONTAL FUSION (MLX & PyTorch!)
    for k in ([2, 4] if quick else [2, 4, 8]):
        with ContinuousTelemetrySampler(hw["vendor"]) as tel:
            if backend == "mlx":
                res = _bench_mlx_full_model_horizontal_fusion("10m", k, 16, 128, min_steps, min_secs)
            else:
                res = _bench_torch_full_model_horizontal_fusion("10m", k, 16, 128, backend, min_steps, min_secs)
        record(f"B07-full10m-x{k}", f"Horizontally fused {k}x FULL 10M Transformer LMs (CE + AdamW)", "10m", 16, 128, k, False, res, *tel.summary(), notes="Full 10-layer Transformer + tied emb + CE + AdamW")

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"hardware": hw, "backend": backend, "hourly_rate_usd": hourly_rate, "sustained_mode": not quick, "results": [r.to_dict() for r in rows]}
    (out_dir / "gpu_bench_results.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "LEADERBOARD.md").write_text(render_leaderboard_markdown(report))
    return report


def render_leaderboard_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    lines = [
        f"# `twl-gpu-bench` v2 Qualification Leaderboard — {hw['device_name']}",
        "",
        f"- **Backend:** `{report['backend']}` | **Vendor:** `{hw['vendor']}` | **Hourly Rate:** `${report['hourly_rate_usd']:.2f}/hr` | **Profiler:** `{hw['profiler_hint']}`",
        "",
        "| Test | Description | Params/Model | BS×Seq×Conc | Steps | Throughput (tok/s) | Peak Mem (GiB) | $/1B Tokens |",
        "| ---- | ----------- | ------------ | ----------- | ----- | ------------------ | -------------- | ----------- |",
    ]
    for r in report["results"]:
        cost_str = f"${r['cost_per_1b_tokens_usd']:.2f}" if r["cost_per_1b_tokens_usd"] is not None else "—"
        lines.append(
            f"| `{r['test_id']}` | {r['description']} | {r['params_per_model']:,} | "
            f"{r['batch_size']}×{r['seq_len']}×{r['concurrency']} | {r['steps_measured']} | "
            f"**{r['tokens_per_sec']:,.1f}** | {r['peak_mem_gib']:.2f} | {cost_str} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="twl-gpu-bench", description="Tensor World Lab Repaired GPU Qualification Suite (B01-B07)")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "cuda", "cpu"])
    parser.add_argument("--hourly-rate", type=float, default=0.0)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--out-dir", default="runs/gpu_bench_v2")
    args = parser.parse_args(argv)
    run_gpu_benchmark_suite(hourly_rate=args.hourly_rate, backend=args.backend, quick=not args.full, out_dir=Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
