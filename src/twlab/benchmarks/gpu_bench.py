"""twl-gpu-bench — Reusable Hardware & Cloud GPU Qualification Benchmark Suite (B01-B07).

Automatically detects hardware (NVIDIA CUDA + nvidia-smi, AMD ROCm + rocm-smi,
Apple Silicon MLX/MPS, or CPU), executes the standardized B01-B07 matrix,
computes cost per 1B tokens at DigitalOcean hourly rates, and generates a
comparative Markdown leaderboard.

Authorization Guardrail:
    This tool ONLY benchmarks the machine it runs on. It NEVER provisions
    cloud instances or spends credits.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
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
    batch_size: int
    seq_len: int
    concurrency: int
    compiled: bool
    tokens_per_sec: float
    step_ms: float
    peak_mem_gib: float
    cost_per_1b_tokens_usd: float | None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_hardware_telemetry() -> dict[str, Any]:
    """Auto-detect GPU vendor, VRAM, power, and profiler availability."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "vendor": "cpu",
        "device_name": platform.processor() or platform.machine(),
        "profiler_hint": "none",
        "power_watts": None,
        "gpu_util_pct": None,
    }
    # Check NVIDIA CUDA
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        info.update(
            {
                "vendor": "nvidia-cuda",
                "device_name": parts[0],
                "vram_gib": round(float(parts[1]) / 1024.0, 2),
                "gpu_util_pct": float(parts[2]),
                "power_watts": float(parts[3]),
                "profiler_hint": "nsys profile --stats=true",
            }
        )
        return info
    except Exception:
        pass

    # Check AMD ROCm
    try:
        out = subprocess.check_output(["rocm-smi", "--showproductname"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        info.update({"vendor": "amd-rocm", "device_name": out.strip().splitlines()[-1], "profiler_hint": "rocprofv3 / omniperf"})
        return info
    except Exception:
        pass

    # Check Apple Silicon MLX / MPS
    try:
        import mlx.core as mx  # type: ignore

        dev_info = mx.metal.device_info() if hasattr(mx, "metal") else {}
        info.update(
            {
                "vendor": "apple-mlx",
                "device_name": dev_info.get("device_name", "Apple Silicon Metal"),
                "vram_gib": round(dev_info.get("max_recommended_working_set_size", 0) / (1024**3), 2),
                "profiler_hint": "Instruments / Metal System Trace",
            }
        )
        return info
    except Exception:
        pass

    return info


def _cost_per_1b(tok_s: float, hourly_rate: float) -> float | None:
    if tok_s <= 0:
        return None
    hours_for_1b = (1_000_000_000.0 / tok_s) / 3600.0
    return round(hours_for_1b * hourly_rate, 4)


def _bench_mlx_single(
    preset: str,
    batch_size: int,
    seq_len: int,
    steps: int = 8,
    warmup: int = 2,
    compiled: bool = False,
    concurrency: int = 1,
) -> tuple[float, float, float]:
    """Measure native MLX training throughput (tok/s, ms/step, peak GiB)."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from twlab.pretrain.mlx_trainer import MLXTransformerLM

    cfg = PRESET_CONFIGS[preset]
    mx.reset_peak_memory()
    models = [MLXTransformerLM(cfg) for _ in range(concurrency)]
    opts = [optim.AdamW(learning_rate=1e-3) for _ in range(concurrency)]
    for m in models:
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())

    x = mx.random.randint(0, cfg.vocab_size, shape=(batch_size, seq_len), dtype=mx.int32)
    y = mx.random.randint(0, cfg.vocab_size, shape=(batch_size, seq_len), dtype=mx.int32)
    mx.eval(x, y)

    def make_step_fn(m: MLXTransformerLM, opt: optim.Optimizer):
        def loss_fn(model, xi, yi):
            return nn.losses.cross_entropy(model(xi).astype(mx.float32), yi, reduction="mean")

        lg = nn.value_and_grad(m, loss_fn)

        def step_fn(xi, yi):
            l, g = lg(m, xi, yi)
            opt.update(m, g)
            return l

        return mx.compile(step_fn, inputs=[m.state, opt.state], outputs=[m.state, opt.state]) if compiled else step_fn

    step_fns = [make_step_fn(m, o) for m, o in zip(models, opts)]

    for _ in range(warmup):
        losses = [fn(x, y) for fn in step_fns]
        mx.eval(*losses, *[m.parameters() for m in models])

    t0 = time.perf_counter()
    for _ in range(steps):
        losses = [fn(x, y) for fn in step_fns]
        mx.eval(*losses, *[m.parameters() for m in models])
    wall = max(time.perf_counter() - t0, 1e-6)

    total_tokens = steps * batch_size * seq_len * concurrency
    peak_gib = mx.get_peak_memory() / (1024.0**3)
    return total_tokens / wall, (wall / steps) * 1000.0, peak_gib


def _bench_mlx_vectorized_ensemble(k_models: int = 4, batch_size: int = 16, seq_len: int = 128, steps: int = 8) -> tuple[float, float, float]:
    """B07: Horizontal fusion — vectorized K independent 2-layer MLP/attention blocks via batched matmul."""
    import mlx.core as mx

    mx.reset_peak_memory()
    d, d_ff = 256, 704
    w1 = mx.random.normal((k_models, d, d_ff), dtype=mx.bfloat16) * 0.02
    w2 = mx.random.normal((k_models, d_ff, d), dtype=mx.bfloat16) * 0.02
    x = mx.random.normal((k_models, batch_size * seq_len, d), dtype=mx.bfloat16)
    mx.eval(w1, w2, x)

    def fwd_loss(w1_in, w2_in, x_in):
        h = mx.maximum(x_in @ w1_in, 0.0)
        out = h @ w2_in
        return mx.mean((out - x_in) ** 2)

    vg = mx.value_and_grad(fwd_loss, argnums=(0, 1))
    for _ in range(2):
        l, (g1, g2) = vg(w1, w2, x)
        mx.eval(l, g1, g2)

    t0 = time.perf_counter()
    for _ in range(steps):
        l, (g1, g2) = vg(w1, w2, x)
        w1 = w1 - 1e-3 * g1
        w2 = w2 - 1e-3 * g2
        mx.eval(l, w1, w2)
    wall = max(time.perf_counter() - t0, 1e-6)
    total_tokens = steps * batch_size * seq_len * k_models
    return total_tokens / wall, (wall / steps) * 1000.0, mx.get_peak_memory() / (1024.0**3)


def _bench_torch_single(
    preset: str,
    batch_size: int,
    seq_len: int,
    device: str = "cuda",
    steps: int = 8,
    warmup: int = 2,
    compiled: bool = False,
    concurrency: int = 1,
) -> tuple[float, float, float]:
    """Measure PyTorch CUDA / ROCm / CPU training throughput (tok/s, ms/step, peak GiB)."""
    import torch
    from twlab.pretrain.model import TWLTransformerLM

    cfg = PRESET_CONFIGS[preset]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    models = [TWLTransformerLM(cfg).to(device) for _ in range(concurrency)]
    if compiled and hasattr(torch, "compile") and device == "cuda":
        models = [torch.compile(m) for m in models]
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in models]

    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

    def run_step() -> None:
        for m, opt in zip(models, opts):
            opt.zero_grad(set_to_none=True)
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = m(x, y)
            else:
                _, loss = m(x, y)
            assert loss is not None
            loss.backward()
            opt.step()

    for _ in range(warmup):
        run_step()
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(steps):
        run_step()
    if device == "cuda":
        torch.cuda.synchronize()
    wall = max(time.perf_counter() - t0, 1e-6)

    peak_gib = (torch.cuda.max_memory_allocated() / (1024.0**3)) if device == "cuda" else 0.0
    total_tokens = steps * batch_size * seq_len * concurrency
    return total_tokens / wall, (wall / steps) * 1000.0, peak_gib


def run_gpu_benchmark_suite(
    *,
    hourly_rate: float = 0.0,
    backend: str = "auto",
    quick: bool = True,
    out_dir: Path = Path("runs/gpu_bench"),
) -> dict[str, Any]:
    """Execute the standardized B01-B07 qualification matrix and write leaderboard."""
    hw = detect_hardware_telemetry()
    if backend == "auto":
        if hw["vendor"] == "apple-mlx":
            backend = "mlx"
        elif hw["vendor"] in ("nvidia-cuda", "amd-rocm"):
            backend = "cuda"
        else:
            backend = "cpu"

    steps = 6 if quick else 20
    rows: list[BenchRow] = []

    def run_one(tid: str, desc: str, preset: str, bs: int, seq: int, conc: int = 1, comp: bool = False, notes: str = "") -> None:
        if backend == "mlx":
            tok_s, step_ms, mem = _bench_mlx_single(preset, bs, seq, steps=steps, compiled=comp, concurrency=conc)
        else:
            tok_s, step_ms, mem = _bench_torch_single(preset, bs, seq, device=backend, steps=steps, compiled=comp, concurrency=conc)
        rows.append(
            BenchRow(
                test_id=tid,
                description=desc,
                backend=backend,
                model_preset=preset,
                batch_size=bs,
                seq_len=seq,
                concurrency=conc,
                compiled=comp,
                tokens_per_sec=round(tok_s, 1),
                step_ms=round(step_ms, 2),
                peak_mem_gib=round(mem, 3),
                cost_per_1b_tokens_usd=_cost_per_1b(tok_s, hourly_rate),
                notes=notes,
            )
        )
        print(f"  [{tid}] {desc}: {tok_s:,.1f} tok/s | {step_ms:.1f} ms/step | {mem:.2f} GiB", flush=True)

    # B01, B02, B03: 10M, 30M, 125M single-job scaling
    run_one("B01", "10M baseline single job", "10m", bs=32, seq=256)
    run_one("B02", "30M scaling single job", "30m", bs=16, seq=256)
    run_one("B03", "125M larger model single job", "125m", bs=8, seq=256)

    # B04: 10M batch-size sweep
    for bs in ([16, 32, 64] if quick else [8, 16, 32, 64, 128]):
        run_one(f"B04-bs{bs}", f"10M batch-size sweep (bs={bs})", "10m", bs=bs, seq=256)

    # B05: Concurrent independent 10M models
    for conc in ([2, 4] if quick else [2, 4, 8, 10]):
        run_one(f"B05-x{conc}", f"{conc} concurrent 10M models", "10m", bs=16, seq=256, conc=conc)

    # B06: Compiled vs. standard eager training
    run_one("B06-eager", "10M eager training", "10m", bs=32, seq=256, comp=False)
    run_one("B06-compiled", "10M compiled training", "10m", bs=32, seq=256, comp=True)

    # B07: Vectorized independent models (horizontal fusion)
    if backend == "mlx":
        tok_s, step_ms, mem = _bench_mlx_vectorized_ensemble(k_models=4, batch_size=16, seq_len=128, steps=steps)
        rows.append(
            BenchRow(
                test_id="B07",
                description="Vectorized 4x independent FFN blocks (horizontal fusion)",
                backend=backend,
                model_preset="10m-ffn-x4",
                batch_size=16,
                seq_len=128,
                concurrency=4,
                compiled=False,
                tokens_per_sec=round(tok_s, 1),
                step_ms=round(step_ms, 2),
                peak_mem_gib=round(mem, 3),
                cost_per_1b_tokens_usd=_cost_per_1b(tok_s, hourly_rate),
                notes="Batched K-model matmul horizontal fusion",
            )
        )
        print(f"  [B07] Vectorized 4x horizontal fusion: {tok_s:,.1f} tok/s | {step_ms:.1f} ms/step | {mem:.2f} GiB", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "hardware": hw,
        "backend": backend,
        "hourly_rate_usd": hourly_rate,
        "results": [r.to_dict() for r in rows],
    }
    (out_dir / "gpu_bench_results.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "LEADERBOARD.md").write_text(render_leaderboard_markdown(report))
    return report


def render_leaderboard_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    lines = [
        f"# `twl-gpu-bench` Qualification Leaderboard — {hw['device_name']}",
        "",
        f"- **Backend:** `{report['backend']}` | **Vendor:** `{hw['vendor']}` | **Hourly Rate:** `${report['hourly_rate_usd']:.2f}/hr`",
        f"- **Profiler:** `{hw['profiler_hint']}`",
        "",
        "| Test | Description | Model | BS×Seq×Conc | Compiled | Throughput (tok/s) | Step (ms) | Peak Mem (GiB) | $/1B Tokens |",
        "| ---- | ----------- | ----- | ----------- | -------- | ------------------ | --------- | -------------- | ----------- |",
    ]
    for r in report["results"]:
        cost_str = f"${r['cost_per_1b_tokens_usd']:.2f}" if r["cost_per_1b_tokens_usd"] is not None else "—"
        lines.append(
            f"| `{r['test_id']}` | {r['description']} | `{r['model_preset']}` | "
            f"{r['batch_size']}×{r['seq_len']}×{r['concurrency']} | {r['compiled']} | "
            f"**{r['tokens_per_sec']:,.1f}** | {r['step_ms']:.1f} | {r['peak_mem_gib']:.2f} | {cost_str} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="twl-gpu-bench", description="Tensor World Lab GPU Qualification Suite (B01-B07)")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "cuda", "cpu"])
    parser.add_argument("--hourly-rate", type=float, default=0.0, help="Cloud GPU hourly rate in USD for $/1B calculation")
    parser.add_argument("--full", action="store_true", help="Run full sweep (bs 8..128, concurrency 2..10, 20 steps)")
    parser.add_argument("--out-dir", default="runs/gpu_bench")
    args = parser.parse_args(argv)

    run_gpu_benchmark_suite(
        hourly_rate=args.hourly_rate,
        backend=args.backend,
        quick=not args.full,
        out_dir=Path(args.out_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
