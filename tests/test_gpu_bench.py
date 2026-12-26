"""Tests for twl-gpu-bench hardware detection, cost accounting, and leaderboard rendering."""

from __future__ import annotations

from twlab.benchmarks.gpu_bench import (
    _cost_per_1b,
    detect_hardware_telemetry,
    render_leaderboard_markdown,
)


def test_gpu_bench_cost_formula_and_leaderboard():
    # At 500,000 tok/s, 1B tokens takes 2,000s = 0.5556 hr
    # RTX 4000 Ada ($0.76/hr) -> $0.4222 / 1B tokens
    assert abs(_cost_per_1b(500_000.0, 0.76) - 0.4222) < 1e-3
    assert abs(_cost_per_1b(500_000.0, 4.41) - 2.45) < 1e-2

    hw = detect_hardware_telemetry()
    assert "vendor" in hw and "device_name" in hw

    md = render_leaderboard_markdown(
        {
            "hardware": hw,
            "backend": "mlx",
            "hourly_rate_usd": 0.0,
            "results": [
                {
                    "test_id": "B01",
                    "description": "10M baseline",
                    "model_preset": "10m",
                    "batch_size": 32,
                    "seq_len": 256,
                    "concurrency": 1,
                    "compiled": False,
                    "tokens_per_sec": 128000.0,
                    "step_ms": 64.0,
                    "peak_mem_gib": 2.21,
                    "cost_per_1b_tokens_usd": 0.0,
                }
            ],
        }
    )
    assert "B01" in md and "128,000.0" in md
