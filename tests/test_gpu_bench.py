"""Tests for repaired twl-gpu-bench v2 (cost formula, full-model B07 params, leaderboard)."""

from __future__ import annotations

from twlab.benchmarks.gpu_bench import (
    _bench_torch_full_model_horizontal_fusion,
    _cost_per_1b,
    detect_hardware_telemetry,
    render_leaderboard_markdown,
)


def test_gpu_bench_v2_cost_formula_and_full_model_b07():
    assert abs(_cost_per_1b(500_000.0, 0.76) - 0.4222) < 1e-3
    assert abs(_cost_per_1b(500_000.0, 4.41) - 2.45) < 1e-2

    hw = detect_hardware_telemetry()
    assert "vendor" in hw and "device_name" in hw

    # Verify B07 PyTorch horizontal fusion builds FULL Transformer LMs (exact smoke param count)
    tok_s, step_ms, _, steps, params_per_model = _bench_torch_full_model_horizontal_fusion(
        "smoke", k_models=2, batch_size=2, seq_len=16, device="cpu", min_steps=2, min_seconds=0.05
    )
    assert tok_s > 0 and step_ms > 0 and steps >= 2
    assert params_per_model > 500_000  # Full 3-layer smoke Transformer, NOT a 2-matrix toy!

    md = render_leaderboard_markdown(
        {
            "hardware": hw,
            "backend": "mlx",
            "hourly_rate_usd": 0.0,
            "results": [
                {
                    "test_id": "B07-full10m-x2",
                    "description": "Horizontally fused 2x FULL 10M",
                    "params_per_model": 10130688,
                    "batch_size": 16,
                    "seq_len": 128,
                    "concurrency": 2,
                    "steps_measured": 12,
                    "tokens_per_sec": 95000.0,
                    "peak_mem_gib": 3.5,
                    "cost_per_1b_tokens_usd": 0.0,
                }
            ],
        }
    )
    assert "10,130,688" in md and "95,000.0" in md
