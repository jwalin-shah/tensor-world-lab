"""Interactive Checkpoint Playground & Internal Representation Evolution Inspector.

Loads any saved MLX `TWLTransformerLM` `.safetensors` checkpoint and measures:
1. Full 9-domain capability scores across all 180 held-out tasks (with 95% Wilson CIs & ECE)
   — replacing the 20-question slice audited at commit 12fb0f1.
2. Layer-by-layer internal representation diagnostics (effective rank per Transformer block).
3. Interactive / scripted text generation for direct qualitative inspection.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from twlab.core.metrics import wilson_ci
from twlab.eval.grader import compute_ece
from twlab.pretrain.eval_suite import EvalTask, build_heldout_eval_suite, eval_suite_version
from twlab.pretrain.mlx_trainer import MLXTransformerLM
from twlab.pretrain.model import PRESET_CONFIGS, TransformerConfig


def load_mlx_checkpoint(ckpt_path: Path, preset: str = "10m", bf16: bool = True) -> MLXTransformerLM:
    cfg: TransformerConfig = PRESET_CONFIGS[preset]
    model = MLXTransformerLM(cfg)
    if bf16:
        model.set_dtype(mx.bfloat16)
    model.load_weights(str(ckpt_path))
    mx.eval(model.parameters())
    return model


def generate_from_mlx_checkpoint(
    model: MLXTransformerLM, tok: Tokenizer, prompt: str, max_new_tokens: int = 40, temperature: float = 0.0
) -> str:
    """Greedy (temperature=0) or sampled generation from an MLX checkpoint."""
    ids = list(tok.encode(prompt).ids)
    if not ids:
        ids = [0]
    for _ in range(max_new_tokens):
        ctx = ids[-model.cfg.max_seq_len :]
        x = mx.array([ctx], dtype=mx.int32)
        logits = model(x).astype(mx.float32)[0, -1]
        if temperature <= 0.0:
            nxt = int(mx.argmax(logits).item())
        else:
            probs = mx.softmax(logits / temperature)
            nxt = int(mx.random.categorical(mx.log(probs + 1e-8)).item())
        ids.append(nxt)
    return tok.decode(ids)


def evaluate_mlx_full_180_suite(
    model: MLXTransformerLM, tok: Tokenizer, suite: list[EvalTask] | None = None
) -> dict[str, Any]:
    """Evaluate an MLX checkpoint across ALL 180 held-out tasks (all 9 domains) with 95% CIs & ECE."""
    suite = suite or build_heldout_eval_suite()
    by_domain: dict[str, list[int]] = {}
    by_regime: dict[str, list[int]] = {}
    hits: list[int] = []
    probs: list[float] = []
    labels: list[int] = []

    for task in suite:
        if not task.choices:
            continue
        lls: list[float] = []
        for ch in task.choices:
            full_ids = tok.encode(f"{task.prompt} {ch}").ids
            p_len = len(tok.encode(task.prompt).ids)
            if len(full_ids) < 2:
                lls.append(-1e9)
                continue
            x = mx.array([full_ids[:-1]], dtype=mx.int32)
            y = mx.array([full_ids[1:]], dtype=mx.int32)
            logits = model(x).astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            tok_lp = mx.take_along_axis(lp, y[..., None], axis=-1).squeeze(-1)
            mx.eval(tok_lp)
            start = max(p_len - 1, 0)
            lls.append(float(np.mean(np.array(tok_lp[0])[start:])))

        max_ll = max(lls)
        exps = [math.exp(v - max_ll) for v in lls]
        norm = sum(exps)
        best_i = int(max(range(len(lls)), key=lambda i: lls[i]))
        conf = exps[best_i] / max(norm, 1e-12)
        ok = int(task.choices[best_i] == task.expected)
        hits.append(ok)
        probs.append(conf)
        labels.append(ok)
        by_domain.setdefault(task.domain, []).append(ok)
        by_regime.setdefault(task.regime, []).append(ok)

    def _bucket(vals: list[int]) -> dict[str, Any]:
        lo, hi = wilson_ci(sum(vals), len(vals))
        return {"acc": round(sum(vals) / max(len(vals), 1), 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(vals)}

    overall = _bucket(hits)
    return {
        "suite_version": eval_suite_version(suite),
        "overall_acc": overall["acc"],
        "overall_ci95": overall["ci95"],
        "ece": round(compute_ece(probs, labels), 4),
        "total_tasks": overall["n"],
        "by_regime": {k: _bucket(v) for k, v in sorted(by_regime.items())},
        "by_domain": {k: _bucket(v) for k, v in sorted(by_domain.items())},
    }


def analyze_layer_representations(
    model: MLXTransformerLM, tok: Tokenizer, probe_texts: list[str]
) -> dict[str, Any]:
    """Measure per-layer effective rank of hidden states across probe prompts."""
    all_ids = [tok.encode(t).ids[:64] for t in probe_texts]
    min_len = max(min(len(x) for x in all_ids), 4)
    batch = mx.array([x[:min_len] for x in all_ids], dtype=mx.int32)

    h = model.tok_emb(batch)
    layer_ranks: dict[str, float] = {}

    def _eff_rank(arr: mx.array) -> float:
        mat = np.array(arr.astype(mx.float32)).reshape(-1, arr.shape[-1])
        mat = mat - mat.mean(axis=0, keepdims=True)
        s = np.linalg.svd(mat, compute_uv=False)
        p = (s**2) / max(float(np.sum(s**2)), 1e-12)
        p = p[p > 1e-12]
        return round(float(np.exp(-np.sum(p * np.log(p)))), 2)

    mx.eval(h)
    layer_ranks["emb"] = _eff_rank(h)
    for idx, blk in enumerate(model.blocks):
        h = blk(h)
        mx.eval(h)
        layer_ranks[f"layer_{idx}"] = _eff_rank(h)
    h = model.final_norm(h)
    mx.eval(h)
    layer_ranks["final_norm"] = _eff_rank(h)
    return layer_ranks


def inspect_checkpoint_trajectory(
    ckpt_dir: Path, tok_path: Path, preset: str = "10m"
) -> list[dict[str, Any]]:
    """Run full 180-task eval + layer representation evolution + sample generations across all checkpoints."""
    tok = Tokenizer.from_file(str(tok_path))
    suite = build_heldout_eval_suite()
    probe_texts = [
        "The researchers in the laboratory are testing a new hypothesis.",
        "def sum_even(xs): return sum(x for x in xs if x % 2 == 0)",
        "Compute: 12 + 34 = 46. Compute: 47 + 38 = 85.",
        "All A are B. All B are C. Therefore all A are C.",
    ]

    ckpts = sorted(ckpt_dir.glob("tokens_*.safetensors"), key=lambda p: int(p.stem.split("_")[1]))
    report: list[dict[str, Any]] = []
    for ckpt in ckpts:
        tok_count = int(ckpt.stem.split("_")[1])
        model = load_mlx_checkpoint(ckpt, preset=preset)
        ev = evaluate_mlx_full_180_suite(model, tok, suite)
        ranks = analyze_layer_representations(model, tok, probe_texts)
        gen_story = generate_from_mlx_checkpoint(model, tok, "The theorem states that", max_new_tokens=24)
        gen_code = generate_from_mlx_checkpoint(model, tok, "def compute_sum(n):", max_new_tokens=24)
        report.append(
            {
                "checkpoint": ckpt.name,
                "tokens": tok_count,
                "overall_acc": ev["overall_acc"],
                "overall_ci95": ev["overall_ci95"],
                "ece": ev["ece"],
                "by_regime": {k: v["acc"] for k, v in ev["by_regime"].items()},
                "by_domain": {k: v["acc"] for k, v in ev["by_domain"].items()},
                "layer_effective_ranks": ranks,
                "samples": {"prose": gen_story[:140], "code": gen_code[:140]},
            }
        )
    return report
