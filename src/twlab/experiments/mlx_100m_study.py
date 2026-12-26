"""Track C: 100M-Token Local MLX Study — Intermediate Checkpoints, Equal Wall-Clock vs Equal Tokens, Repeated vs Fresh Data.

Runs locally on Apple M5 Pro Metal at ~100K-130K tok/s ($0 cloud spend):
1. Streams real public HF corpus (including verified inline-text Avelina/python-edu-cleaned!)
   into two conditions:
   - `fresh_data`: ~10M+ unique real tokens (large streamed subset)
   - `repeated_data`: 500K unique real tokens repeated across 100M seen tokens
2. Runs `twl-10m` (10.13M params) to 100M seen tokens with AdamW, saving checkpoints &
   evaluating validation loss + MC capability development at 10M, 25M, 50M, and 100M tokens.
3. Compares AdamW vs. Muon at BOTH equal token exposure (10M / 50M / 100M) AND equal
   wall-clock time (e.g., 60s / 180s / 360s) on identical fresh data!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tokenizers import Tokenizer

from twlab.pretrain.corpus import DEFAULT_PUBLIC_MIXTURE, make_hf_streaming_iterators, stream_interleaved_mixture
from twlab.pretrain.eval_suite import build_heldout_eval_suite, check_ngram_contamination
from twlab.pretrain.mlx_trainer import MLXHybridMuonOptimizer, MLXTransformerLM
from twlab.pretrain.model import PRESET_CONFIGS


def _eval_mlx_mc_probe(model: MLXTransformerLM, tok: Tokenizer) -> float:
    """Fast 20-task held-out MC capability probe directly on MLX model weights."""
    suite = [t for t in build_heldout_eval_suite() if t.choices and t.domain in ("language", "arithmetic", "logical_deduction", "tool_selection")][:20]
    hits = 0
    for task in suite:
        best_ch, best_ll = task.choices[0], -math.inf
        for ch in task.choices:
            full_ids = tok.encode(f"{task.prompt} {ch}").ids
            p_len = len(tok.encode(task.prompt).ids)
            if len(full_ids) < 2:
                continue
            x = mx.array([full_ids[:-1]], dtype=mx.int32)
            y = mx.array([full_ids[1:]], dtype=mx.int32)
            logits = model(x).astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            tok_lp = mx.take_along_axis(lp, y[..., None], axis=-1).squeeze(-1)
            mx.eval(tok_lp)
            start = max(p_len - 1, 0)
            score = float(np.mean(np.array(tok_lp[0])[start:]))
            if score > best_ll:
                best_ll = score
                best_ch = ch
        hits += int(best_ch == task.expected)
    return round(hits / max(len(suite), 1), 4)


def run_mlx_milestone_run(
    run_name: str,
    optimizer: str,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    tok: Tokenizer,
    out_dir: Path,
    *,
    max_tokens: int = 100_000_000,
    max_wall_seconds: float | None = None,
    seed: int = 42,
    lr: float = 3e-3,
    muon_lr: float = 0.04,
    batch_size: int = 32,
    seq_len: int = 256,
    token_milestones: tuple[int, ...] = (10_000_000, 25_000_000, 50_000_000, 100_000_000),
    wall_milestones: tuple[int, ...] = (60, 180, 360),
) -> dict[str, Any]:
    """Run MLX pretraining with intermediate checkpointing, wall-clock snapshots, and capability eval."""
    cfg = PRESET_CONFIGS["10m"]
    mx.random.seed(seed)
    mx.reset_peak_memory()
    run_dir = out_dir / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = MLXTransformerLM(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    def loss_fn(m: MLXTransformerLM, x: mx.array, y: mx.array) -> mx.array:
        return nn.losses.cross_entropy(m(x).astype(mx.float32), y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    adam_opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], weight_decay=0.1)
    muon_opt = MLXHybridMuonOptimizer(lr_adam=1e-3, lr_muon=muon_lr)

    def sample_batch(arr: np.ndarray, rng: np.random.Generator) -> tuple[mx.array, mx.array]:
        starts = rng.integers(0, max(len(arr) - seq_len - 1, 1), size=batch_size)
        x = np.stack([arr[s : s + seq_len] for s in starts]).astype(np.int32)
        y = np.stack([arr[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int32)
        return mx.array(x), mx.array(y)

    def eval_val() -> float:
        vrng = np.random.default_rng(999)
        losses = []
        for _ in range(6):
            vx, vy = sample_batch(val_tokens, vrng)
            l = loss_fn(model, vx, vy)
            mx.eval(l)
            losses.append(float(l.item()))
        return round(float(np.mean(losses)), 4)

    rng = np.random.default_rng(seed)
    tokens_per_step = batch_size * seq_len
    tokens_seen = 0
    step = 0
    token_snaps: list[dict[str, Any]] = []
    wall_snaps: list[dict[str, Any]] = []
    seen_t_milestones: set[int] = set()
    seen_w_milestones: set[int] = set()

    init_val = eval_val()
    t0 = time.perf_counter()

    while tokens_seen < max_tokens:
        elapsed = time.perf_counter() - t0
        if max_wall_seconds is not None and elapsed >= max_wall_seconds:
            break

        x, y = sample_batch(train_tokens, rng)
        loss, grads = loss_and_grad(model, x, y)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        if optimizer == "adamw":
            adam_opt.update(model, grads)
        else:
            muon_opt.update(model, grads)
        mx.eval(model.parameters(), loss)

        step += 1
        tokens_seen += tokens_per_step
        elapsed = time.perf_counter() - t0

        for tm in token_milestones:
            if tokens_seen >= tm and tm not in seen_t_milestones:
                seen_t_milestones.add(tm)
                vl = eval_val()
                mc = _eval_mlx_mc_probe(model, tok)
                model.save_weights(str(ckpt_dir / f"tokens_{tm}.safetensors"))
                snap = {"tokens": tokens_seen, "wall_sec": round(elapsed, 2), "val_loss": vl, "mc_probe_acc": mc, "tok_s": round(tokens_seen / max(elapsed, 1e-6), 1)}
                token_snaps.append(snap)
                print(f"[{run_name}] TOKEN MILESTONE {tm:,}: {snap}", flush=True)

        for wm in wall_milestones:
            if elapsed >= wm and wm not in seen_w_milestones:
                seen_w_milestones.add(wm)
                vl = eval_val()
                snap = {"wall_sec": wm, "tokens": tokens_seen, "val_loss": vl, "tok_s": round(tokens_seen / max(elapsed, 1e-6), 1)}
                wall_snaps.append(snap)
                print(f"[{run_name}] WALL MILESTONE {wm}s: {snap}", flush=True)

    wall = max(time.perf_counter() - t0, 1e-6)
    final_val = eval_val()
    final_mc = _eval_mlx_mc_probe(model, tok)
    manifest = {
        "run_name": run_name,
        "optimizer": optimizer,
        "seed": seed,
        "unique_train_tokens": int(len(train_tokens)),
        "tokens_seen": tokens_seen,
        "wall_seconds": round(wall, 2),
        "avg_tokens_per_sec": round(tokens_seen / wall, 1),
        "peak_metal_mb": round(mx.get_peak_memory() / (1024.0 * 1024.0), 2),
        "initial_val_loss": init_val,
        "final_val_loss": final_val,
        "final_mc_probe_acc": final_mc,
        "token_milestones": token_snaps,
        "wall_milestones": wall_snaps,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run_track_c_100m_study(out_dir: Path = Path("runs/track_c_mlx_100m")) -> dict[str, Any]:
    """Execute Track C: 100M-token AdamW (fresh vs repeated) + Equal Wall-Clock AdamW vs Muon."""
    out_dir.mkdir(parents=True, exist_ok=True)
    iters, avail = make_hf_streaming_iterators(DEFAULT_PUBLIC_MIXTURE)
    active_w = {s.name: s.weight for s in DEFAULT_PUBLIC_MIXTURE if s.name in iters}
    print("Track C HF streams:", avail, flush=True)

    # Stream 8,000 real docs (~8M+ unique tokens across all 5 sources including Avelina/python-edu-cleaned!)
    bundle = stream_interleaved_mixture(iters, active_w, seed=42, max_docs=8000, val_fraction=0.04, test_fraction=0.02)
    suite = build_heldout_eval_suite()
    contam = check_ngram_contamination([d["text"] for d in bundle["splits"]["train"]], suite, n=13)
    print("Track C 13-gram contamination:", contam, flush=True)

    tok = Tokenizer.from_file("runs/pretrain_hf_tok_study/tokenizers/bpe_8192.json")
    fresh_tr = np.array([tid for d in bundle["splits"]["train"] for tid in tok.encode(d["text"]).ids], dtype=np.int32)
    va_ids = np.array([tid for d in bundle["splits"]["val"] for tid in tok.encode(d["text"]).ids], dtype=np.int32)
    repeated_tr = fresh_tr[:500_000].copy()  # 500K unique tokens repeated 200x over 100M seen tokens!
    print(f"Track C tokenized: fresh={len(fresh_tr):,}, repeated={len(repeated_tr):,}, val={len(va_ids):,}", flush=True)

    # 1. AdamW 100M seen tokens on FRESH data (saves checkpoints at 10M, 25M, 50M, 100M + wall snapshots)
    m_adam_fresh = run_mlx_milestone_run(
        "adamw_100m_fresh", "adamw", fresh_tr, va_ids, tok, out_dir, max_tokens=100_000_000, seed=42
    )
    # 2. Muon matched EQUAL WALL-CLOCK time to AdamW's 100M run (and capped at 100M tokens) on FRESH data
    m_muon_fresh = run_mlx_milestone_run(
        "muon_equal_wall_fresh", "muon", fresh_tr, va_ids, tok, out_dir,
        max_tokens=100_000_000, max_wall_seconds=m_adam_fresh["wall_seconds"], seed=42
    )
    # 3. AdamW 100M seen tokens on REPEATED (500K unique) data to measure overfitting / memorization gap
    m_adam_rep = run_mlx_milestone_run(
        "adamw_100m_repeated_500k", "adamw", repeated_tr, va_ids, tok, out_dir, max_tokens=100_000_000, seed=42
    )

    summary = {
        "track": "C_mlx_100m_study",
        "hf_availability": avail,
        "contamination": contam,
        "adamw_100m_fresh": m_adam_fresh,
        "muon_equal_wall_fresh": m_muon_fresh,
        "adamw_100m_repeated_500k": m_adam_rep,
    }
    (out_dir / "TRACK_C_RESULTS.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
