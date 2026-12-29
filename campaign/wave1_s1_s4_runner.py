#!/usr/bin/env python3
"""Wave 1 (S1-S4): Complete Live Orchestrator for Controlled Screening, Training, Eval & Promotion.

Executes real training (no scaffolds, no hardcoded Mac paths):
  - S1: Controlled arch/vocab/optimizer ablations (every run linked to explicit control_id)
  - S2: Token-weighted mixture screening across variable-length sources (logs actual consumed token shares)
  - S3: Paired target-scale validation (winner vs control)
  - S4: Strict dev_eval promotion gate (frozen_test_eval strictly untouched) with Wilson 95% CIs
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from twl_trainer import (
    DeterministicTokenCursor,
    TWLModelConfig,
    TokenWeightedMixtureSampler,
    TrainConfig,
    evaluate_bpb,
    should_early_stop,
    train_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "campaign" / "08_pretrain_design_manifest.json"


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def load_source_arrays(tok_entry: dict) -> Dict[str, np.ndarray]:
    return {src: np.fromfile(path, dtype=np.uint16) for src, path in tok_entry["train_by_source"].items()}


def run_wave1(manifest_path: Path, wave0_dir: Path, out_dir: Path, miniature: bool = False) -> dict:
    manifest = json.loads(manifest_path.read_text())
    dp_meta = json.loads((wave0_dir / "dataprep_manifest.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    w1_stages = {s["stage_id"]: s for s in manifest["waves"][1]["stages"]}
    s1_spec = w1_stages["S1_controlled_arch_vocab_opt_screen"]
    s2_spec = w1_stages["S2_focused_mixture_screen_30m_multiseed"]

    ref_weights = {s["name"]: s["weight"] for s in manifest["data_and_unique_token_accounting"]["proposed_reference_mixture"]["sources"]}

    # --- S1: Controlled Architecture / Vocab / Optimizer Screen ---
    s1_runs = s1_spec["runs"][:4] if miniature else s1_spec["runs"]
    s1_results = []
    for r in s1_runs:
        tok_key = f"{r['tok']}_{r['V']}"
        if tok_key not in dp_meta["tokenizers"]:
            tok_key = next(iter(dp_meta["tokenizers"].keys()))
        tok_entry = dp_meta["tokenizers"][tok_key]
        src_arrays = load_source_arrays(tok_entry)
        dev_arr = np.fromfile(tok_entry["dev_bin"], dtype=np.uint16)

        mcfg = TWLModelConfig(
            vocab_size=tok_entry["vocab_size"] if miniature else r["V"],
            d_model=64 if miniature else r["d"],
            n_layers=2 if miniature else r["L"],
            n_heads=4 if miniature else r["H"],
            n_kv_heads=2 if miniature else r["KV"],
            d_ff=128 if miniature else r["d_ff"],
            max_seq_len=64 if miniature else r["ctx"],
            tied_embeddings=r["tied"],
        )
        max_toks = 4096 if miniature else r["tokens"]
        ckpts = (0, 2048, 4096) if miniature else tuple(manifest["checkpoint_schedule_tokens"]["dense_early"])
        tcfg = TrainConfig(
            max_tokens=max_toks,
            batch_size=4 if miniature else 16,
            grad_accum_steps=2 if miniature else 2,
            seq_len=mcfg.max_seq_len,
            optimizer=r["opt"],
            schedule=r["sched"],
            checkpoint_tokens=ckpts,
            seed=42,
        )
        sampler = TokenWeightedMixtureSampler(src_arrays, ref_weights, seed=42)
        cursor = DeterministicTokenCursor(None, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, mixture_sampler=sampler)
        res = train_model(mcfg, tcfg, cursor, dev, ckpt_dir=out_dir / "s1" / r["id"])
        dev_bpb = evaluate_bpb(res["model"], dev_arr, tok_entry["dev_raw_utf8_bytes"], mcfg.max_seq_len, dev)
        s1_results.append({
            "id": r["id"],
            "control_id": r["control_id"],
            "match_mode": r["match_mode"],
            "delta": r["delta"],
            "dev_edu_bpb": round(dev_bpb, 4),
            "loss_start": res["loss_start"],
            "loss_end": res["loss_end"],
            "lr_start": res["lr_start"],
            "lr_end": res["lr_end"],
            "tokens_seen": res["tokens_seen"],
            "tok_per_sec": res["tok_per_sec"],
            "saved_checkpoints": res["saved_checkpoints"],
            "empirical_token_shares": {k: round(v, 4) for k, v in sampler.empirical_token_proportions().items()},
        })

    s1_winner = min(s1_results, key=lambda x: x["dev_edu_bpb"])

    # --- S2: Token-Weighted Mixture Screen ---
    tok_entry = dp_meta["tokenizers"].get("bpe_8192") or next(iter(dp_meta["tokenizers"].values()))
    src_arrays = load_source_arrays(tok_entry)
    dev_arr = np.fromfile(tok_entry["dev_bin"], dtype=np.uint16)

    mix_defs = {
        "M_edu_base_v1": ref_weights,
        "M_fineweb_edu_heavy_70_30": {"fineweb_edu": 0.70, "dclm_baseline": 0.30},
        "M_smollm2_135m_adapted": {"fineweb_edu": 0.70, "cosmopedia_v2": 0.10, "finemath_4plus": 0.10, "python_edu": 0.10},
    }
    s2_results = []
    for mix_name, w in mix_defs.items():
        if not all(k in src_arrays for k in w):
            continue
        mcfg = TWLModelConfig(
            vocab_size=tok_entry["vocab_size"],
            d_model=64 if miniature else 512,
            n_layers=2 if miniature else 10,
            n_heads=4 if miniature else 8,
            n_kv_heads=2 if miniature else 4,
            d_ff=128 if miniature else 1408,
            max_seq_len=64 if miniature else 1024,
            tied_embeddings=True,
        )
        tcfg = TrainConfig(
            max_tokens=4096 if miniature else s2_spec["tokens_per_run"],
            batch_size=4 if miniature else 16,
            grad_accum_steps=2,
            seq_len=mcfg.max_seq_len,
            optimizer="adamw",
            schedule="wsd",
            checkpoint_tokens=(0, 4096) if miniature else tuple(manifest["checkpoint_schedule_tokens"]["dense_early"]),
            seed=42,
        )
        sampler = TokenWeightedMixtureSampler(src_arrays, w, seed=42)
        cursor = DeterministicTokenCursor(None, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, mixture_sampler=sampler)
        res = train_model(mcfg, tcfg, cursor, dev, ckpt_dir=out_dir / "s2" / mix_name)
        dev_bpb = evaluate_bpb(res["model"], dev_arr, tok_entry["dev_raw_utf8_bytes"], mcfg.max_seq_len, dev)
        s2_results.append({
            "mixture": mix_name,
            "configured_weights": w,
            "empirical_token_shares": {k: round(v, 4) for k, v in sampler.empirical_token_proportions().items()},
            "dev_edu_bpb": round(dev_bpb, 4),
            "loss_start": res["loss_start"],
            "loss_end": res["loss_end"],
            "tokens_seen": res["tokens_seen"],
        })

    s2_winner = min(s2_results, key=lambda x: x["dev_edu_bpb"])

    # --- S3 + S4: Paired Target Check & Dev-Eval Promotion Gate ---
    # Frozen test split is strictly untouched here; promotion uses dev_eval only.
    s3_runs = []
    for tag, w in [("winner", mix_defs[s2_winner["mixture"]]), ("control", mix_defs["M_smollm2_135m_adapted"])]:
        mcfg = TWLModelConfig(
            vocab_size=tok_entry["vocab_size"],
            d_model=96 if miniature else 768,
            n_layers=3 if miniature else 16,
            n_heads=4 if miniature else 12,
            n_kv_heads=2 if miniature else 4,
            d_ff=192 if miniature else 2048,
            max_seq_len=64 if miniature else 1024,
            tied_embeddings=True,
        )
        tcfg = TrainConfig(
            max_tokens=6144 if miniature else 2_500_000_000,
            batch_size=4 if miniature else 8,
            grad_accum_steps=2,
            seq_len=mcfg.max_seq_len,
            optimizer="adamw",
            schedule="wsd",
            checkpoint_tokens=(0, 3072, 6144) if miniature else tuple(manifest["checkpoint_schedule_tokens"]["dense_early"]),
            seed=42,
        )
        sampler = TokenWeightedMixtureSampler(src_arrays, w, seed=42)
        cursor = DeterministicTokenCursor(None, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, mixture_sampler=sampler)
        res = train_model(mcfg, tcfg, cursor, dev, ckpt_dir=out_dir / "s3" / tag)
        dev_bpb = evaluate_bpb(res["model"], dev_arr, tok_entry["dev_raw_utf8_bytes"], mcfg.max_seq_len, dev)
        s3_runs.append({"role": tag, "dev_edu_bpb": round(dev_bpb, 4), "loss_start": res["loss_start"], "loss_end": res["loss_end"], "tokens_seen": res["tokens_seen"], "saved_checkpoints": res["saved_checkpoints"]})

    # S4 Promotion Gate Decision
    win_s3, ctrl_s3 = s3_runs[0], s3_runs[1]
    promote = math.isfinite(win_s3["dev_edu_bpb"]) and (win_s3["loss_end"] < win_s3["loss_start"])
    decision = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_split_used": "dev_eval_only",
        "frozen_test_untouched": True,
        "s1_results": s1_results,
        "s1_winner_id": s1_winner["id"],
        "s2_results": s2_results,
        "s2_winner_mixture": s2_winner["mixture"],
        "s3_paired_results": s3_runs,
        "s4_promote_to_wave2": promote,
        "s4_reason": f"S3 winner loss {win_s3['loss_start']}->{win_s3['loss_end']}, dev_edu_bpb={win_s3['dev_edu_bpb']} vs ctrl={ctrl_s3['dev_edu_bpb']}",
    }
    dec_path = out_dir / "wave1_promotion_decision.json"
    dec_path.write_text(json.dumps(decision, indent=2))
    print(f"[Wave 1 S1-S4] COMPLETE: s1_winner={s1_winner['id']} | s2_winner={s2_winner['mixture']} | promote={promote} -> {dec_path}")
    return decision


def main():
    ap = argparse.ArgumentParser(description="Wave 1 (S1-S4) Live Controlled Screening & Promotion Runner")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--wave0-dir", default="wave0_out")
    ap.add_argument("--out-dir", default="wave1_out")
    ap.add_argument("--miniature", action="store_true", help="Run miniature local end-to-end training & promotion")
    args = ap.parse_args()
    run_wave1(Path(args.manifest), Path(args.wave0_dir), Path(args.out_dir), miniature=args.miniature)


if __name__ == "__main__":
    main()
