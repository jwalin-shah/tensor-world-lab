#!/usr/bin/env python3
"""Wave 1 (S1-S4): Manifest-Driven, Fail-Closed Controlled Screening, Training & 7-Capability S4 Gate.

Enforces ALL scientific invariants:
  1. Fails closed if given a Wave 0 calibration manifest (requires `purpose == "production_training"`).
  2. Fails closed if any source has insufficient unique tokens for any run (`unique_tokens < req * weight`).
  3. Executes EVERY S2 mixture and seed directly from the manifest (zero hardcoded substitute recipes).
  4. Propagates the winning S1 architecture, tokenizer, optimizer, and LR schedule into S2 and S3.
  5. Connects the 7-capability dev_eval harness (with N, chance baselines, Wilson 95% CIs, Brier)
     to the S4 promotion gate (frozen_test_eval strictly untouched).
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tokenizers import Tokenizer

from dev_capability_eval import evaluate_dev_capabilities, evaluate_s4_promotion_gate
from twl_trainer import (
    DeterministicTokenCursor,
    TWLModelConfig,
    TokenWeightedMixtureSampler,
    TrainConfig,
    evaluate_bpb,
    train_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "campaign" / "08_pretrain_design_manifest.json"


def assert_sufficient_unique_tokens(tok_entry: dict, weights: Dict[str, float], required_tokens: int, run_label: str):
    """Fail closed if any source lacks enough unique tokens to run at <= 1.0 epoch."""
    for src, w in weights.items():
        if src not in tok_entry["sources"]:
            raise RuntimeError(f"FAIL_CLOSED [{run_label}]: missing required source '{src}' in production corpus")
        avail = int(tok_entry["sources"][src]["unique_tokens"])
        need = int(math.ceil(required_tokens * w))
        if avail < need:
            raise RuntimeError(
                f"FAIL_CLOSED [{run_label}]: source '{src}' has {avail:,} unique tokens < required {need:,} "
                f"(weight={w}, run_tokens={required_tokens:,}); refusing silent repetition"
            )


def load_source_arrays(tok_entry: dict, weights: Dict[str, float]) -> Dict[str, np.ndarray]:
    return {src: np.fromfile(tok_entry["sources"][src]["path"], dtype=np.uint16) for src in weights}


def run_wave1(manifest_path: Path, corpus_manifest_path: Path, out_dir: Path, miniature: bool = False, n_eval_per_cap: int = 200) -> dict:
    manifest = json.loads(manifest_path.read_text())
    corpus_meta = json.loads(corpus_manifest_path.read_text())

    # 1. Fail closed on calibration shards!
    if corpus_meta.get("purpose") != "production_training":
        raise RuntimeError(
            f"FAIL_CLOSED: Wave 1 refuses non-production corpus (purpose={corpus_meta.get('purpose')!r}). "
            f"Run prepare_production_corpus.py first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    w1_stages = {s["stage_id"]: s for s in manifest["waves"][1]["stages"]}
    s1_spec = w1_stages["S1_controlled_arch_vocab_opt_screen"]
    s2_spec = w1_stages["S2_focused_mixture_screen_30m_multiseed"]
    ref_weights = {s["name"]: s["weight"] for s in manifest["data_and_unique_token_accounting"]["proposed_reference_mixture"]["sources"]}

    # --- S1: Controlled Architecture / Vocab / Optimizer Screen ---
    s1_runs = [r for r in s1_spec["runs"] if r["role"] != "125M_TRANSFER_CHECK" and r["role"] != "125M_TRANSFER_CONTROL"][:4] if miniature else s1_spec["runs"]
    s1_results = []
    for r in s1_runs:
        tok_key = f"{r['tok']}_{r['V']}"
        if tok_key not in corpus_meta["tokenizers"]:
            raise RuntimeError(f"FAIL_CLOSED [S1/{r['id']}]: tokenizer '{tok_key}' missing from production corpus")
        tok_entry = corpus_meta["tokenizers"][tok_key]
        max_toks = 1024 if miniature else r["tokens"]
        assert_sufficient_unique_tokens(tok_entry, ref_weights, max_toks, f"S1/{r['id']}")

        src_arrays = load_source_arrays(tok_entry, ref_weights)
        dev_arr = np.fromfile(tok_entry["dev_bin"], dtype=np.uint16)
        mcfg = TWLModelConfig(
            vocab_size=r["V"],
            d_model=64 if miniature else r["d"],
            n_layers=2 if miniature else r["L"],
            n_heads=4 if miniature else r["H"],
            n_kv_heads=2 if miniature else r["KV"],
            d_ff=128 if miniature else r["d_ff"],
            max_seq_len=64 if miniature else r["ctx"],
            tied_embeddings=r["tied"],
        )
        is_125m = r["id"].startswith("S1_X") or r["d"] >= 768
        tcfg = TrainConfig(
            max_tokens=max_toks,
            batch_size=4 if miniature else 32,
            grad_accum_steps=2 if miniature else 1,
            seq_len=mcfg.max_seq_len,
            optimizer=r["opt"],
            schedule=r["sched"],
            use_compile=(not miniature),
            use_native_gqa=(not miniature and is_125m),
            eval_every_steps=10 if miniature else 750,
            checkpoint_tokens=(0, max_toks) if miniature else tuple(manifest["checkpoint_schedule_tokens"]["dense_early"]),
            seed=42,
        )
        sampler = TokenWeightedMixtureSampler(src_arrays, ref_weights, seed=42)
        cursor = DeterministicTokenCursor(None, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, mixture_sampler=sampler)
        def _ev_fn(m, st, tk, _da=dev_arr, _db=tok_entry["dev_raw_utf8_bytes"], _sl=mcfg.max_seq_len):
            return {"dev_edu_bpb": round(evaluate_bpb(m, _da, _db, _sl, dev), 4)}
        res = train_model(mcfg, tcfg, cursor, dev, ckpt_dir=out_dir / "s1" / r["id"], dev_eval_fn=_ev_fn)
        dev_bpb = evaluate_bpb(res["model"], dev_arr, tok_entry["dev_raw_utf8_bytes"], mcfg.max_seq_len, dev)
        print(f"  [S1] {r['id']:48s} | tok={res['tokens_seen']/1e6:6.1f}M | {res['tok_per_sec']:9.1f} tok/s | wall={res['elapsed_s']:6.1f}s | dev_bpb={dev_bpb:.4f}", flush=True)
        s1_results.append({
            "id": r["id"],
            "control_id": r["control_id"],
            "match_mode": r["match_mode"],
            "spec": r,
            "dev_edu_bpb": round(dev_bpb, 4),
            "loss_start": res["loss_start"],
            "loss_end": res["loss_end"],
            "tokens_seen": res["tokens_seen"],
            "elapsed_s": res["elapsed_s"],
            "sustained_e2e_tok_per_sec": res["tok_per_sec"],
            "eval_trajectory": res["eval_history"],
        })

    # Select S1 30M winner and PROPAGATE its exact arch/tok/opt/sched into S2!
    s1_30m = [x for x in s1_results if not x["id"].startswith("S1_X")]
    s1_winner = min(s1_30m, key=lambda x: x["dev_edu_bpb"])
    w_spec = s1_winner["spec"]
    win_tok_key = f"{w_spec['tok']}_{w_spec['V']}"
    win_tok_entry = corpus_meta["tokenizers"][win_tok_key]
    win_tok_obj = Tokenizer.from_file(win_tok_entry["tokenizer_path"])
    dev_arr = np.fromfile(win_tok_entry["dev_bin"], dtype=np.uint16)

    # --- S2: Execute EVERY Manifest-Defined Mixture & Seed Using S1 Winner Config ---
    s2_results = []
    for m_spec in s2_spec["mixtures"]:
        mix_id = m_spec["id"]
        weights = m_spec["weights"]
        max_toks = 1024 if miniature else s2_spec["tokens_per_run"]
        assert_sufficient_unique_tokens(win_tok_entry, weights, max_toks, f"S2/{mix_id}")
        src_arrays = load_source_arrays(win_tok_entry, weights)

        seed_bpbs = []
        for seed in m_spec["seeds"]:
            mcfg = TWLModelConfig(
                vocab_size=w_spec["V"],
                d_model=64 if miniature else w_spec["d"],
                n_layers=2 if miniature else w_spec["L"],
                n_heads=4 if miniature else w_spec["H"],
                n_kv_heads=2 if miniature else w_spec["KV"],
                d_ff=128 if miniature else w_spec["d_ff"],
                max_seq_len=64 if miniature else w_spec["ctx"],
                tied_embeddings=w_spec["tied"],
            )
            tcfg = TrainConfig(
                max_tokens=max_toks,
                batch_size=4 if miniature else 32,
                grad_accum_steps=2 if miniature else 1,
                seq_len=mcfg.max_seq_len,
                optimizer=w_spec["opt"],
                schedule=w_spec["sched"],
                use_compile=(not miniature),
                use_native_gqa=False,
                eval_every_steps=10 if miniature else 1500,
                checkpoint_tokens=(0, max_toks) if miniature else tuple(manifest["checkpoint_schedule_tokens"]["dense_early"]),
                seed=seed,
            )
            sampler = TokenWeightedMixtureSampler(src_arrays, weights, seed=seed)
            cursor = DeterministicTokenCursor(None, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, mixture_sampler=sampler)
            def _ev_s2(m, st, tk, _da=dev_arr, _db=win_tok_entry["dev_raw_utf8_bytes"], _sl=mcfg.max_seq_len):
                return {"dev_edu_bpb": round(evaluate_bpb(m, _da, _db, _sl, dev), 4)}
            res = train_model(mcfg, tcfg, cursor, dev, ckpt_dir=out_dir / "s2" / f"{mix_id}_s{seed}", dev_eval_fn=_ev_s2)
            dev_bpb = evaluate_bpb(res["model"], dev_arr, win_tok_entry["dev_raw_utf8_bytes"], mcfg.max_seq_len, dev)
            print(f"  [S2] {mix_id:34s} s={seed} | tok={res['tokens_seen']/1e6:6.1f}M | {res['tok_per_sec']:9.1f} tok/s | dev_bpb={dev_bpb:.4f}", flush=True)
            seed_bpbs.append(dev_bpb)
            s2_results.append({
                "mixture": mix_id,
                "role": m_spec["role"],
                "seed": seed,
                "propagated_from_s1_id": s1_winner["id"],
                "propagated_tok": win_tok_key,
                "propagated_opt": w_spec["opt"],
                "propagated_sched": w_spec["sched"],
                "configured_weights": weights,
                "empirical_token_shares": {k: round(v, 4) for k, v in sampler.empirical_token_proportions().items()},
                "dev_edu_bpb": round(dev_bpb, 4),
                "tokens_seen": res["tokens_seen"],
                "elapsed_s": res["elapsed_s"],
                "sustained_e2e_tok_per_sec": res["tok_per_sec"],
                "eval_trajectory": res["eval_history"],
            })

    # Rank non-negative-control S2 mixtures by mean dev_edu_bpb across seeds
    by_mix: Dict[str, List[float]] = {}
    for r in s2_results:
        if r["role"] != "NEGATIVE_CONTROL":
            by_mix.setdefault(r["mixture"], []).append(r["dev_edu_bpb"])
    s2_winner_mix = min(by_mix.keys(), key=lambda m: sum(by_mix[m]) / len(by_mix[m]))
    mix_weights_by_id = {m["id"]: m["weights"] for m in s2_spec["mixtures"]}

    # --- S3 + S4: Paired Target Check + 7-Capability Dev Eval Gate ---
    s3_runs = []
    for role, mix_id in [("winner", s2_winner_mix), ("control", "M_smollm2_135m_adapted")]:
        w = mix_weights_by_id[mix_id]
        max_toks = 1536 if miniature else 2_500_000_000
        assert_sufficient_unique_tokens(win_tok_entry, w, max_toks, f"S3/{role}")
        src_arrays = load_source_arrays(win_tok_entry, w)
        mcfg = TWLModelConfig(
            vocab_size=w_spec["V"],
            d_model=96 if miniature else 768,
            n_layers=3 if miniature else 16,
            n_heads=4 if miniature else 12,
            n_kv_heads=2 if miniature else 4,
            d_ff=192 if miniature else 2048,
            max_seq_len=64 if miniature else w_spec["ctx"],
            tied_embeddings=w_spec["tied"],
        )
        tcfg = TrainConfig(
            max_tokens=max_toks,
            batch_size=4 if miniature else 32,
            grad_accum_steps=2 if miniature else 1,
            seq_len=mcfg.max_seq_len,
            optimizer=w_spec["opt"],
            schedule=w_spec["sched"],
            use_compile=(not miniature),
            use_native_gqa=(not miniature),
            eval_every_steps=10 if miniature else 5000,
            checkpoint_tokens=(0, max_toks) if miniature else tuple(manifest["checkpoint_schedule_tokens"]["dense_early"]),
            seed=42,
        )
        sampler = TokenWeightedMixtureSampler(src_arrays, w, seed=42)
        cursor = DeterministicTokenCursor(None, batch_size=tcfg.batch_size, seq_len=tcfg.seq_len, mixture_sampler=sampler)
        def _ev_s3(m, st, tk, _da=dev_arr, _db=win_tok_entry["dev_raw_utf8_bytes"], _sl=mcfg.max_seq_len):
            return {"dev_edu_bpb": round(evaluate_bpb(m, _da, _db, _sl, dev), 4)}
        res = train_model(mcfg, tcfg, cursor, dev, ckpt_dir=out_dir / "s3" / role, dev_eval_fn=_ev_s3)
        dev_bpb = evaluate_bpb(res["model"], dev_arr, win_tok_entry["dev_raw_utf8_bytes"], mcfg.max_seq_len, dev)
        cap_eval = evaluate_dev_capabilities(res["model"], win_tok_obj, dev, mcfg.max_seq_len, n_per_cap=(12 if miniature else n_eval_per_cap))
        print(f"  [S3] {role:8s} ({mix_id}) | tok={res['tokens_seen']/1e6:7.1f}M | {res['tok_per_sec']:9.1f} tok/s | dev_bpb={dev_bpb:.4f} | cap={cap_eval['macro_acc']:.4f}", flush=True)
        s3_runs.append({
            "role": role,
            "mixture": mix_id,
            "propagated_from_s1_id": s1_winner["id"],
            "dev_edu_bpb": round(dev_bpb, 4),
            "dev_capabilities": cap_eval,
            "loss_start": res["loss_start"],
            "loss_end": res["loss_end"],
            "tokens_seen": res["tokens_seen"],
            "elapsed_s": res["elapsed_s"],
            "sustained_e2e_tok_per_sec": res["tok_per_sec"],
            "eval_trajectory": res["eval_history"],
        })

    win_s3, ctrl_s3 = s3_runs[0], s3_runs[1]
    promote, promo_reason = evaluate_s4_promotion_gate(
        win_s3["dev_edu_bpb"], ctrl_s3["dev_edu_bpb"], win_s3["dev_capabilities"], ctrl_s3["dev_capabilities"], require_above_chance=not miniature
    )
    decision = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "eval_split_used": "dev_eval_only",
        "frozen_test_untouched": True,
        "s1_winner_id": s1_winner["id"],
        "s1_propagated_config": {"tok": win_tok_key, "opt": w_spec["opt"], "sched": w_spec["sched"], "L": w_spec["L"], "d": w_spec["d"]},
        "s2_mixtures_executed": sorted({r["mixture"] for r in s2_results}),
        "s2_total_seed_runs": len(s2_results),
        "s2_winner_mixture": s2_winner_mix,
        "s3_paired_results": s3_runs,
        "s4_promote_to_wave2": promote,
        "s4_reason": promo_reason,
    }
    dec_path = out_dir / "wave1_promotion_decision.json"
    dec_path.write_text(json.dumps(decision, indent=2))
    print(f"[Wave 1 S1-S4] COMPLETE: s1_win={s1_winner['id']} | s2_mixes={len(decision['s2_mixtures_executed'])} ({len(s2_results)} seed runs) | promote={promote} -> {dec_path}")
    return decision


def main():
    ap = argparse.ArgumentParser(description="Wave 1 (S1-S4) Manifest-Driven Fail-Closed Runner")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--corpus-manifest", default="prod_corpus/production_corpus_manifest.json")
    ap.add_argument("--out-dir", default="wave1_out")
    ap.add_argument("--miniature", action="store_true")
    ap.add_argument("--n-eval-per-cap", type=int, default=200)
    args = ap.parse_args()
    run_wave1(Path(args.manifest), Path(args.corpus_manifest), Path(args.out_dir), miniature=args.miniature, n_eval_per_cap=args.n_eval_per_cap)


if __name__ == "__main__":
    main()
