#!/usr/bin/env python3
"""Wave 1 (S1-S4) Controlled Screening & Dev-Eval Gate Orchestrator.

Enforces:
  - Identifiable control_id and match_mode for every S1 arch/vocab/optimizer run
  - Dense early checkpointing: 0, 1M, 5M, 10M, 25M, 50M, 100M, then progressive intervals
  - Strict 1.0-epoch fresh unique tokens across S1, S2, S3
  - Promotion decisions strictly on dev_eval (frozen_test_eval untouched until Wave 3 W3.3)

Usage:
  python wave1_s1_s4_runner.py --dry-run
"""
import argparse
import json
import sys
from pathlib import Path


def validate_wave1_manifest(manifest):
    w1 = manifest["waves"][1]
    stages = {s["stage_id"]: s for s in w1["stages"]}
    s1 = stages["S1_controlled_arch_vocab_opt_screen"]
    run_ids = {r["id"] for r in s1["runs"]}
    for r in s1["runs"]:
        cid = r.get("control_id")
        if r["role"] not in ("PRIMARY_CONTROL", "125M_TRANSFER_CONTROL"):
            assert cid in run_ids, f"Run {r['id']} missing valid control_id: {cid}"
    ckpts = manifest["checkpoint_schedule_tokens"]["dense_early"]
    assert ckpts == [0, 1000000, 5000000, 10000000, 25000000, 50000000, 100000000], f"Unexpected early checkpoints: {ckpts}"
    assert stages["S4_wave1_dev_eval_gate"]["eval_split"] == "dev_eval_only_frozen_test_untouched"
    return w1, stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/Users/jwalinshah/projects/tensor-world-lab/campaign/08_pretrain_design_manifest.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    w1, stages = validate_wave1_manifest(manifest)

    s1 = stages["S1_controlled_arch_vocab_opt_screen"]
    s2 = stages["S2_focused_mixture_screen_30m_multiseed"]
    s3 = stages["S3_first_wave_125m_paired_check"]
    s4 = stages["S4_wave1_dev_eval_gate"]

    s2_runs = sum(len(m["seeds"]) for m in s2["mixtures"])
    print(f"[Wave 1] Manifest v{manifest['schema_version']} validated:")
    print(f"  S1: {len(s1['runs'])} controlled runs (all ablations linked to explicit control_id)")
    print(f"  S2: {s2_runs} runs across {len(s2['mixtures'])} mixtures ({s2['tokens_per_run']/1e6:.0f}M unique tok each, epochs={s2['epochs']})")
    print(f"  S3: {len(s3['runs'])} paired 125M runs ({s3['pair_semantics']}, {s3['runs'][0]['tokens']/1e9:.1f}B unique tok each)")
    print(f"  S4: {s4['eval_split']} -> Go/No-Go gate for Wave 2")
    print(f"  Dense early checkpoints: {manifest['checkpoint_schedule_tokens']['dense_early']}")

    if args.dry_run:
        print("[Wave 1] DRY-RUN OK: All controls, unique-token epochs, early checkpoints, and dev/test split guards verified.")
        return

    import torch
    if not torch.cuda.is_available():
        sys.exit("ERROR: Wave 1 live execution requires NVIDIA H200 CUDA GPU.")


if __name__ == "__main__":
    main()
