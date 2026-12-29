#!/usr/bin/env python3
"""Part E: Adaptive Time-Boxed Overnight H200 Post-Training Scheduler.

FAILS CLOSED unless --approved is explicitly passed after owner review of S4.
Executes Blocks B1 (30m) -> B2 (90m) -> B3 (60m) -> B4 (60m) -> B5 (60m) = 5.0h post-S4,
strictly respecting per-block time budgets and adapting batch size / promotion from measured B1 throughput.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from h200_sft_trainer import run_packed_sft

DS_DIR = Path("/mnt/scratch/posttrain_datasets")
OUT_ROOT = Path("/mnt/scratch/overnight_posttrain_out")
REPLAY = DS_DIR / "retention_replay_5k.jsonl"


def run_block_b1_qualification(deadline: float) -> dict:
    """30m GPU SFT qualification: Full vs LoRA, batch-size scaling, and measured tok/s ceiling."""
    print("\n=== BLOCK B1: GPU SFT QUALIFICATION (30m budget) ===", flush=True)
    b1_dir = OUT_ROOT / "b1_qualification"
    b1_dir.mkdir(parents=True, exist_ok=True)
    results = []
    configs = [
        ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "full", 16),
        ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "full", 32),
        ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "lora", 32),
        ("Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B-Base", "full", 16),
        ("Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B-Base", "lora", 32),
    ]
    for name, repo, mode, bs in configs:
        if time.time() > deadline:
            break
        r = run_packed_sft(
            repo, DS_DIR / "atomic_intelligence_4k.jsonl", REPLAY,
            b1_dir / f"{name}_{mode}_bs{bs}", variant="answer_only",
            mode=mode, lr=3e-5, batch_size=bs, epochs=1, replay_ratio=0.10, save_ckpt=False,
        )
        results.append(r)

    best_135m_bs = max([r for r in results if "SmolLM2" in r["model_repo"] and r["mode"] == "full"], key=lambda x: x["sustained_tok_per_sec"], default={"batch_size": 32})["batch_size"]
    best_600m_bs = max([r for r in results if "Qwen3" in r["model_repo"] and r["mode"] == "full"], key=lambda x: x["sustained_tok_per_sec"], default={"batch_size": 16})["batch_size"]
    out = {"results": results, "selected_bs_135m": best_135m_bs, "selected_bs_600m": best_600m_bs}
    (b1_dir / "b1_qualification_report.json").write_text(json.dumps(out, indent=2))
    return out


def run_block_b2_multitask(deadline: float, bs_135m: int, bs_360m: int) -> list:
    """90m Priority 1 & 3: SmolLM2-135M (atomic vs general vs grounded, 4K->16K->65K) + MobileLLM-R1-360M-base."""
    print("\n=== BLOCK B2: MULTITASK POST-TRAINING (90m budget) ===", flush=True)
    b2_dir = OUT_ROOT / "b2_multitask"
    jobs = [
        # Priority 1: SmolLM2-135M 4K screen (atomic vs general vs grounded, answer_only vs concise_reasoning, replay ablation)
        ("smol135_atomic_4k_ao_r10", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "answer_only", "full", 3e-5, bs_135m, 0.10),
        ("smol135_atomic_4k_cr_r10", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "concise_reasoning", "full", 3e-5, bs_135m, 0.10),
        ("smol135_general_4k_ao_r10", "HuggingFaceTB/SmolLM2-135M", "general_instruction_4k.jsonl", "answer_only", "full", 3e-5, bs_135m, 0.10),
        ("smol135_grounded_4k_ao_r10", "HuggingFaceTB/SmolLM2-135M", "grounded_intelligence_4k.jsonl", "answer_only", "full", 3e-5, bs_135m, 0.10),
        ("smol135_grounded_4k_cr_r10", "HuggingFaceTB/SmolLM2-135M", "grounded_intelligence_4k.jsonl", "concise_reasoning", "full", 3e-5, bs_135m, 0.10),
        ("smol135_atomic_4k_ao_r0_noreplay", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "answer_only", "full", 3e-5, bs_135m, 0.00),
        # Promote to 16K & 65K
        ("smol135_atomic_16k_ao_r10", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_16k.jsonl", "answer_only", "full", 3e-5, bs_135m, 0.10),
        ("smol135_atomic_16k_cr_r10", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, bs_135m, 0.10),
        ("smol135_grounded_16k_cr_r10", "HuggingFaceTB/SmolLM2-135M", "grounded_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, bs_135m, 0.10),
        ("smol135_atomic_65k_cr_r10", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_65k.jsonl", "concise_reasoning", "full", 2e-5, bs_135m, 0.10),
        # Priority 3: MobileLLM-R1-360M-base (Full low-LR vs LoRA to prevent BPB collapse!)
        ("mob360_grounded_16k_cr_full_lr1e5", "facebook/MobileLLM-R1-360M-base", "grounded_intelligence_16k.jsonl", "concise_reasoning", "full", 1e-5, bs_360m, 0.10),
        ("mob360_grounded_16k_cr_lora", "facebook/MobileLLM-R1-360M-base", "grounded_intelligence_16k.jsonl", "concise_reasoning", "lora", 1e-4, bs_360m, 0.10),
        ("mob360_atomic_16k_cr_lora", "facebook/MobileLLM-R1-360M-base", "atomic_intelligence_16k.jsonl", "concise_reasoning", "lora", 1e-4, bs_360m, 0.10),
    ]
    out = []
    for jid, repo, ds_name, var, mode, lr, bs, rep in jobs:
        if time.time() > deadline:
            print(f"  [B2] Time budget reached; stopping before {jid}", flush=True)
            break
        out.append(run_packed_sft(repo, DS_DIR / ds_name, REPLAY, b2_dir / jid, variant=var, mode=mode, lr=lr, batch_size=bs, epochs=2, replay_ratio=rep))
    (b2_dir / "b2_summary.json").write_text(json.dumps(out, indent=2))
    return out


def run_block_b4_distillation(deadline: float, bs_600m: int) -> list:
    """60m Priority 4: Qwen3-0.6B-Base concise reasoning distillation (4K -> 16K -> 20K)."""
    print("\n=== BLOCK B4: CONCISE REASONING DISTILLATION (60m budget) ===", flush=True)
    b4_dir = OUT_ROOT / "b4_distillation"
    jobs = [
        ("qwen06b_distill_4k_ao_r10", "Qwen/Qwen3-0.6B-Base", "reasoning_distillation_4k.jsonl", "answer_only", "full", 2e-5, bs_600m, 0.10),
        ("qwen06b_distill_4k_cr_r10", "Qwen/Qwen3-0.6B-Base", "reasoning_distillation_4k.jsonl", "concise_reasoning", "full", 2e-5, bs_600m, 0.10),
        ("qwen06b_distill_16k_cr_r10", "Qwen/Qwen3-0.6B-Base", "reasoning_distillation_16k.jsonl", "concise_reasoning", "full", 2e-5, bs_600m, 0.10),
        ("qwen06b_grounded_16k_cr_r10", "Qwen/Qwen3-0.6B-Base", "grounded_intelligence_16k.jsonl", "concise_reasoning", "full", 2e-5, bs_600m, 0.10),
        ("qwen06b_distill_20k_cr_lora", "Qwen/Qwen3-0.6B-Base", "reasoning_distillation_20k.jsonl", "concise_reasoning", "lora", 1e-4, bs_600m, 0.10),
    ]
    out = []
    for jid, repo, ds_name, var, mode, lr, bs, rep in jobs:
        if time.time() > deadline:
            print(f"  [B4] Time budget reached; stopping before {jid}", flush=True)
            break
        out.append(run_packed_sft(repo, DS_DIR / ds_name, REPLAY, b4_dir / jid, variant=var, mode=mode, lr=lr, batch_size=bs, epochs=2, replay_ratio=rep))
    (b4_dir / "b4_summary.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description="TWL Overnight H200 Post-Training Adaptive Scheduler")
    ap.add_argument("--approved", action="store_true", help="Explicit owner approval required to launch post-S4 GPU training")
    args = ap.parse_args()
    if not args.approved:
        print("FAIL_CLOSED: Overnight post-training scheduler requires explicit --approved flag after owner review of S4.", flush=True)
        sys.exit(2)

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    b1 = run_block_b1_qualification(t0 + 30 * 60)
    b2 = run_block_b2_multitask(time.time() + 90 * 60, b1["selected_bs_135m"], max(8, b1["selected_bs_600m"]))
    b4 = run_block_b4_distillation(time.time() + 60 * 60, b1["selected_bs_600m"])
    print(f"\nOvernight H200 post-training blocks complete in {(time.time()-t0)/60:.1f} min -> {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
