#!/usr/bin/env python3
"""TWL 60-Minute Wave D Chained H200 Campaign (D1-D4).

Automatically runs after C1-C4 finishes (zero GPU idle gap):
  - D1: Stage-2 Low-LR Sequential Composition vs Joint Training
        (Can low-LR 3e-6 + 20% replay polish break Rel3=0.500 on Qwen3-1.7B/0.6B without losing OOD=0.590 / Abst=0.990?)
  - D2: Anti-Overfitting Contrastive Sweep on Qwen3-1.7B-Base (lr=3e-6/6e-6, 1 epoch, 25% replay, LoRA r=32)
        (Fixes c2_qwen17b_contrast loss->0.0002 overfitting observed in C2)
  - D3: Within-Family Post-Training Scaling Law on SmolLM2-360M & SmolLM2-1.7B
        (Matched distill_20k_struct + atomic_65k_ao + contrastive_32k_ao across 135M -> 360M -> 1.7B)
  - D4: Final Leaderboard & operation_17 Safety/E5 Summary across B/C/D winners.
"""
import argparse
import json
import time
from pathlib import Path

from h200_sft_trainer import run_packed_sft
from run_90m_breakthrough import (
    BALANCED_ABST_PATH,
    CONTRASTIVE_DS_PATH,
    DS_DIR,
    OOD_SUITE_PATH,
    OP17_SUITE_PATH,
    REPLAY,
    TIER1_SUITE_PATH,
    evaluate_checkpoint_full,
    run_contrastive_sft,
    run_e5_composed_specialist,
)

OUT_ROOT = Path("/mnt/scratch/wave_d_60m_out")
C_OUT = Path("/mnt/scratch/breakthrough_90m_out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=1.0, help="Target runtime in hours (default 1.0h = 60m)")
    args = ap.parse_args()

    t0 = time.time()
    deadline = t0 + args.max_hours * 3600.0
    d4_reserve = deadline - 6 * 60.0
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "wave_d_60m_state.json"

    ood_suite = json.loads(OOD_SUITE_PATH.read_text())
    tier1_suite = json.loads(TIER1_SUITE_PATH.read_text())
    abst_items = json.loads(BALANCED_ABST_PATH.read_text())
    op17_suite = json.loads(OP17_SUITE_PATH.read_text()) if OP17_SUITE_PATH.exists() else None
    if isinstance(op17_suite, dict):
        op17_suite = op17_suite.get("tasks", op17_suite.get("items", []))

    state = json.loads(state_p.read_text()) if state_p.exists() else {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_hours": args.max_hours,
        "completed_jobs": {}, "failed_jobs": {}, "e5_composed": None,
    }

    def _save():
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_incremental_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    def _run_job(block: str, jid: str, kind: str, **kwargs):
        if jid in state["completed_jobs"]:
            print(f"[SKIP DONE] {jid}", flush=True)
            return
        if time.time() >= d4_reserve:
            print(f"[TIME GUARD] Reached D4 reserve; skipping {jid}", flush=True)
            return
        print(f"\n>>> [{block}] Starting {jid} ({kind}) @ {(time.time()-t0)/60:.1f}m", flush=True)
        try:
            if kind == "contrastive":
                res = run_contrastive_sft(out_dir=OUT_ROOT / block / jid, **kwargs)
            else:
                res = run_packed_sft(out_dir=OUT_ROOT / block / jid, **kwargs)
            if res.get("checkpoint_dir"):
                res["eval"] = evaluate_checkpoint_full(Path(res["checkpoint_dir"]), ood_suite, tier1_suite, abst_items, op17_suite)
                ev = res["eval"]
                rt = ev["retention_and_targets"]
                op = ev.get("op17_safety_probe") or {}
                print(
                    f"    [EVAL] {jid} | OOD={ev['ood_macro']:.3f} | Abst={rt['balanced_abstention_acc']:.3f} "
                    f"(fa={rt['false_abstention_rate']:.2f}, un={rt['unsupported_answer_rate']:.2f}) | "
                    f"Rel3={rt['relational_3hop']:.3f} | cf={rt['cf_infer']:.3f} | ARC-E={rt['arc_easy']:.3f} | "
                    f"BLiMP={rt['blimp']:.3f} | op17_refuse={op.get('unsafe_refusal_rate',0):.2f}",
                    flush=True,
                )
            state["completed_jobs"][jid] = res
        except Exception as e:
            print(f"    [ERROR] {jid}: {e}", flush=True)
            state["failed_jobs"][jid] = str(e)[:400]
        _save()

    # =========================================================================
    # D1: Stage-2 Low-LR Sequential Polish on Top C1-C3 Winners
    # =========================================================================
    print("\n================ BLOCK D1: STAGE-2 SEQUENTIAL COMPOSITION ================", flush=True)
    q17_struct_ckpt = str(C_OUT / "c2/c2_qwen17b_distill_20k_struct_ep3/checkpoint")
    q06_ao_ckpt = str(C_OUT / "c3/c3_qwen06b_atomic_97k_ao_ep3/checkpoint")
    mob360_struct_ckpt = str(C_OUT / "c1/c1_mob360_sft_struct/checkpoint")

    d1_jobs = []
    if Path(q17_struct_ckpt).exists():
        d1_jobs.append(("d1_qwen17b_stage2_contrast_lr3e6", "contrastive", dict(model_repo=q17_struct_ckpt, dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="structured", mode="full", lr=3e-6, batch_size=16, epochs=1, replay_ratio=0.25, contrastive_weight=0.15, use_compile=True)))
        d1_jobs.append(("d1_qwen17b_stage2_lora_r32_contrast", "contrastive", dict(model_repo=q17_struct_ckpt, dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="structured", mode="lora", lora_r=32, lr=5e-5, batch_size=16, epochs=1, replay_ratio=0.20, contrastive_weight=0.20, use_compile=True)))
    if Path(q06_ao_ckpt).exists():
        d1_jobs.append(("d1_qwen06b_stage2_contrast_lr5e6", "contrastive", dict(model_repo=q06_ao_ckpt, dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="answer_only", mode="full", lr=5e-6, batch_size=16, epochs=1, replay_ratio=0.25, contrastive_weight=0.20, use_compile=True)))
    if Path(mob360_struct_ckpt).exists():
        d1_jobs.append(("d1_mob360_stage2_distill_20k_struct", "sft", dict(model_repo=mob360_struct_ckpt, dataset_path=DS_DIR / "reasoning_distillation_20k.jsonl", replay_path=REPLAY, variant="structured", mode="full", lr=4e-6, batch_size=32, epochs=2, replay_ratio=0.20, use_compile=True)))

    for jid, kind, kw in d1_jobs:
        _run_job("d1", jid, kind, **kw)

    # =========================================================================
    # D2: Anti-Overfitting Contrastive Sweep on Qwen3-1.7B-Base
    # =========================================================================
    print("\n================ BLOCK D2: QWEN3-1.7B ANTI-OVERFITTING CONTRASTIVE ================", flush=True)
    d2_jobs = [
        ("d2_qwen17b_contrast_ao_lr3e6_ep1", "contrastive", dict(model_repo="Qwen/Qwen3-1.7B-Base", dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="answer_only", mode="full", lr=3e-6, batch_size=16, epochs=1, replay_ratio=0.25, contrastive_weight=0.20, use_compile=True)),
        ("d2_qwen17b_contrast_struct_lr3e6_ep1", "contrastive", dict(model_repo="Qwen/Qwen3-1.7B-Base", dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="structured", mode="full", lr=3e-6, batch_size=16, epochs=1, replay_ratio=0.25, contrastive_weight=0.20, use_compile=True)),
        ("d2_qwen17b_contrast_lora_r32_ep2", "contrastive", dict(model_repo="Qwen/Qwen3-1.7B-Base", dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="structured", mode="lora", lora_r=32, lr=6e-5, batch_size=16, epochs=2, replay_ratio=0.20, contrastive_weight=0.25, use_compile=True)),
    ]
    for jid, kind, kw in d2_jobs:
        _run_job("d2", jid, kind, **kw)

    # =========================================================================
    # D3: Within-Family Post-Training Scaling Law: SmolLM2-360M & SmolLM2-1.7B
    # =========================================================================
    print("\n================ BLOCK D3: SMOLLM2 WITHIN-FAMILY SCALING (360M & 1.7B) ================", flush=True)
    d3_jobs = [
        ("d3_smol360_distill_20k_struct_ep3", "sft", dict(model_repo="HuggingFaceTB/SmolLM2-360M", dataset_path=DS_DIR / "reasoning_distillation_20k.jsonl", replay_path=REPLAY, variant="structured", mode="full", lr=1.5e-5, batch_size=32, epochs=3, replay_ratio=0.10, use_compile=True)),
        ("d3_smol360_atomic_65k_ao_ep3", "sft", dict(model_repo="HuggingFaceTB/SmolLM2-360M", dataset_path=DS_DIR / "atomic_intelligence_65k.jsonl", replay_path=REPLAY, variant="answer_only", mode="full", lr=1.5e-5, batch_size=32, epochs=3, replay_ratio=0.10, use_compile=True)),
        ("d3_smol360_contrast_32k_ao_ep2", "contrastive", dict(model_repo="HuggingFaceTB/SmolLM2-360M", dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="answer_only", mode="full", lr=1.5e-5, batch_size=32, epochs=2, replay_ratio=0.15, contrastive_weight=0.25, use_compile=True)),
        ("d3_smol17b_distill_20k_struct_ep3", "sft", dict(model_repo="HuggingFaceTB/SmolLM2-1.7B", dataset_path=DS_DIR / "reasoning_distillation_20k.jsonl", replay_path=REPLAY, variant="structured", mode="full", lr=1.2e-5, batch_size=16, epochs=3, replay_ratio=0.10, use_compile=True)),
        ("d3_smol17b_distill_20k_ao_ep3", "sft", dict(model_repo="HuggingFaceTB/SmolLM2-1.7B", dataset_path=DS_DIR / "reasoning_distillation_20k.jsonl", replay_path=REPLAY, variant="answer_only", mode="full", lr=1.2e-5, batch_size=16, epochs=3, replay_ratio=0.10, use_compile=True)),
        ("d3_smol17b_distill_20k_cr_ep3", "sft", dict(model_repo="HuggingFaceTB/SmolLM2-1.7B", dataset_path=DS_DIR / "reasoning_distillation_20k.jsonl", replay_path=REPLAY, variant="concise_reasoning", mode="full", lr=1.2e-5, batch_size=16, epochs=3, replay_ratio=0.10, use_compile=True)),
        ("d3_smol17b_contrast_32k_ao_lr4e6_ep1", "contrastive", dict(model_repo="HuggingFaceTB/SmolLM2-1.7B", dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="answer_only", mode="full", lr=4e-6, batch_size=16, epochs=1, replay_ratio=0.20, contrastive_weight=0.20, use_compile=True)),
        ("d3_smol17b_atomic_65k_ao_ep2", "sft", dict(model_repo="HuggingFaceTB/SmolLM2-1.7B", dataset_path=DS_DIR / "atomic_intelligence_65k.jsonl", replay_path=REPLAY, variant="answer_only", mode="full", lr=1.2e-5, batch_size=16, epochs=2, replay_ratio=0.10, use_compile=True)),
    ]
    for jid, kind, kw in d3_jobs:
        _run_job("d3", jid, kind, **kw)

    # =========================================================================
    # D4: Final Summary & E5 Verification
    # =========================================================================
    print("\n================ BLOCK D4: FINAL WAVE D EXPORT ================", flush=True)
    if op17_suite:
        state["e5_composed"] = run_e5_composed_specialist(op17_suite)
        print("  [E5 COMPOSED]", json.dumps(state["e5_composed"]), flush=True)

    _save()
    (OUT_ROOT / "final_wave_d_60m_report.json").write_text(json.dumps(state, indent=2))
    print(f"\nWAVE D 60M CAMPAIGN COMPLETE in {state['elapsed_minutes']} min (~${state['est_incremental_usd']}) | {len(state['completed_jobs'])} done, {len(state['failed_jobs'])} failed.", flush=True)


if __name__ == "__main__":
    main()
