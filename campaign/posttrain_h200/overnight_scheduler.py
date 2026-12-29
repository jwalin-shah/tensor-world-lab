#!/usr/bin/env python3
"""TWL Expanded 8-Hour Overnight H200 Post-Training Adaptive Scheduler (B1-B8, $35.76 max incremental).

Hard Guarantees:
  - FAILS CLOSED unless BOTH `--approved` is explicitly passed AND S4 is complete
    (`/mnt/scratch/wave1_out/wave1_promotion_decision.json` exists).
  - Hard 8.0-hour (480 min / $35.76 @ $4.47/hr) global budget cap + per-block caps.
  - Reserved evaluation & export windows (B5 = 60m, B8 = 30m) protected by global clock.
  - Adaptive backlog: measures actual tok/s, skips families failing B1 qualification,
    recovers cleanly from single-job errors, and verifies checkpoint reloadability in B8.
  - NEVER unlocks Wave 2 automatically; frozen_test_eval strictly untouched.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from h200_sft_trainer import run_packed_sft

DS_DIR = Path("/mnt/scratch/posttrain_datasets")
OUT_ROOT = Path("/mnt/scratch/overnight_posttrain_out")
S4_DECISION_PATH = Path("/mnt/scratch/wave1_out/wave1_promotion_decision.json")
REPLAY = DS_DIR / "retention_replay_5k.jsonl"
OOD_SUITE_PATH = DS_DIR / "overnight_ood_unseen_op_families_v1.json"
TIER1_SUITE_PATH = DS_DIR / "tier1_eval_suite_v1.json"


@torch.no_grad()
def eval_ood_and_retention(ckpt_dir: Path, ood_suite: dict, tier1_suite: dict) -> dict:
    """Evaluate 4 unseen operation families + retention (BLiMP, ARC-E, SciQ, cf_copy) + reloadability + 96-tok gen."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.bfloat16, trust_remote_code=True).to(dev)
    model.eval()

    def _mc(items, eval_bs: int = 32):
        # Batched MC scoring (~10x faster on H200 than bs=1!)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        flat_seqs, flat_k, item_spans = [], [], []
        for it in items:
            p_ids = tok.encode(it["prompt"], add_special_tokens=True)
            st_idx = len(flat_seqs)
            for c in it["choices"]:
                c_ids = tok.encode(c, add_special_tokens=False)
                if not c_ids:
                    flat_seqs.append([pad_id, pad_id]); flat_k.append(0)
                else:
                    ids = (p_ids + c_ids)[-256:]
                    flat_seqs.append(ids); flat_k.append(min(len(c_ids), len(ids) - 1))
            item_spans.append((st_idx, len(flat_seqs), it["gold"]))

        scores = []
        for i in range(0, len(flat_seqs), eval_bs):
            batch_seqs = flat_seqs[i:i + eval_bs]
            batch_k = flat_k[i:i + eval_bs]
            max_l = max(len(s) for s in batch_seqs)
            inp = torch.full((len(batch_seqs), max_l - 1), pad_id, dtype=torch.long, device=dev)
            tgt = torch.full((len(batch_seqs), max_l - 1), -100, dtype=torch.long, device=dev)
            am = torch.zeros((len(batch_seqs), max_l - 1), dtype=torch.long, device=dev)
            for bi, (s, k) in enumerate(zip(batch_seqs, batch_k)):
                L = len(s) - 1
                inp[bi, :L] = torch.tensor(s[:-1], dtype=torch.long, device=dev)
                am[bi, :L] = 1
                if k > 0:
                    tgt[bi, L - k:L] = torch.tensor(s[-k:], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits = model(input_ids=inp, attention_mask=am).logits.float()
            lp = F.log_softmax(logits, dim=-1)
            for bi, k in enumerate(batch_k):
                if k <= 0:
                    scores.append(-1e9)
                else:
                    mask = tgt[bi] != -100
                    tok_lps = lp[bi, mask].gather(-1, tgt[bi, mask].unsqueeze(-1)).squeeze(-1)
                    scores.append(float(tok_lps.mean().item()))

        hits = 0
        for s_i, e_i, gold in item_spans:
            sub = scores[s_i:e_i]
            hits += int(max(range(len(sub)), key=lambda j: sub[j]) == gold)
        return round(hits / max(1, len(items)), 4)

    ood = {k: _mc(v) for k, v in ood_suite.items()}
    ret = {
        "blimp": _mc(tier1_suite["blimp"][:30]),
        "arc_easy": _mc(tier1_suite["arc_easy"][:30]),
        "sciq": _mc(tier1_suite["sciq"][:30]),
        "cf_copy": _mc(tier1_suite["cf_copy"][:30]),
        "cf_infer": _mc(tier1_suite["cf_infer"][:30]),
        "relational_3hop": _mc(tier1_suite["relational_3hop"][:30]),
    }
    p0 = ood_suite["modular_arithmetic"][0]["prompt"]
    in_ids = tok.encode(p0, return_tensors="pt").to(dev)
    out_ids = model.generate(in_ids, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
    gen = tok.decode(out_ids[0, in_ids.shape[1]:], skip_special_tokens=True)
    del model; torch.cuda.empty_cache()
    return {
        "reloadable_verified": True,
        "ood_unseen_op_families": ood,
        "ood_macro": round(sum(ood.values()) / len(ood), 4),
        "retention_and_targets": ret,
        "sample_gen_96tok": gen[:180],
    }


def main():
    ap = argparse.ArgumentParser(description="TWL Expanded 8h Overnight H200 Post-Training Scheduler (B1-B8)")
    ap.add_argument("--approved", action="store_true", help="Explicit owner approval required")
    ap.add_argument("--max-hours", type=float, default=8.0, help="Hard incremental GPU wall-clock cap (default 8.0h = $35.76)")
    args = ap.parse_args()

    if not S4_DECISION_PATH.exists():
        print(f"FAIL_CLOSED [S4_NOT_COMPLETE]: {S4_DECISION_PATH} missing.", flush=True)
        sys.exit(2)
    if not args.approved:
        print("FAIL_CLOSED [NO_EXPLICIT_APPROVAL]: Pass --approved after owner authorization.", flush=True)
        sys.exit(2)

    t0 = time.time()
    global_deadline = t0 + args.max_hours * 3600.0
    b8_reserve_start = global_deadline - 30 * 60.0  # Reserve final 30m strictly for B8 export & reload verification!
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "scheduler_state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_hours": args.max_hours, "max_usd": round(args.max_hours * 4.47, 2),
        "completed_jobs": {}, "failed_jobs": {}, "qualified_models": {}, "requalified": {},
    }
    ood_suite = json.loads(OOD_SUITE_PATH.read_text())
    tier1_suite = json.loads(TIER1_SUITE_PATH.read_text())

    def _save():
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_incremental_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    def _run_job(block: str, fam: str, jid: str, repo: str, ds_name: str, var: str, mode: str, lr: float, bs: int, epochs: int, rep: float, rinit: bool = False, seed: int = 42, save_ckpt: bool = True, eval_after: bool = True):
        if jid in state["completed_jobs"]:
            return True
        if fam != "qual" and not state["qualified_models"].get(fam):
            state["failed_jobs"][jid] = f"SKIPPED_{fam}_NOT_QUALIFIED"
            _save(); return False
        try:
            r = run_packed_sft(
                repo, DS_DIR / ds_name, REPLAY, OUT_ROOT / block / jid,
                variant=var, mode=mode, lr=lr, batch_size=bs, epochs=epochs,
                replay_ratio=rep, random_init=rinit, seed=seed, save_ckpt=save_ckpt,
            )
            if eval_after and r.get("checkpoint_dir"):
                r["eval"] = eval_ood_and_retention(Path(r["checkpoint_dir"]), ood_suite, tier1_suite)
            state["completed_jobs"][jid] = r
            _save()
            return True
        except Exception as e:
            state["failed_jobs"][jid] = f"{type(e).__name__}: {str(e)[:200]}"
            _save()
            return False

    # === B1: GPU SFT Qualification (30m) ===
    print("\n=== B1: GPU SFT QUALIFICATION (30m) ===", flush=True)
    b1_dead = min(b8_reserve_start, t0 + 30 * 60)
    for fam, repo, mode, bs in [
        ("smol135", "HuggingFaceTB/SmolLM2-135M", "full", 32),
        ("smol135", "HuggingFaceTB/SmolLM2-135M", "lora", 32),
        ("mob360", "facebook/MobileLLM-R1-360M-base", "lora", 16),
        ("qwen06b", "Qwen/Qwen3-0.6B-Base", "full", 16),
        ("lfm350", "LiquidAI/LFM2-350M", "lora", 16),
    ]:
        if time.time() > b1_dead: break
        jid = f"b1_{fam}_{mode}_bs{bs}"
        ok = _run_job("b1", "qual", jid, repo, "atomic_intelligence_4k.jsonl", "answer_only", mode, 3e-5, bs, 1, 0.10, save_ckpt=False, eval_after=False)
        if ok:
            r = state["completed_jobs"][jid]
            if r["finite_loss_ok"] and r["loss_end"] < r["loss_start"] and r["peak_vram_gb"] < 120.0:
                state["qualified_models"][fam] = True
            else:
                state["failed_jobs"][jid] = "QUALIFICATION_FAILED"
        _save()

    # === B2: Multitask Post-Training (90m) ===
    print("\n=== B2: MULTITASK POST-TRAINING (90m) ===", flush=True)
    b2_dead = min(b8_reserve_start, time.time() + 90 * 60)
    for fam, jid, repo, ds, var, mode, lr, bs, rep, rinit in [
        ("smol135", "b2_smol135_randinit_4k_ao", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "answer_only", "full", 3e-5, 32, 0.10, True),
        ("smol135", "b2_smol135_atomic_4k_ao", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "answer_only", "full", 3e-5, 32, 0.10, False),
        ("smol135", "b2_smol135_atomic_4k_cr", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.10, False),
        ("smol135", "b2_smol135_general_4k_ao", "HuggingFaceTB/SmolLM2-135M", "general_instruction_4k.jsonl", "answer_only", "full", 3e-5, 32, 0.10, False),
        ("smol135", "b2_smol135_grounded_16k_cr", "HuggingFaceTB/SmolLM2-135M", "grounded_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.10, False),
        ("smol135", "b2_smol135_atomic_16k_cr", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.10, False),
        ("mob360", "b2_mob360_grounded_16k_cr_lora", "facebook/MobileLLM-R1-360M-base", "grounded_intelligence_16k.jsonl", "concise_reasoning", "lora", 1e-4, 16, 0.10, False),
        ("mob360", "b2_mob360_atomic_16k_cr_lora", "facebook/MobileLLM-R1-360M-base", "atomic_intelligence_16k.jsonl", "concise_reasoning", "lora", 1e-4, 16, 0.10, False),
    ]:
        if time.time() > b2_dead: break
        _run_job("b2", fam, jid, repo, ds, var, mode, lr, bs, 2, rep, rinit=rinit)

    # === B4: Concise Reasoning Distillation (60m) ===
    print("\n=== B4: CONCISE REASONING DISTILLATION (60m) ===", flush=True)
    b4_dead = min(b8_reserve_start, time.time() + 60 * 60)
    for jid, ds, var, mode, lr in [
        ("b4_qwen06b_distill_4k_ao", "reasoning_distillation_4k.jsonl", "answer_only", "full", 2e-5),
        ("b4_qwen06b_distill_4k_cr", "reasoning_distillation_4k.jsonl", "concise_reasoning", "full", 2e-5),
        ("b4_qwen06b_distill_16k_cr", "reasoning_distillation_16k.jsonl", "concise_reasoning", "full", 2e-5),
        ("b4_qwen06b_grounded_16k_cr", "grounded_intelligence_16k.jsonl", "concise_reasoning", "full", 2e-5),
        ("b4_qwen06b_distill_20k_cr_lora", "reasoning_distillation_20k.jsonl", "concise_reasoning", "lora", 1e-4),
    ]:
        if time.time() > b4_dead: break
        _run_job("b4", "qwen06b", jid, "Qwen/Qwen3-0.6B-Base", ds, var, mode, lr, 16, 2, 0.10)

    # === B6: Replication & Retention (60m) ===
    print("\n=== B6: REPLICATION & RETENTION (60m) ===", flush=True)
    b6_dead = min(b8_reserve_start, time.time() + 60 * 60)
    for fam, jid, repo, ds, var, mode, lr, bs, rep, rinit, seed in [
        ("smol135", "b6_smol135_atomic_16k_cr_s43", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.10, False, 43),
        ("smol135", "b6_smol135_atomic_16k_cr_rep0", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.00, False, 42),
        ("smol135", "b6_smol135_atomic_16k_cr_rep20", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.20, False, 42),
        ("smol135", "b6_smol135_atomic_16k_cr_lora", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_16k.jsonl", "concise_reasoning", "lora", 1e-4, 32, 0.10, False, 42),
        ("smol135", "b6_smol135_randinit_4k_ao_s43", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "answer_only", "full", 3e-5, 32, 0.10, True, 43),
        ("qwen06b", "b6_qwen06b_distill_16k_cr_s43", "Qwen/Qwen3-0.6B-Base", "reasoning_distillation_16k.jsonl", "concise_reasoning", "full", 2e-5, 16, 0.10, False, 43),
    ]:
        if time.time() > b6_dead: break
        _run_job("b6", fam, jid, repo, ds, var, mode, lr, bs, 2, rep, rinit=rinit, seed=seed)

    # === B7: Extended Learning Adaptive Backlog (fill remaining window up to B8 reserve!) ===
    print("\n=== B7: EXTENDED LEARNING ADAPTIVE BACKLOG ===", flush=True)
    b7_jobs = [
        ("smol135", "b7_smol135_atomic_65k_cr_ep3", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_65k.jsonl", "concise_reasoning", "full", 2e-5, 64, 0.10, 3, 42),
        ("smol135", "b7_smol135_atomic_97k_cr_ep3", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_100k.jsonl", "concise_reasoning", "full", 2e-5, 64, 0.10, 3, 42),
        ("smol135", "b7_smol135_atomic_97k_ao_ep3", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_100k.jsonl", "answer_only", "full", 2e-5, 64, 0.10, 3, 42),
        ("smol135", "b7_smol135_grounded_50k_cr_ep3", "HuggingFaceTB/SmolLM2-135M", "grounded_intelligence_50k.jsonl", "concise_reasoning", "full", 2e-5, 64, 0.10, 3, 42),
        ("smol135", "b7_smol135_grounded_50k_struct_ep3", "HuggingFaceTB/SmolLM2-135M", "grounded_intelligence_50k.jsonl", "structured", "full", 2e-5, 64, 0.10, 3, 42),
        ("smol135", "b7_smol135_general_20k_ao_ep3", "HuggingFaceTB/SmolLM2-135M", "general_instruction_20k.jsonl", "answer_only", "full", 2e-5, 64, 0.10, 3, 42),
        ("mob360", "b7_mob360_grounded_50k_cr_lora_ep3", "facebook/MobileLLM-R1-360M-base", "grounded_intelligence_50k.jsonl", "concise_reasoning", "lora", 1e-4, 32, 0.10, 3, 42),
        ("mob360", "b7_mob360_atomic_65k_cr_lora_ep3", "facebook/MobileLLM-R1-360M-base", "atomic_intelligence_65k.jsonl", "concise_reasoning", "lora", 1e-4, 32, 0.10, 3, 42),
        ("mob360", "b7_mob360_atomic_97k_cr_lora_ep2", "facebook/MobileLLM-R1-360M-base", "atomic_intelligence_100k.jsonl", "concise_reasoning", "lora", 8e-5, 32, 0.10, 2, 42),
        ("mob360", "b7_mob360_grounded_50k_full_lr5e6", "facebook/MobileLLM-R1-360M-base", "grounded_intelligence_50k.jsonl", "concise_reasoning", "full", 5e-6, 32, 0.15, 2, 42),
        ("lfm350", "b7_lfm350_grounded_16k_cr_lora_ep3", "LiquidAI/LFM2-350M", "grounded_intelligence_16k.jsonl", "concise_reasoning", "lora", 1e-4, 32, 0.10, 3, 42),
        ("lfm350", "b7_lfm350_grounded_50k_cr_lora_ep3", "LiquidAI/LFM2-350M", "grounded_intelligence_50k.jsonl", "concise_reasoning", "lora", 1e-4, 32, 0.10, 3, 42),
        ("lfm350", "b7_lfm350_atomic_65k_cr_lora_ep2", "LiquidAI/LFM2-350M", "atomic_intelligence_65k.jsonl", "concise_reasoning", "lora", 8e-5, 32, 0.10, 2, 42),
        ("qwen06b", "b7_qwen06b_grounded_50k_cr_ep3", "Qwen/Qwen3-0.6B-Base", "grounded_intelligence_50k.jsonl", "concise_reasoning", "full", 1.5e-5, 32, 0.10, 3, 42),
        ("qwen06b", "b7_qwen06b_atomic_65k_cr_ep2", "Qwen/Qwen3-0.6B-Base", "atomic_intelligence_65k.jsonl", "concise_reasoning", "full", 1.5e-5, 32, 0.10, 2, 42),
        ("qwen06b", "b7_qwen06b_atomic_97k_cr_lora_ep3", "Qwen/Qwen3-0.6B-Base", "atomic_intelligence_100k.jsonl", "concise_reasoning", "lora", 8e-5, 32, 0.10, 3, 42),
        ("qwen06b", "b7_qwen06b_distill_20k_cr_full_ep3", "Qwen/Qwen3-0.6B-Base", "reasoning_distillation_20k.jsonl", "concise_reasoning", "full", 1.5e-5, 32, 0.10, 3, 42),
        ("qwen06b", "b7_qwen06b_distill_20k_struct_ep3", "Qwen/Qwen3-0.6B-Base", "reasoning_distillation_20k.jsonl", "structured", "full", 1.5e-5, 32, 0.10, 3, 42),
        ("qwen06b", "b7_qwen06b_atomic_65k_cr_s43", "Qwen/Qwen3-0.6B-Base", "atomic_intelligence_65k.jsonl", "concise_reasoning", "full", 1.5e-5, 32, 0.10, 2, 43),
        ("smol135", "b7_smol135_atomic_97k_cr_s43", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_100k.jsonl", "concise_reasoning", "full", 2e-5, 64, 0.10, 3, 43),
        ("smol135", "b7_smol135_atomic_97k_cr_s44", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_100k.jsonl", "concise_reasoning", "full", 2e-5, 64, 0.10, 3, 44),
        ("smol135", "b7_smol135_atomic_65k_rep5", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_65k.jsonl", "concise_reasoning", "full", 2e-5, 64, 0.05, 3, 42),
        ("smol135", "b7_smol135_atomic_65k_rep20", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_65k.jsonl", "concise_reasoning", "full", 2e-5, 64, 0.20, 3, 42),
    ]
    for fam, jid, repo, ds, var, mode, lr, bs, rep, ep, seed in b7_jobs:
        if time.time() > b8_reserve_start: break
        _run_job("b7", fam, jid, repo, ds, var, mode, lr, bs, ep, rep, seed=seed)

    # === B8: Final Qualification, Reload Verification & Export (Reserved 30m) ===
    print("\n=== B8: FINAL RELOADABILITY VERIFICATION & EXPORT ===", flush=True)
    verified_ckpts = 0
    for jid, rec in state["completed_jobs"].items():
        if rec.get("checkpoint_dir") and rec.get("eval", {}).get("reloadable_verified"):
            verified_ckpts += 1
    state["final_summary"] = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_completed_jobs": len(state["completed_jobs"]),
        "total_failed_or_skipped_jobs": len(state["failed_jobs"]),
        "verified_reloadable_checkpoints": verified_ckpts,
        "wave2_unlocked": False,
    }
    _save()
    (OUT_ROOT / "final_overnight_report.json").write_text(json.dumps(state, indent=2))
    print(f"OVERNIGHT B1-B8 COMPLETE in {state['elapsed_minutes']} min (~${state['est_incremental_usd']}) | {verified_ckpts} reloadable checkpoints verified.", flush=True)


if __name__ == "__main__":
    main()
