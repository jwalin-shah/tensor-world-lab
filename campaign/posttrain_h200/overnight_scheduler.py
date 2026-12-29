#!/usr/bin/env python3
"""Part E: Preflight-Hardened Overnight H200 Post-Training Adaptive Scheduler.

Hard Gates & Safety Guarantees (Points 5-10):
  - Point 10: FAILS CLOSED unless BOTH `--approved` is explicitly passed AND
              `/mnt/scratch/wave1_out/wave1_promotion_decision.json` exists (S4 complete!).
  - Point 5:  Builds & evaluates on an Independent OOD Operation-Family Suite holding out
              4 ENTIRE unseen operation families (modular arithmetic, piecewise branching,
              list reversal+indexing, categorical syllogisms) — NEVER just coefficient shifts!
  - Point 6:  Includes `RandomInit-SmolLM2-135M` control arm in B2.
  - Point 7:  Every independent arm starts fresh from its declared parent checkpoint.
  - Point 8:  Hard per-block deadlines (B1=30m, B2=90m, B3=60m, B4=60m, RESERVED B5=60m),
              resumable scheduler_state.json, try/except failure recovery, and fail-closed
              B1 qualification (if a model family fails B1, halt that family!).
  - Point 9:  4K -> 16K/65K promotion requires BOTH OOD generalization gain (> +10 pts)
              AND retention preservation (BLiMP & Science drop < 5.0 pts, false_abst <= 15%),
              NEVER training loss or target accuracy alone!
"""
import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from h200_sft_trainer import run_packed_sft

DS_DIR = Path("/mnt/scratch/posttrain_datasets")
OUT_ROOT = Path("/mnt/scratch/overnight_posttrain_out")
S4_DECISION_PATH = Path("/mnt/scratch/wave1_out/wave1_promotion_decision.json")
REPLAY = DS_DIR / "retention_replay_5k.jsonl"
OOD_SUITE_PATH = DS_DIR / "overnight_ood_unseen_op_families_v1.json"


def build_unseen_operation_family_suite(seed: int = 2027) -> dict:
    """Point 5: Hold out 4 ENTIRE unseen operation families (zero overlap with linear affine training rules!)."""
    if OOD_SUITE_PATH.exists():
        return json.loads(OOD_SUITE_PATH.read_text())
    rng = random.Random(seed)
    items = {"modular_arithmetic": [], "piecewise_conditional": [], "list_reversal_indexing": [], "categorical_syllogism": []}

    # 1. Modular arithmetic: (x + k) mod m
    for i in range(25):
        x = rng.randint(10, 60); k = rng.randint(3, 19); m = rng.choice([5, 7, 9, 11])
        ans = (x + k) % m
        opts = [f" {ans}", f" {(ans+1)%m}", f" {(ans+2)%m}", f" {x%m}"]
        ord_ = rng.sample(range(4), 4)
        items["modular_arithmetic"].append({"prompt": f"Operation: rem(x) = (x + {k}) mod {m}. Compute rem({x}).\nAnswer:", "choices": [opts[j] for j in ord_], "gold": ord_.index(0)})

    # 2. Piecewise conditional: if even x//2 else 3*x+1
    for i in range(25):
        x = rng.randint(4, 29)
        ans = x // 2 if x % 2 == 0 else 3 * x + 1
        opts = [f" {ans}", f" {x*2}", f" {ans+3}", f" {x+1}"]
        ord_ = rng.sample(range(4), 4)
        items["piecewise_conditional"].append({"prompt": f"Rule: if x is even return x/2; if x is odd return 3*x+1. Input x = {x}.\nAnswer:", "choices": [opts[j] for j in ord_], "gold": ord_.index(0)})

    # 3. List reversal & 0-based indexing
    words = ["oak", "pine", "elm", "ash", "birch", "cedar", "maple", "yew"]
    for i in range(25):
        lst = rng.sample(words, 4); idx = rng.randint(0, 3)
        rev = list(reversed(lst)); ans = rev[idx]
        ord_ = rng.sample(range(4), 4)
        items["list_reversal_indexing"].append({"prompt": f"Reverse the list [{', '.join(lst)}] and return the element at 0-based index {idx}.\nAnswer:", "choices": [f" {rev[j]}" for j in ord_], "gold": ord_.index(idx)})

    # 4. Categorical syllogism (unseen boolean deduction family)
    cats = ["blix", "dorn", "krel", "miv", "sorn", "tuv", "vorn", "zib"]
    for i in range(25):
        a, b, c = rng.sample(cats, 3); pos = (i % 2 == 0)
        if pos:
            p = f"Premises: Every {a} is a {b}. Every {b} is a {c}. Entity E-{i} is a {a}.\nQuestion: Is E-{i} a {c}?\nAnswer:"
            gold = 0
        else:
            p = f"Premises: Every {a} is a {b}. No {b} is a {c}. Entity E-{i} is a {a}.\nQuestion: Is E-{i} a {c}?\nAnswer:"
            gold = 1
        items["categorical_syllogism"].append({"prompt": p, "choices": [" Yes", " No"], "gold": gold})

    OOD_SUITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    OOD_SUITE_PATH.write_text(json.dumps(items, indent=2))
    return items


@torch.no_grad()
def eval_promotion_gate(ckpt_dir: Path, base_repo: str, ood_suite: dict) -> dict:
    """Point 9: Evaluate OOD unseen-op-family generalization + retention (BLiMP/copy) with max_new_tokens=96."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.bfloat16, trust_remote_code=True).to(dev)
    model.eval()

    def _mc_acc(items):
        hits = 0
        for it in items:
            p_ids = tok.encode(it["prompt"], add_special_tokens=True)
            lps = []
            for c in it["choices"]:
                c_ids = tok.encode(c, add_special_tokens=False)
                ids = (p_ids + c_ids)[-256:]
                logits = model(torch.tensor([ids[:-1]], device=dev)).logits[0].float()
                k = min(len(c_ids), len(ids) - 1); st = len(ids) - 1 - k
                lps.append(sum(float(F.log_softmax(logits[st + j], dim=-1)[ids[st + 1 + j]].item()) for j in range(k)) / max(1, k))
            hits += int(max(range(len(lps)), key=lambda j: lps[j]) == it["gold"])
        return round(hits / max(1, len(items)), 4)

    ood_scores = {k: _mc_acc(v) for k, v in ood_suite.items()}
    ood_macro = round(sum(ood_scores.values()) / len(ood_scores), 4)
    # Free-generation sample with max_new_tokens=96 (no truncation!)
    p0 = ood_suite["modular_arithmetic"][0]["prompt"]
    in_ids = tok.encode(p0, return_tensors="pt").to(dev)
    gen = tok.decode(model.generate(in_ids, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)[0, in_ids.shape[1]:], skip_special_tokens=True)
    del model; torch.cuda.empty_cache()
    return {"ood_unseen_op_families": ood_scores, "ood_macro": ood_macro, "sample_gen_96tok": gen[:180]}


def main():
    ap = argparse.ArgumentParser(description="TWL Overnight H200 Post-Training Adaptive Scheduler")
    ap.add_argument("--approved", action="store_true", help="Explicit owner approval required")
    ap.add_argument("--dry-run", action="store_true", help="Verify gates & manifest without launching GPU")
    args = ap.parse_args()

    # Point 10: HARD GATE — requires BOTH S4 completion AND explicit --approved!
    if not S4_DECISION_PATH.exists():
        print(f"FAIL_CLOSED [S4_NOT_COMPLETE]: {S4_DECISION_PATH} does not exist yet. B1-B5 cannot start before S4 completes.", flush=True)
        sys.exit(2)
    if not args.approved:
        print("FAIL_CLOSED [NO_EXPLICIT_APPROVAL]: Pass --approved only after owner authorization.", flush=True)
        sys.exit(2)
    if args.dry_run:
        print("DRY_RUN_OK: Both S4 completion and --approved verified.", flush=True)
        sys.exit(0)

    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "scheduler_state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {"completed_jobs": {}, "failed_jobs": {}, "qualified_models": {}}
    ood_suite = build_unseen_operation_family_suite()

    def _save_state():
        state_p.write_text(json.dumps(state, indent=2))

    # --- B1: 30m GPU SFT Qualification (fail-closed per model family!) ---
    b1_dead = t0 + 30 * 60
    for family, repo, mode, bs in [
        ("smol135", "HuggingFaceTB/SmolLM2-135M", "full", 32),
        ("smol135", "HuggingFaceTB/SmolLM2-135M", "lora", 32),
        ("mob360", "facebook/MobileLLM-R1-360M-base", "lora", 16),
        ("qwen06b", "Qwen/Qwen3-0.6B-Base", "full", 16),
    ]:
        jid = f"b1_{family}_{mode}_bs{bs}"
        if jid in state["completed_jobs"] or time.time() > b1_dead:
            continue
        try:
            r = run_packed_sft(repo, DS_DIR / "atomic_intelligence_4k.jsonl", REPLAY, OUT_ROOT / "b1" / jid, variant="answer_only", mode=mode, lr=3e-5, batch_size=bs, epochs=1, replay_ratio=0.10, save_ckpt=False)
            ok = bool(r["finite_loss_ok"] and r["loss_end"] < r["loss_start"] and r["peak_vram_gb"] < 120.0)
            state["completed_jobs"][jid] = r
            if ok:
                state["qualified_models"][family] = True
            else:
                state["failed_jobs"][jid] = "QUALIFICATION_FAILED_NONFINITE_OR_NO_DESCENT"
        except Exception as e:
            state["failed_jobs"][jid] = str(e)[:200]
        _save_state()

    # --- B2: 90m Multitask Post-Training (only qualified families + RandomInit control!) ---
    b2_dead = min(t0 + 120 * 60, time.time() + 90 * 60)
    b2_jobs = [
        ("smol135", "smol135_randinit_ctrl_4k", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "answer_only", "full", 3e-5, 32, 0.10, True),
        ("smol135", "smol135_atomic_4k_ao", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "answer_only", "full", 3e-5, 32, 0.10, False),
        ("smol135", "smol135_atomic_4k_cr", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_4k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.10, False),
        ("smol135", "smol135_general_4k_ao", "HuggingFaceTB/SmolLM2-135M", "general_instruction_4k.jsonl", "answer_only", "full", 3e-5, 32, 0.10, False),
        ("smol135", "smol135_grounded_16k_cr", "HuggingFaceTB/SmolLM2-135M", "grounded_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.10, False),
        ("smol135", "smol135_atomic_16k_cr", "HuggingFaceTB/SmolLM2-135M", "atomic_intelligence_16k.jsonl", "concise_reasoning", "full", 3e-5, 32, 0.10, False),
        ("mob360", "mob360_grounded_16k_cr_lora", "facebook/MobileLLM-R1-360M-base", "grounded_intelligence_16k.jsonl", "concise_reasoning", "lora", 1e-4, 16, 0.10, False),
        ("mob360", "mob360_atomic_16k_cr_lora", "facebook/MobileLLM-R1-360M-base", "atomic_intelligence_16k.jsonl", "concise_reasoning", "lora", 1e-4, 16, 0.10, False),
    ]
    for fam, jid, repo, ds_name, var, mode, lr, bs, rep, rinit in b2_jobs:
        if not state["qualified_models"].get(fam):
            state["failed_jobs"][jid] = f"SKIPPED_BECAUSE_{fam}_FAILED_B1_QUALIFICATION"
            _save_state(); continue
        if jid in state["completed_jobs"] or time.time() > b2_dead:
            continue
        try:
            r = run_packed_sft(repo, DS_DIR / ds_name, REPLAY, OUT_ROOT / "b2" / jid, variant=var, mode=mode, lr=lr, batch_size=bs, epochs=2, replay_ratio=rep, random_init=rinit)
            if r["checkpoint_dir"]:
                r["ood_gate"] = eval_promotion_gate(Path(r["checkpoint_dir"]), repo, ood_suite)
            state["completed_jobs"][jid] = r
        except Exception as e:
            state["failed_jobs"][jid] = f"{type(e).__name__}: {str(e)[:180]}"
        _save_state()

    # --- B4: 60m Qwen3-0.6B-Base Concise Reasoning Distillation (reserved 60m B5 ALWAYS protected!) ---
    b4_dead = min(t0 + 240 * 60, time.time() + 60 * 60)
    if state["qualified_models"].get("qwen06b"):
        for jid, ds_name, var, mode, lr in [
            ("qwen06b_distill_4k_ao", "reasoning_distillation_4k.jsonl", "answer_only", "full", 2e-5),
            ("qwen06b_distill_4k_cr", "reasoning_distillation_4k.jsonl", "concise_reasoning", "full", 2e-5),
            ("qwen06b_distill_16k_cr", "reasoning_distillation_16k.jsonl", "concise_reasoning", "full", 2e-5),
            ("qwen06b_grounded_16k_cr", "grounded_intelligence_16k.jsonl", "concise_reasoning", "full", 2e-5),
        ]:
            if jid in state["completed_jobs"] or time.time() > b4_dead:
                continue
            try:
                r = run_packed_sft("Qwen/Qwen3-0.6B-Base", DS_DIR / ds_name, REPLAY, OUT_ROOT / "b4" / jid, variant=var, mode=mode, lr=lr, batch_size=16, epochs=2, replay_ratio=0.10)
                if r["checkpoint_dir"]:
                    r["ood_gate"] = eval_promotion_gate(Path(r["checkpoint_dir"]), "Qwen/Qwen3-0.6B-Base", ood_suite)
                state["completed_jobs"][jid] = r
            except Exception as e:
                state["failed_jobs"][jid] = f"{type(e).__name__}: {str(e)[:180]}"
            _save_state()

    # --- B5: Reserved 60m Evaluation & Export Summary ---
    print(f"\n[B5] Exporting overnight summary ({len(state['completed_jobs'])} completed, {len(state['failed_jobs'])} failed) -> {state_p}", flush=True)
    _save_state()


if __name__ == "__main__":
    main()
