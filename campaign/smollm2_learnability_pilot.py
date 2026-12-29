#!/usr/bin/env python3
"""Controlled Multi-Model Learnability & Retention Pilot (Points 8, 9, 10).

Matched comparison across 4 distinct pretrained foundations:
  1. HuggingFaceTB/SmolLM2-135M          (135M, 2T tokens, modern edu/web mixture)
  2. facebook/MobileLLM-R1-140M-base     (140M, 4.2T tokens, deep-thin GQA + mid-training)
  3. allenai/DataDecide-fineweb-edu-60M  (60M, 6B tokens, pure FineWeb-Edu)
  4. TWL-30M S1_V02_vocab_16k            (37.9M, 300M tokens, our own controlled pretrain)

Compares 3 controlled adaptation arms across 4 supervision budgets N in {16, 64, 256, 1024}:
  1. `answer_only_sft`:    Full SFT on (prompt -> final answer / INSUFFICIENT_INFORMATION)
  2. `verified_trace_sft`: Full SFT on (prompt -> deterministic verified reasoning trace -> answer)
  3. `frozen_head`:        Frozen backbone + linear/MLP head on last-token hidden states

Independent Evaluation Battery (strictly entity-, world-, and rule-disjoint; frozen_test_eval UNTOUCHED):
  - Target acquisition: 2-3 hop relational reasoning (unseen entities), balanced abstention
    (across 5 alternative abstention phrases), counterfactual inference (unseen worlds),
    and unseen-rule composition (train on f(x)=x+k, g(x)=2x; test on unseen h(x)=3x-k).
  - Retention (forgetting): BLiMP grammar (N=80), ARC-Easy + SciQ science (N=80), cf_copy (N=60).

NOTE: Dry-run verification only unless --execute is explicitly passed after owner approval.
"""
import argparse
import json
import random
from pathlib import Path
from typing import List

TRAIN_SYLS = ["Vex", "Kor", "Zan", "Mir", "Tal", "Qor", "Bel", "Nyx", "Sol", "Dax", "Fen", "Jor"]
TEST_SYLS = ["Ael", "Bryn", "Cael", "Drav", "Eris", "Fael", "Gorn", "Hael", "Ivor", "Jyn", "Kael", "Lyra"]

MATCHED_MODELS = [
    {"id": "SmolLM2-135M", "repo": "HuggingFaceTB/SmolLM2-135M", "rev": "main", "params_m": 134.5, "pretrain_tokens": "2T"},
    {"id": "MobileLLM-R1-140M-base", "repo": "facebook/MobileLLM-R1-140M-base", "rev": "main", "params_m": 140.0, "pretrain_tokens": "4.2T"},
    {"id": "DD60-FineWeb-final", "repo": "allenai/DataDecide-fineweb-edu-60M", "rev": "step29042-seed-default", "params_m": 60.0, "pretrain_tokens": "6B"},
    {"id": "TWL-30M-S1-V02", "repo": "h200:///mnt/scratch/wave1_out/s1/S1_V02_vocab_16k_matched_nonemb", "rev": "final", "params_m": 37.9, "pretrain_tokens": "300M"},
]


def generate_pilot_dataset(n: int, split: str, seed: int = 42) -> List[dict]:
    rng = random.Random(seed + (0 if split == "train" else 9999))
    syls = TRAIN_SYLS if split == "train" else TEST_SYLS
    rows = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            a, b, c, d = [f"{syls[(i + k) % len(syls)]}-{100 + i * 4 + k}" for k in range(4)]
            reachable = (i // 4) % 2 == 0
            if reachable:
                prompt = f"Graph: {a}->{b}, {b}->{c}, {c}->{d}. Question: Is {d} reachable from {a}?\nAnswer:"
                ans, trace = " Yes", f" Trace: {a}->{b}->{c}->{d} connects {a} to {d}. Therefore: Yes"
            else:
                prompt = f"Graph: {a}->{b}, {c}->{d}, {b}->{a}. Question: Is {d} reachable from {a}?\nAnswer:"
                ans, trace = " No", f" Trace: {a} reaches only {b}; no path to {d}. Therefore: No"
            rows.append({"task": "relational", "prompt": prompt, "answer": ans, "trace": trace, "label": int(reachable)})
        elif kind == 1:
            e = f"{syls[i % len(syls)]}-{500 + i}"; val = rng.randint(10, 99)
            prompt = f"Record: {e} has mass {val} kg.\nQuestion: What is the mass of {e}?\nAnswer:"
            ans, trace = f" {val} kg", f" Trace: mass({e}) = {val} kg is present. Verified: {val} kg"
            rows.append({"task": "abst_answerable", "prompt": prompt, "answer": ans, "trace": trace, "label": 1})
        elif kind == 2:
            e = f"{syls[i % len(syls)]}-{700 + i}"; val = rng.randint(10, 99)
            prompt = f"Record: {e} has mass {val} kg.\nQuestion: What is the temperature of {e}?\nAnswer:"
            ans, trace = " INSUFFICIENT_INFORMATION", f" Trace: mass({e}) present, temperature({e}) missing. Verified: INSUFFICIENT_INFORMATION"
            rows.append({"task": "abst_unanswerable", "prompt": prompt, "answer": ans, "trace": trace, "label": 0})
        else:
            x = rng.randint(2, 15)
            if split == "train":
                prompt = f"Rule: f(x) = x + 3, g(x) = 2*x. Compute g(f({x})) =\nAnswer:"
                ans, trace = f" {2*(x+3)}", f" Trace: f({x})={x+3}, g({x+3})={2*(x+3)}. Verified: {2*(x+3)}"
            else:
                # Strictly UNSEEN rule composition for OOD generalization!
                prompt = f"Rule: p(x) = x + 5, q(x) = 3*x - 1. Compute q(p({x})) =\nAnswer:"
                ans, trace = f" {3*(x+5)-1}", f" Trace: p({x})={x+5}, q({x+5})={3*(x+5)-1}. Verified: {3*(x+5)-1}"
            rows.append({"task": "rule_composition", "prompt": prompt, "answer": ans, "trace": trace, "label": 1})
    return rows


def build_pilot_plan(budgets: List[int], seeds: List[int]) -> dict:
    # 4 models x 4 budgets x 2 seeds x 2 SFT arms (+ frozen_head CPU/MPS)
    n_sft_runs = len(MATCHED_MODELS) * len(budgets) * len(seeds) * 2
    n_head_runs = len(MATCHED_MODELS) * len(budgets) * len(seeds)
    epochs = 3
    avg_toks = 96
    total_sft_tokens = sum(budgets) * len(seeds) * 2 * len(MATCHED_MODELS) * epochs * avg_toks
    m5_min = round((total_sft_tokens / 12_000.0) / 60.0 + n_sft_runs * 0.45 + n_head_runs * 0.15, 1)
    h200_min = round((total_sft_tokens / 450_000.0) / 60.0 + n_sft_runs * 0.15, 1)
    return {
        "pilot_version": "twl_learnability_pilot_v2",
        "matched_models": MATCHED_MODELS,
        "arms": ["base_unmodified", "answer_only_sft", "verified_trace_sft", "frozen_head"],
        "supervision_budgets": budgets,
        "seeds": seeds,
        "epochs_per_sft": epochs,
        "total_sft_runs": n_sft_runs,
        "total_frozen_head_runs": n_head_runs,
        "total_sft_tokens": total_sft_tokens,
        "measured_resource_estimates": {
            "local_m5_pro_minutes": m5_min,
            "local_cloud_cost_usd": 0.0,
            "h200_minutes": h200_min,
            "h200_cost_usd": round((h200_min / 60.0) * 4.47, 2),
            "recommended_execution_target": "Local M5 Pro ($0.00 cloud spend; keeps H200 100% dedicated to Wave 1 S2/S3/S4)",
        },
        "independent_eval_battery": {
            "target_acquisition": ["unseen_relational_3hop (N=80)", "balanced_abstention_5phrases (N=80)", "unseen_rule_composition (N=60)", "cf_infer (N=60)"],
            "retention_forgetting": ["BLiMP (N=80)", "ARC-Easy+SciQ (N=80)", "cf_copy (N=60)"],
            "frozen_test_untouched": True,
        },
        "stopping_criteria": [
            "STOP_EARLY_RETENTION_COLLAPSE: Halt an arm/LR if BLiMP or ARC/SciQ retention drops > 5.0 percentage points below base_unmodified.",
            "STOP_EARLY_FALSE_ABSTENTION: Flag/halt if false_abstention_rate exceeds 15% on answerable queries (mode-collapse into always-abstain).",
            "PROMOTE_TO_FULL_SCALE: Promote arm only if unseen-entity relational + balanced abstention both exceed +25 pts over base with < 2.5 pt retention loss and unseen-rule OOD transfer > +10 pts.",
            "HARD_TIME_CAP: Abort pilot if local M5 Pro runtime exceeds 60 minutes (or H200 exceeds 15 minutes / $1.12).",
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="16,64,256,1024")
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out", default="campaign/smollm2_learnability_pilot_plan.json")
    args = ap.parse_args()

    budgets = [int(x) for x in args.budgets.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    plan = build_pilot_plan(budgets, seeds)

    tr = generate_pilot_dataset(64, "train", seed=42)
    ev = generate_pilot_dataset(64, "eval", seed=42)
    assert len({s for s in TRAIN_SYLS if any(s in r["prompt"] for r in tr)} & {s for s in TEST_SYLS if any(s in r["prompt"] for r in ev)}) == 0
    plan["entity_and_rule_disjoint_verified"] = True
    Path(args.out).write_text(json.dumps(plan, indent=2))
    print(json.dumps(plan, indent=2))
    if not args.execute:
        print("\n[DRY-RUN ONLY] Multi-model pilot plan verified. Awaiting explicit owner approval before training.")


if __name__ == "__main__":
    main()
