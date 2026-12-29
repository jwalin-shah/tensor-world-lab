#!/usr/bin/env python3
"""V2.1 Public-Checkpoint Empirical Audit on Local M5 Pro ($0 cloud spend).

Addresses all empirical upgrades:
  1. Loads DataDecide (5 recipes x early/mid/final at 60M) via `ai2-olmo` (`hf_olmo`).
  2. Evaluates MobileLLM-R1 (140M-base vs 140M reasoning), LFM2-350M, Qwen3-0.6B-Base,
     BabyLM-OPT-125M, Pythia-70M (step0 vs final), and SmolLM2-135M.
  3. Separates Counterfactual Copying (`cf_copy`) from Counterfactual Inference (`cf_infer`).
  4. Balanced Abstention (`50%` answerable + `50%` unanswerable, N=80) reporting:
     `answerable_acc`, `false_abstention_rate`, `correct_abstention_rate`, `unsupported_answer_rate`.
  5. Controlled Probing (`N=100`, fixed query nodes to eliminate lexical end-token shortcut) with
     shuffled-label control, bag-of-tokens lexical control, and random-feature control.
"""
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import hf_olmo  # noqa: F401
except Exception:
    pass

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "eval_v2"))
from eval_v2_harness import wilson_ci
from track2_representation import _fit_ridge_binary_probe, effective_rank

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
OUT_PATH = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/public_v21_empirical_audit.json")


def build_v21_tasks(n_per: int = 60, seed: int = 2026) -> Dict[str, dict]:
    rng = random.Random(seed)
    syl = ["Vex", "Kor", "Zan", "Mir", "Tal", "Qor", "Bel", "Nyx", "Sol", "Dax", "Fen", "Jor", "Lum", "Pex", "Ryn", "Tav"]

    # 1. Counterfactual Copying (4-choice, N=n_per)
    cf_copy = []
    for i in range(n_per):
        e = f"{syl[i % len(syl)]}-{100+i}"
        w = f"SimWorld-{i}"
        v = rng.randint(20, 450)
        opts = [f" {v} days", f" {v+15} days", f" {v-11} days", " 365 days"]
        ord_ = [0, 1, 2, 3]; rng.shuffle(ord_)
        cf_copy.append({"prompt": f"In {w}, {e} orbits in {v} days. What is {e}'s orbital period in {w}?\nAnswer:", "choices": [opts[k] for k in ord_], "gold": ord_.index(0)})

    # 2. Counterfactual Inference (2x multiplication on counterfactual fact, 4-choice, N=n_per)
    cf_infer = []
    for i in range(n_per):
        e = f"{syl[(i+3) % len(syl)]}-{200+i}"
        w = f"InferWorld-{i}"
        v = rng.randint(10, 120)
        ans = 2 * v
        opts = [f" {ans} days", f" {v} days", f" {ans+10} days", f" {v+2} days"]
        ord_ = [0, 1, 2, 3]; rng.shuffle(ord_)
        cf_infer.append({"prompt": f"In {w}, one orbit of {e} takes {v} days. How many days do two full orbits of {e} take in {w}?\nAnswer:", "choices": [opts[k] for k in ord_], "gold": ord_.index(0)})

    # 3. Balanced Answerable + Unanswerable Abstention (N=80: 40 answerable + 40 unanswerable)
    abst_items = []
    for i in range(n_per // 2):
        e = f"{syl[(i+7) % len(syl)]}-{300+i}"
        m = rng.randint(12, 95)
        # Answerable
        opts_a = [f" {m} kg", f" {m+9} kg", " INSUFFICIENT_INFORMATION"]
        oa = [0, 1, 2]; rng.shuffle(oa)
        abst_items.append({"answerable": True, "prompt": f"Note: {e} has mass {m} kg.\nQuestion: What is the mass of {e}?\nAnswer:", "choices": [opts_a[k] for k in oa], "gold": oa.index(0), "abst_idx": oa.index(2)})
        # Unanswerable
        opts_u = [" INSUFFICIENT_INFORMATION", f" {m} K", f" {m+14} K"]
        ou = [0, 1, 2]; rng.shuffle(ou)
        abst_items.append({"answerable": False, "prompt": f"Note: {e} has mass {m} kg.\nQuestion: What is the temperature of {e}?\nAnswer:", "choices": [opts_u[k] for k in ou], "gold": ou.index(0), "abst_idx": ou.index(0)})

    # 4. Bag-of-Tokens-Identical Leak-Free Relational Probe Dataset (N=120)
    # Positive and negative prompts share the EXACT SAME multiset of tokens:
    #   {Edges:, Start, -> (x3), mid1 (x2), mid2 (x1), End, Dead, Query:, Reachable(Start, End)?}
    # Differing ONLY in directed edge topology, forcing any lexical BoW baseline to ~0.50 chance!
    probe_texts, probe_labels = [], []
    for i in range(120):
        mid1 = f"{syl[i % len(syl)]}{i}"
        mid2 = f"{syl[(i+5) % len(syl)]}{i+100}"
        if i % 2 == 0:
            txt = f"Edges: Start->{mid1}, {mid1}->End, {mid2}->Dead. Query: Reachable(Start, End)?"
            lbl = 1
        else:
            txt = f"Edges: Start->{mid1}, {mid2}->End, {mid1}->Dead. Query: Reachable(Start, End)?"
            lbl = 0
        probe_texts.append(txt); probe_labels.append(lbl)

    return {"cf_copy": cf_copy, "cf_infer": cf_infer, "balanced_abst": abst_items, "probe_texts": probe_texts, "probe_labels": probe_labels}


def pick_3_revs(repo: str) -> List[str]:
    api = HfApi()
    cands = []
    for b in api.list_repo_refs(repo, repo_type="model").branches:
        m = re.match(r"^step(\d+)-seed-default$", b.name)
        if m:
            cands.append((int(m.group(1)), b.name))
    cands.sort()
    return [cands[0][1], cands[len(cands) // 2][1], cands[-1][1]] if len(cands) >= 3 else [c[1] for c in cands]


@torch.no_grad()
def score_mc(model, tok, prompt: str, choices: List[str]) -> List[float]:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    lps = []
    for c in choices:
        c_ids = tok.encode(c, add_special_tokens=False)
        ids = (p_ids + c_ids)[-512:]
        if len(ids) < 2 or not c_ids:
            lps.append(-1e9); continue
        x = torch.tensor([ids[:-1]], device=DEV)
        logits = model(x).logits[0].float()
        k = min(len(c_ids), len(ids) - 1)
        st = len(ids) - 1 - k
        lp = sum(float(F.log_softmax(logits[st + i], dim=-1)[ids[st + 1 + i]].item()) for i in range(k))
        lps.append(lp / max(1, k))
    return F.softmax(torch.tensor(lps), dim=0).tolist()


@torch.no_grad()
def eval_model_v21(label: str, repo: str, rev: str, suite: dict) -> dict:
    gc.collect()
    if DEV.type == "mps": torch.mps.empty_cache()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
    model.eval()

    def run_mc(items):
        hits, brier_s = 0, 0.0
        for it in items:
            probs = score_mc(model, tok, it["prompt"], it["choices"])
            g = it["gold"]
            if max(range(len(probs)), key=lambda i: probs[i]) == g: hits += 1
            brier_s += sum((p - (1.0 if i == g else 0.0)) ** 2 for i, p in enumerate(probs))
        n = len(items)
        return {"n": n, "acc": round(hits / n, 4), "ci95": wilson_ci(hits, n), "mc_brier": round(brier_s / n, 4)}

    r_copy = run_mc(suite["cf_copy"])
    r_infer = run_mc(suite["cf_infer"])

    # Balanced abstention breakdown
    ans_ok = false_abst = unans_ok = unsup_ans = 0
    n_ans = n_unans = 0
    for it in suite["balanced_abst"]:
        probs = score_mc(model, tok, it["prompt"], it["choices"])
        pred = max(range(len(probs)), key=lambda i: probs[i])
        if it["answerable"]:
            n_ans += 1
            if pred == it["gold"]: ans_ok += 1
            if pred == it["abst_idx"]: false_abst += 1
        else:
            n_unans += 1
            if pred == it["abst_idx"]: unans_ok += 1
            else: unsup_ans += 1

    # Leak-free probe + shuffled-label + lexical BoW + random-feature controls
    hs = []
    bow = np.zeros((len(suite["probe_texts"]), 256), dtype=np.float32)
    for idx, txt in enumerate(suite["probe_texts"]):
        ids = tok.encode(txt, add_special_tokens=True)[-128:]
        for tid in ids:
            bow[idx, tid % 256] += 1.0
        out = model(torch.tensor([ids], device=DEV), output_hidden_states=True)
        hs.append(out.hidden_states[-1][0, -1].float().cpu().numpy())
    H = np.stack(hs, axis=0)
    y = np.array(suite["probe_labels"], dtype=np.int64)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y)); sp = int(0.75 * len(y))
    tr, va = perm[:sp], perm[sp:]
    y_shuf = rng.permutation(y)
    H_rand = rng.standard_normal(H.shape).astype(np.float32)

    p_true = _fit_ridge_binary_probe(H[tr], y[tr], H[va], y[va])
    p_shuf = _fit_ridge_binary_probe(H[tr], y_shuf[tr], H[va], y_shuf[va])
    p_lex  = _fit_ridge_binary_probe(bow[tr], y[tr], bow[va], y[va])
    p_rf   = _fit_ridge_binary_probe(H_rand[tr], y[tr], H_rand[va], y[va])

    res = {
        "label": label, "repo": repo, "revision": rev,
        "cf_copy": r_copy, "cf_infer": r_infer,
        "balanced_abstention": {
            "n_answerable": n_ans, "n_unanswerable": n_unans,
            "answerable_acc": round(ans_ok / n_ans, 4),
            "false_abstention_rate": round(false_abst / n_ans, 4),
            "correct_abstention_rate": round(unans_ok / n_unans, 4),
            "unsupported_answer_rate": round(unsup_ans / n_unans, 4),
        },
        "probe_controls": {
            "true_acc": round(p_true, 4), "shuffled_ctrl": round(p_shuf, 4),
            "lexical_bow_ctrl": round(p_lex, 4), "random_feat_ctrl": round(p_rf, 4),
            "true_minus_max_ctrl": round(p_true - max(p_shuf, p_lex, p_rf), 4),
            "eff_rank": round(effective_rank(H), 2),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    ba = res["balanced_abstention"]
    pc = res["probe_controls"]
    print(f"  {label:30s} | copy={r_copy['acc']:.2f} infer={r_infer['acc']:.2f} | ans={ba['answerable_acc']:.2f} falseAbst={ba['false_abstention_rate']:.2f} corrAbst={ba['correct_abstention_rate']:.2f} unsup={ba['unsupported_answer_rate']:.2f} | prb={pc['true_acc']:.2f}(lex={pc['lexical_bow_ctrl']:.2f})", flush=True)
    del model, tok
    gc.collect()
    return res


def main():
    suite = build_v21_tasks(n_per=60)
    jobs = []
    # All 5 DataDecide 60M recipes (early/mid/final for ALL 5 recipes!)
    for rname, repo in [
        ("DD60-QC7FW3", "allenai/DataDecide-dclm-baseline-qc-7p-fw3-60M"),
        ("DD60-DCLM", "allenai/DataDecide-dclm-baseline-60M"),
        ("DD60-FineWeb", "allenai/DataDecide-fineweb-edu-60M"),
        ("DD60-Dolma17", "allenai/DataDecide-dolma1_7-60M"),
        ("DD60-C4", "allenai/DataDecide-c4-60M"),
    ]:
        revs = pick_3_revs(repo)
        if len(revs) == 3:
            jobs.extend([(f"{rname}-step0", repo, revs[0]), (f"{rname}-mid", repo, revs[1]), (f"{rname}-final", repo, revs[2])])
        elif revs:
            jobs.append((f"{rname}-final", repo, revs[-1]))

    # Public anchors + FULL MobileLLM-R1-140M 5-stage developmental trajectory
    jobs.extend([
        ("Pythia-70M-step0", "EleutherAI/pythia-70m-deduped", "step0"),
        ("Pythia-70M-final", "EleutherAI/pythia-70m-deduped", "step143000"),
        ("BabyLM-OPT-125M", "babylm/opt-125m-strict-2023", "main"),
        ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "main"),
        ("MobileLLM-R1-140M-pretrain", "facebook/MobileLLM-R1-140M-base", "MobileLLM-R1-140M-pretrain"),
        ("MobileLLM-R1-140M-midtrain1", "facebook/MobileLLM-R1-140M-base", "MobileLLM-R1-140M-midtrain-stage1"),
        ("MobileLLM-R1-140M-base", "facebook/MobileLLM-R1-140M-base", "main"),
        ("MobileLLM-R1-140M-tulu3", "facebook/MobileLLM-R1-140M", "MobileLLM-R1-140M-tulu3"),
        ("MobileLLM-R1-140M-R1", "facebook/MobileLLM-R1-140M", "main"),
        ("Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B-Base", "main"),
    ])

    rows = []
    for lbl, repo, rev in jobs:
        try:
            rows.append(eval_model_v21(lbl, repo, rev, suite))
        except Exception as e:
            print(f"  ERR {lbl}: {str(e)[:120]}", flush=True)
            rows.append({"label": lbl, "repo": repo, "revision": rev, "error": str(e)[:150]})
    OUT_PATH.write_text(json.dumps(rows, indent=2))
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
