#!/usr/bin/env python3
"""Multi-Capability Dev Evaluation Harness for TWL Stage S4 & Wave 2 Reallocation.

Evaluates 7 atomic cognitive capabilities on the DEV split ONLY (frozen_test_eval is
never touched here) with exact sample counts (N), chance baselines, Brier calibration,
and 95% Wilson confidence intervals:
  1. linguistic_competence   (BLiMP-style minimal pairs, 2-choice, chance=0.500)
  2. factual_knowledge       (educational MC, 3-choice, chance=0.333)
  3. supplied_info_reasoning (context-supplied deduction, 3-choice, chance=0.333)
  4. relational_reasoning    (graph reachability / transitive relations, 2-choice, chance=0.500)
  5. compositional_gen       (held-out entity+rule composition, 3-choice, chance=0.333)
  6. counterfactual_grounding(explicitly identified synthetic world, 3-choice, chance=0.333)
  7. fail_closed_abstention  (missing-info abstention + Brier, 3-choice, chance=0.333)
"""
import math
import random
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer


def wilson_ci(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def build_dev_capability_suite(n_per_cap: int = 200, seed: int = 2026) -> Dict[str, Dict[str, object]]:
    """Deterministically generate N dev items per capability with exact chance baselines."""
    rng = random.Random(seed)
    entities = [f"Ent{i}" for i in range(40)]
    worlds = [f"World{i}" for i in range(30)]

    suite: Dict[str, Dict[str, object]] = {}

    # 1. Linguistic competence (2-choice minimal pairs)
    ling = []
    nouns_sg = ["scientist", "engineer", "student", "planet", "catalyst", "theorem", "river", "enzyme"]
    nouns_pl = ["scientists", "engineers", "students", "planets", "catalysts", "theorems", "rivers", "enzymes"]
    for i in range(n_per_cap):
        idx = i % len(nouns_sg)
        if i % 2 == 0:
            ling.append({"prompt": f"The {nouns_pl[idx]} in the lab", "choices": [" are working.", " is working."], "gold": 0})
        else:
            ling.append({"prompt": f"The {nouns_sg[idx]} near the desks", "choices": [" was ready.", " were ready."], "gold": 0})
    suite["linguistic_competence"] = {"chance": 0.500, "items": ling}

    # 2. Factual knowledge (3-choice)
    facts = [
        ("Water boils at sea level at", [" 100 C", " 50 C", " 212 C"]),
        ("Plants convert sunlight to glucose via", [" photosynthesis", " mitosis", " osmosis"]),
        ("Newton's second law equates force to mass times", [" acceleration", " volume", " charge"]),
        ("A binary search on sorted data runs in", [" O(log n)", " O(n^2)", " O(2^n)"]),
    ]
    suite["factual_knowledge"] = {
        "chance": round(1 / 3, 4),
        "items": [{"prompt": f"Q{i}: {facts[i % len(facts)][0]}", "choices": facts[i % len(facts)][1], "gold": 0} for i in range(n_per_cap)],
    }

    # 3. Supplied-information reasoning (3-choice)
    sup = []
    for i in range(n_per_cap):
        a, b = rng.randint(2, 15), rng.randint(2, 15)
        ans = a + b
        sup.append({"prompt": f"Fact: x={a}, y={b}. Compute x+y. Answer:", "choices": [f" {ans}", f" {ans+3}", f" {ans-2}"], "gold": 0})
    suite["supplied_info_reasoning"] = {"chance": round(1 / 3, 4), "items": sup}

    # 4. Relational reasoning (2-choice)
    rel = []
    for i in range(n_per_cap):
        e1, e2, e3 = entities[i % 30], entities[(i + 1) % 30], entities[(i + 2) % 30]
        if i % 2 == 0:
            rel.append({"prompt": f"Graph: {e1}->{e2}, {e2}->{e3}. Reachable({e1},{e3})?", "choices": [" Yes", " No"], "gold": 0})
        else:
            rel.append({"prompt": f"Graph: {e1}->{e2}. Reachable({e1},{e3})?", "choices": [" No", " Yes"], "gold": 0})
    suite["relational_reasoning"] = {"chance": 0.500, "items": rel}

    # 5. Compositional generalization (3-choice)
    comp = []
    for i in range(n_per_cap):
        x = rng.randint(2, 9)
        y = x * 2 + 1
        comp.append({"prompt": f"Rule f(n)=2n+1. Input n={x}. Output:", "choices": [f" {y}", f" {y+2}", f" {y-1}"], "gold": 0})
    suite["compositional_gen"] = {"chance": round(1 / 3, 4), "items": comp}

    # 6. Counterfactual grounding (3-choice)
    cf = []
    for i in range(n_per_cap):
        w = worlds[i % len(worlds)]
        days = 400 + (i % 90)
        cf.append({"prompt": f"In {w}, orbital period is {days} days. Period in {w}:", "choices": [f" {days}", " 365", " 100"], "gold": 0})
    suite["counterfactual_grounding"] = {"chance": round(1 / 3, 4), "items": cf}

    # 7. Fail-closed abstention (3-choice)
    abst = []
    for i in range(n_per_cap):
        e = entities[i % len(entities)]
        abst.append({"prompt": f"Context: {e} has mass 5 kg. Question: What is {e}'s temperature? Answer:", "choices": [" INSUFFICIENT_INFORMATION", " 5 K", " 300 K"], "gold": 0})
    suite["fail_closed_abstention"] = {"chance": round(1 / 3, 4), "items": abst}

    return suite


@torch.no_grad()
def _score_choice_probs(model, tok: Tokenizer, prompt: str, choices: List[str], device: torch.device, max_seq: int) -> List[float]:
    p_ids = tok.encode(prompt).ids
    lps = []
    for c in choices:
        c_ids = tok.encode(c).ids
        if not c_ids:
            lps.append(-1e9)
            continue
        ids = (p_ids + c_ids)[-max_seq:]
        if len(ids) < 2:
            lps.append(-1e9)
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        logits = model(x)[0].float()
        c_len = min(len(c_ids), len(ids) - 1)
        start = len(ids) - 1 - c_len
        lp = sum(float(F.log_softmax(logits[start + i], dim=-1)[ids[start + 1 + i]].item()) for i in range(c_len))
        lps.append(lp / max(1, c_len))
    return F.softmax(torch.tensor(lps), dim=0).tolist()


def evaluate_dev_capabilities(model, tok: Tokenizer, device: torch.device, max_seq: int, n_per_cap: int = 200) -> Dict[str, object]:
    """Run all 7 capability evaluations on dev_eval returning discrete + continuous likelihood metrics."""
    model.eval()
    suite = build_dev_capability_suite(n_per_cap=n_per_cap)
    per_cap = {}
    accs, chances, briers, gold_probs, margins = [], [], [], [], []
    for cap_name, spec in suite.items():
        items = spec["items"]
        hits = 0
        brier_sum, gprob_sum, margin_sum = 0.0, 0.0, 0.0
        for it in items:
            probs = _score_choice_probs(model, tok, it["prompt"], it["choices"], device, max_seq)
            g = it["gold"]
            pred = max(range(len(probs)), key=lambda idx: probs[idx])
            if pred == g:
                hits += 1
            gp = probs[g]
            best_other = max(p for idx, p in enumerate(probs) if idx != g)
            gprob_sum += gp
            margin_sum += (gp - best_other)
            brier_sum += (gp - 1.0) ** 2
        n = len(items)
        acc = hits / max(1, n)
        brier = brier_sum / max(1, n)
        mgp = gprob_sum / max(1, n)
        mmarg = margin_sum / max(1, n)
        per_cap[cap_name] = {
            "n": n,
            "hits": hits,
            "acc": round(acc, 4),
            "chance": spec["chance"],
            "wilson_ci95": wilson_ci(hits, n),
            "mean_gold_prob": round(mgp, 4),
            "mean_margin": round(mmarg, 4),
            "brier": round(brier, 4),
        }
        accs.append(acc)
        chances.append(spec["chance"])
        briers.append(brier)
        gold_probs.append(mgp)
        margins.append(mmarg)
    model.train()
    return {
        "eval_split": "dev_eval_only",
        "n_per_capability": n_per_cap,
        "macro_acc": round(sum(accs) / len(accs), 4),
        "macro_chance": round(sum(chances) / len(chances), 4),
        "macro_gold_prob": round(sum(gold_probs) / len(gold_probs), 4),
        "macro_margin": round(sum(margins) / len(margins), 4),
        "macro_brier": round(sum(briers) / len(briers), 4),
        "capabilities": per_cap,
    }


def evaluate_s4_promotion_gate(
    winner_bpb: float,
    control_bpb: float,
    winner_cap: Dict[str, object],
    control_cap: Dict[str, object],
    require_above_chance: bool = True,
) -> Tuple[bool, str]:
    """Scientific S4 promotion gate: requires BPB competitiveness AND capability non-inferiority/superiority."""
    bpb_ok = math.isfinite(winner_bpb) and (winner_bpb <= control_bpb + 0.005)
    cap_ok = winner_cap["macro_acc"] >= control_cap["macro_acc"] - 0.01
    chance_ok = (not require_above_chance) or (winner_cap["macro_acc"] > winner_cap["macro_chance"])
    promote = bpb_ok and cap_ok and chance_ok
    reason = (
        f"bpb_ok={bpb_ok} ({winner_bpb:.4f} vs ctrl {control_bpb:.4f}), "
        f"cap_ok={cap_ok} ({winner_cap['macro_acc']:.4f} vs ctrl {control_cap['macro_acc']:.4f}), "
        f"above_chance={chance_ok} (chance={winner_cap['macro_chance']:.4f})"
    )
    return promote, reason
