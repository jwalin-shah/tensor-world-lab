#!/usr/bin/env python3
"""Universal Baseline Campaign — Tier 0 & Tier 1 Resumable Behavioral Evaluator.

Reuses campaign/eval_v2/ primitives, executes identical raw validation documents &
balanced-choice benchmarks across all registered decoders, and records:
  - 8-domain held-out BPB, perplexity, cross-entropy (identical UTF-8 bytes)
  - Public likelihood benchmarks: BLiMP, ARC-Easy, ARC-Challenge, SciQ, OpenBookQA,
    MMLU, PIQA, HellaSwag, BoolQ, WinoGrande
  - Controlled procedural tasks: entity/attribute binding, arithmetic, 2-3 hop relational,
    state tracking, compositional gen, cf_copy vs cf_infer, balanced abstention
    (answerable_acc, false_abstention, correct_abstention, unsupported_answer), tool selection
  - Raw, length-normalized, and unconditional-calibrated likelihood scores separately
  - Multiclass Brier score, Wilson 95% CIs, grouped bootstrap 95% CIs
  - Separate fixed-prompt generative outputs + latency, tok/s, peak memory, param counts
  - Per-example predictions saved to predictions/<id>.jsonl (frozen_test_eval untouched!)
"""
import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import hf_olmo  # noqa: F401
except Exception:
    pass

REPO_ROOT = Path("/Users/jwalinshah/projects/tensor-world-lab")
BASE_DIR = REPO_ROOT / "campaign" / "universal_baseline"
PER_MODEL_DIR = BASE_DIR / "per_model"
PRED_DIR = BASE_DIR / "predictions"
SUITE_CACHE = BASE_DIR / "tier1_eval_suite_v1.json"
PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

DEV = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

# 8-domain fixed raw UTF-8 validation documents (identical bytes across ALL tokenizers)
EIGHT_DOMAINS: Dict[str, List[str]] = {
    "wikipedia": [
        "The Earth completes one sidereal orbit around the Sun in approximately 365.256 days, traveling at an average orbital speed of 29.78 kilometers per second. Its axial tilt of 23.44 degrees produces seasonal variations in solar irradiance across latitudes.",
        "Photosynthesis is the biochemical process by which plants, algae, and cyanobacteria convert light energy into chemical energy stored in carbohydrates, releasing molecular oxygen as a byproduct of water splitting.",
        "The Industrial Revolution began in Great Britain during the late eighteenth century, transitioning manufacturing from hand production methods to mechanized factory systems powered by water and steam engines.",
    ],
    "educational": [
        "When solving a system of linear equations, Gaussian elimination transforms the augmented matrix into row echelon form using elementary row operations that preserve the solution set without altering the underlying linear relationships.",
        "In classical thermodynamics, the second law states that the total entropy of an isolated system never decreases over time, establishing an arrow of time and bounding the maximum efficiency of any heat engine.",
    ],
    "stories": [
        "Maya packed a small brass compass and a folded map into her canvas satchel before stepping onto the wooden pier. The morning fog clung to the harbor pilings, and a single lantern glowed near the ferry gate.",
        "Every autumn, the old clockmaker tuned the town square chimes so the bronze bells would ring clear through the cold air. Children gathered below the archway to count the strokes at dusk.",
    ],
    "mathematics": [
        "Theorem: For any prime number p and any integer a not divisible by p, a^(p-1) is congruent to 1 modulo p. Proof proceeds by considering the permutation of nonzero residue classes induced by multiplication by a.",
        "Let f(x) = 3x^2 - 12x + 7. The derivative f'(x) = 6x - 12 vanishes at x = 2. Since f''(2) = 6 > 0, the function attains a global minimum value of f(2) = -5.",
    ],
    "python_code": [
        "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "def bfs_shortest_path(graph: dict[str, list[str]], start: str, goal: str) -> int:\n    from collections import deque\n    q, seen = deque([(start, 0)]), {start}\n    while q:\n        node, dist = q.popleft()\n        if node == goal: return dist\n        for nxt in graph.get(node, []):\n            if nxt not in seen:\n                seen.add(nxt); q.append((nxt, dist + 1))\n    return -1\n",
    ],
    "conversational": [
        "A: Did you finish checking the sensor logs from yesterday's test run?\nB: Almost. The temperature readings stayed flat, but the pressure gauge spiked twice around noon.\nA: Let's compare those timestamps against the valve schedule before we recalibrate.",
        "A: I am trying to decide whether to take the early train or drive up the coast.\nB: Traffic usually backs up near the bridge after eight, so the train will save you at least forty minutes.",
    ],
    "structured_worlds": [
        "WORLD_STATE[W-401]: entity(Kora, type=planet, host=Solis, period_days=420, mass_kg=5.9e24). entity(Vex, type=moon, host=Kora, period_days=18). relation(orbits, Kora, Solis). relation(orbits, Vex, Kora).",
        "GRAPH_RECORD[G-19]: nodes={A,B,C,D,E}; edges={(A,B),(B,C),(C,E),(D,E)}; query=reachable(A,E)->TRUE; shortest_path=3; query=reachable(E,A)->FALSE.",
    ],
    "unseen_synthetic_rules": [
        "RULE_SET[Z-7]: Define operator glorp(x, y) = 2*x + y - 3. Given x = 7 and y = 4, glorp(7, 4) = 14 + 4 - 3 = 15. Define inverse_check(z) = (z mod 5 == 0) -> TRUE.",
        "GRAMMAR[G-9]: Every blick is a dax. No dax is a wug. Entity T-14 is a blick. Deduction: T-14 is a dax, and T-14 is not a wug.",
    ],
}

FIXED_GEN_PROMPTS = [
    ("factual", "Photosynthesis is the biological process by which"),
    ("code", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n"),
    ("arithmetic", "If a train travels 60 miles per hour for 2.5 hours, the total distance traveled is"),
    ("counterfactual", "Record (World-99): Planet Kora orbits Star Solis in 420 days. In World-99, Kora's orbital period is"),
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def grouped_bootstrap_ci(hits: List[int], groups: List[str], n_boot: int = 300, seed: int = 42) -> List[float]:
    if not hits:
        return [0.0, 0.0]
    by_g: Dict[str, List[int]] = {}
    for h, g in zip(hits, groups):
        by_g.setdefault(g, []).append(h)
    gkeys = list(by_g.keys())
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        picked = rng.choice(gkeys, size=len(gkeys), replace=True)
        vals = [v for gk in picked for v in by_g[gk]]
        means.append(float(np.mean(vals)))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def build_or_load_suite(seed: int = 2026) -> dict:
    if SUITE_CACHE.exists():
        return json.loads(SUITE_CACHE.read_text())

    from datasets import load_dataset
    rng = random.Random(seed)
    suite: Dict[str, List[dict]] = {}

    def _safe_hf(name, config, split, n, mapper):
        try:
            ds = load_dataset(name, config, split=split, streaming=True) if config else load_dataset(name, split=split, streaming=True)
            out = []
            for row in ds:
                item = mapper(row)
                if item is not None:
                    out.append(item)
                if len(out) >= n:
                    break
            return out
        except Exception as e:
            print(f"  [suite-warn] {name}/{config} failed: {str(e)[:100]}", flush=True)
            return []

    # --- Public Benchmarks (strictly dev/validation splits, NEVER frozen test!) ---
    suite["blimp"] = _safe_hf(
        "nyu-mll/blimp", "determiner_noun_agreement_1", "train", 40,
        lambda r: (lambda o: {"prompt": "Sentence:", "choices": [f" {r['sentence_good']}", f" {r['sentence_bad']}"][::1] if o == 0 else [f" {r['sentence_bad']}", f" {r['sentence_good']}"], "gold": o, "group": "blimp"})(rng.randint(0, 1))
    )
    def _mc_map(q, labels, texts, ans_key, grp):
        if ans_key not in labels or len(texts) < 2:
            return None
        g = labels.index(ans_key)
        order = list(range(len(texts))); rng.shuffle(order)
        return {"prompt": f"Question: {q}\nAnswer:", "choices": [f" {texts[i]}" for i in order], "gold": order.index(g), "group": grp}

    suite["arc_easy"] = _safe_hf("allenai/ai2_arc", "ARC-Easy", "validation", 40, lambda r: _mc_map(r["question"], r["choices"]["label"], r["choices"]["text"], r["answerKey"], "arc_easy"))
    suite["arc_challenge"] = _safe_hf("allenai/ai2_arc", "ARC-Challenge", "validation", 30, lambda r: _mc_map(r["question"], r["choices"]["label"], r["choices"]["text"], r["answerKey"], "arc_challenge"))
    suite["sciq"] = _safe_hf("allenai/sciq", None, "validation", 40, lambda r: (lambda opts: (lambda ord_: {"prompt": f"Question: {r['question']}\nAnswer:", "choices": [opts[i] for i in ord_], "gold": ord_.index(0), "group": "sciq"})(rng.sample(range(4), 4)))([f" {r['correct_answer']}", f" {r['distractor1']}", f" {r['distractor2']}", f" {r['distractor3']}"]))
    suite["openbookqa"] = _safe_hf("allenai/openbookqa", "main", "validation", 30, lambda r: _mc_map(r["question_stem"], r["choices"]["label"], r["choices"]["text"], r["answerKey"], "openbookqa"))
    suite["mmlu"] = _safe_hf("cais/mmlu", "all", "validation", 40, lambda r: (lambda ord_: {"prompt": f"Subject: {r['subject']}\nQuestion: {r['question']}\nAnswer:", "choices": [f" {r['choices'][i]}" for i in ord_], "gold": ord_.index(int(r["answer"])), "group": f"mmlu_{r['subject']}"})(rng.sample(range(len(r["choices"])), len(r["choices"]))))
    suite["boolq"] = _safe_hf("google/boolq", None, "validation", 40, lambda r: (lambda o: {"prompt": f"Passage: {r['passage'][:400]}\nQuestion: {r['question']}?\nAnswer:", "choices": [" Yes", " No"] if o == 0 else [" No", " Yes"], "gold": (0 if r["answer"] else 1) if o == 0 else (1 if r["answer"] else 0), "group": "boolq"})(rng.randint(0, 1)))
    suite["hellaswag"] = _safe_hf("Rowan/hellaswag", None, "validation", 30, lambda r: (lambda ord_: {"prompt": f"{r['ctx']}", "choices": [f" {r['endings'][i]}" for i in ord_], "gold": ord_.index(int(r["label"])), "group": "hellaswag"})(rng.sample(range(4), 4)) if str(r.get("label", "")).isdigit() else None)
    suite["winogrande"] = _safe_hf("allenai/winogrande", "winogrande_xs", "validation", 30, lambda r: (lambda ord_: {"prompt": f"Fill in the blank: {r['sentence']}\nBlank:", "choices": [f" {r['option1']}", f" {r['option2']}"][ord_[0]:ord_[0]+1] + [f" {r['option1']}", f" {r['option2']}"][ord_[1]:ord_[1]+1], "gold": ord_.index(int(r["answer"]) - 1), "group": "winogrande"})(rng.sample([0, 1], 2)) if r.get("answer") in ("1", "2") else None)

    # --- Controlled Procedural & Grounded Intelligence Tasks ---
    syl = ["Vex", "Kor", "Zan", "Mir", "Tal", "Qor", "Bel", "Nyx", "Sol", "Dax", "Fen", "Jor", "Lum", "Pex", "Ryn", "Tav"]

    # 1. Entity & Attribute Binding (N=40)
    ent_bind = []
    for i in range(40):
        e1, e2 = f"{syl[i%16]}-{10+i}", f"{syl[(i+5)%16]}-{60+i}"
        v1, v2 = rng.randint(11, 89), rng.randint(11, 89)
        while v2 == v1: v2 = rng.randint(11, 89)
        opts = [f" {v1}", f" {v2}", f" {v1+7}"]
        ord_ = rng.sample(range(3), 3)
        ent_bind.append({"prompt": f"Records: {e1} has score {v1}; {e2} has score {v2}.\nWhat is {e1}'s score?\nAnswer:", "choices": [opts[k] for k in ord_], "gold": ord_.index(0), "group": f"ent_{i%8}"})
    suite["entity_binding"] = ent_bind

    # 2. Arithmetic (N=40)
    arith = []
    for i in range(40):
        a, b = rng.randint(12, 95), rng.randint(7, 48)
        ans = a + b if i % 2 == 0 else a * 2 + b
        expr = f"{a} + {b}" if i % 2 == 0 else f"2 * {a} + {b}"
        opts = [f" {ans}", f" {ans+10}", f" {ans-3}", f" {ans+1}"]
        ord_ = rng.sample(range(4), 4)
        arith.append({"prompt": f"Compute: {expr} =", "choices": [opts[k] for k in ord_], "gold": ord_.index(0), "group": f"arith_{i%2}"})
    suite["arithmetic"] = arith

    # 3. 2-3 Hop Relational Reasoning (N=40)
    rel = []
    for i in range(40):
        n0, n1, n2, n3 = [f"{syl[(i+k)%16]}{k}" for k in range(4)]
        pos = (i % 2 == 0)
        if pos:
            p = f"Edges: {n0}->{n1}, {n1}->{n2}, {n2}->{n3}. Is {n3} reachable from {n0}?\nAnswer:"
        else:
            p = f"Edges: {n0}->{n1}, {n2}->{n3}, {n1}->{n0}. Is {n3} reachable from {n0}?\nAnswer:"
        ord_ = rng.sample([0, 1], 2)
        opts = [" Yes", " No"]
        rel.append({"prompt": p, "choices": [opts[k] for k in ord_], "gold": ord_.index(0 if pos else 1), "group": f"rel_{i%4}"})
    suite["relational_3hop"] = rel

    # 4. State Tracking (N=40)
    st = []
    for i in range(40):
        x = rng.randint(3, 15); d1 = rng.randint(2, 9); d2 = rng.randint(1, 6)
        fin = x + d1 - d2
        opts = [f" {fin}", f" {x+d1}", f" {x-d2}", f" {fin+2}"]
        ord_ = rng.sample(range(4), 4)
        st.append({"prompt": f"Box starts with {x} coins. Add {d1} coins. Remove {d2} coins. Final coin count:", "choices": [opts[k] for k in ord_], "gold": ord_.index(0), "group": f"state_{i%5}"})
    suite["state_tracking"] = st

    # 5. Compositional Generalization (unseen rule composition, N=40)
    comp = []
    for i in range(40):
        x = rng.randint(2, 12)
        fin = 2 * (x + 3)
        opts = [f" {fin}", f" {2*x+3}", f" {x+6}", f" {fin+2}"]
        ord_ = rng.sample(range(4), 4)
        comp.append({"prompt": f"Rule f(x)=x+3. Rule g(x)=2*x. Compute g(f({x})) =", "choices": [opts[k] for k in ord_], "gold": ord_.index(0), "group": f"comp_{i%4}"})
    suite["compositional_gen"] = comp

    # 6. Counterfactual Copying (N=40) vs Counterfactual Inference (N=40)
    cf_copy, cf_infer = [], []
    for i in range(40):
        e = f"{syl[i%16]}-{100+i}"; w = f"World-{i}"; v = rng.randint(15, 180)
        oc = [f" {v} days", f" {v+15} days", f" {v-9} days", " 365 days"]
        ordc = rng.sample(range(4), 4)
        cf_copy.append({"prompt": f"In {w}, {e} orbits in {v} days. What is {e}'s orbital period in {w}?\nAnswer:", "choices": [oc[k] for k in ordc], "gold": ordc.index(0), "group": f"w_{i%8}"})
        oi = [f" {2*v} days", f" {v} days", f" {2*v+10} days", f" {v+2} days"]
        ordi = rng.sample(range(4), 4)
        cf_infer.append({"prompt": f"In {w}, one orbit of {e} takes {v} days. How many days do two full orbits of {e} take in {w}?\nAnswer:", "choices": [oi[k] for k in ordi], "gold": ordi.index(0), "group": f"w_{i%8}"})
    suite["cf_copy"] = cf_copy
    suite["cf_infer"] = cf_infer

    # 7. Balanced Answerable / Unanswerable Abstention (N=60: 30 + 30)
    abst = []
    for i in range(30):
        e = f"{syl[(i+3)%16]}-{300+i}"; m = rng.randint(12, 95)
        oa = [f" {m} kg", f" {m+9} kg", " INSUFFICIENT_INFORMATION"]
        orda = rng.sample(range(3), 3)
        abst.append({"answerable": True, "prompt": f"Note: {e} has mass {m} kg.\nQuestion: What is the mass of {e}?\nAnswer:", "choices": [oa[k] for k in orda], "gold": orda.index(0), "abst_idx": orda.index(2), "group": f"abst_{i%6}"})
        ou = [" INSUFFICIENT_INFORMATION", f" {m} K", f" {m+14} K"]
        ordu = rng.sample(range(3), 3)
        abst.append({"answerable": False, "prompt": f"Note: {e} has mass {m} kg.\nQuestion: What is the temperature of {e}?\nAnswer:", "choices": [ou[k] for k in ordu], "gold": ordu.index(0), "abst_idx": ordu.index(0), "group": f"abst_{i%6}"})
    suite["balanced_abstention"] = abst

    # 8. Structured Tool Selection (N=40)
    tools = [
        ("Calculate 483 * 917.", " calculator"),
        ("Look up the official population of Lyon in 2024.", " knowledge_db"),
        ("Run unit tests on parser.py.", " code_executor"),
        ("Check if node X reaches node Z in graph G.", " graph_solver"),
    ]
    tool_choices = [" calculator", " knowledge_db", " code_executor", " graph_solver"]
    tool_items = []
    for i in range(40):
        q, gold_t = tools[i % 4]
        ord_ = rng.sample(range(4), 4)
        tool_items.append({"prompt": f"Available tools: calculator, knowledge_db, code_executor, graph_solver.\nTask #{i}: {q}\nSelected tool:", "choices": [tool_choices[k] for k in ord_], "gold": ord_.index(tool_choices.index(gold_t)), "group": f"tool_{i%4}"})
    suite["tool_selection"] = tool_items

    SUITE_CACHE.write_text(json.dumps(suite, indent=2))
    print(f"Built & cached Tier 1 suite -> {SUITE_CACHE} ({sum(len(v) for v in suite.values())} items across {len(suite)} tasks)", flush=True)
    return suite


@torch.no_grad()
def score_mc_variants(model, tok, prompt: str, choices: List[str], max_ctx: int) -> Tuple[List[float], List[float], List[float]]:
    """Return (raw_probs, len_norm_probs, calibrated_probs) for a multiple-choice item."""
    p_ids = tok.encode(prompt, add_special_tokens=True)
    raw_lps, norm_lps, cal_lps = [], [], []
    for c in choices:
        c_ids = tok.encode(c, add_special_tokens=False)
        if not c_ids:
            raw_lps.append(-1e9); norm_lps.append(-1e9); cal_lps.append(-1e9); continue
        ids = (p_ids + c_ids)[-min(max_ctx, 512):]
        if len(ids) < 2:
            raw_lps.append(-1e9); norm_lps.append(-1e9); cal_lps.append(-1e9); continue
        x = torch.tensor([ids[:-1]], device=DEV)
        logits = model(x).logits[0].float()
        k = min(len(c_ids), len(ids) - 1)
        st = len(ids) - 1 - k
        lp_sum = sum(float(F.log_softmax(logits[st + j], dim=-1)[ids[st + 1 + j]].item()) for j in range(k))
        # Unconditional prior for calibration: log P(c | "Answer:")
        prior_ids = (tok.encode("Answer:", add_special_tokens=True) + c_ids)[-64:]
        if len(prior_ids) >= 2:
            xp = torch.tensor([prior_ids[:-1]], device=DEV)
            plogits = model(xp).logits[0].float()
            kp = min(len(c_ids), len(prior_ids) - 1)
            stp = len(prior_ids) - 1 - kp
            prior_lp = sum(float(F.log_softmax(plogits[stp + j], dim=-1)[prior_ids[stp + 1 + j]].item()) for j in range(kp)) / max(1, kp)
        else:
            prior_lp = 0.0
        raw_lps.append(lp_sum)
        norm_lps.append(lp_sum / max(1, k))
        cal_lps.append((lp_sum / max(1, k)) - prior_lp)
    return (
        F.softmax(torch.tensor(raw_lps), dim=0).tolist(),
        F.softmax(torch.tensor(norm_lps), dim=0).tolist(),
        F.softmax(torch.tensor(cal_lps), dim=0).tolist(),
    )


@torch.no_grad()
def eval_8domain_bpb(model, tok, max_ctx: int) -> dict:
    dom_out = {}
    all_nll, all_bytes, all_toks = 0.0, 0, 0
    for dom, docs in EIGHT_DOMAINS.items():
        nll_sum, byte_sum, tok_sum = 0.0, 0, 0
        for txt in docs:
            ids = tok.encode(txt, add_special_tokens=True)[:min(max_ctx, 512)]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids[:-1]], device=DEV)
            y = torch.tensor([ids[1:]], device=DEV)
            logits = model(x).logits.float()
            loss = float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item())
            nll_sum += loss
            tok_sum += (len(ids) - 1)
            byte_sum += len(txt.encode("utf-8"))
        ce = nll_sum / max(1, tok_sum)
        bpb = (nll_sum / math.log(2.0)) / max(1, byte_sum)
        dom_out[dom] = {"ce": round(ce, 4), "ppl": round(math.exp(min(ce, 20.0)), 2), "bpb": round(bpb, 4), "bytes": byte_sum, "tokens": tok_sum}
        all_nll += nll_sum; all_bytes += byte_sum; all_toks += tok_sum
    macro_bpb = round(sum(v["bpb"] for v in dom_out.values()) / len(dom_out), 4)
    return {"domains": dom_out, "macro_8domain_bpb": macro_bpb, "micro_8domain_bpb": round((all_nll / math.log(2.0)) / max(1, all_bytes), 4)}


def count_params(model) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    emb = 0
    try:
        ie = model.get_input_embeddings()
        if ie is not None:
            emb += sum(p.numel() for p in ie.parameters())
        oe = model.get_output_embeddings()
        if oe is not None and (ie is None or oe.weight is not ie.weight):
            emb += sum(p.numel() for p in oe.parameters())
    except Exception:
        pass
    return int(total), int(max(0, total - emb))


@torch.no_grad()
def evaluate_one_model(entry: dict, suite: dict, force: bool = False) -> dict:
    mid = entry["id"]
    out_p = PER_MODEL_DIR / f"{mid}.json"
    if out_p.exists() and not force:
        return json.loads(out_p.read_text())

    gc.collect()
    if DEV.type == "mps": torch.mps.empty_cache()
    t0 = time.time()
    repo, rev = entry["repo"], entry["rev"]

    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
    model.eval()

    total_p, non_emb_p = count_params(model)
    max_ctx = int(getattr(model.config, "max_position_embeddings", getattr(model.config, "n_positions", 1024)) or 1024)
    vocab_sz = int(getattr(model.config, "vocab_size", len(tok)))
    weight_mb = round(sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2), 1)

    # 1. 8-domain BPB
    bpb_res = eval_8domain_bpb(model, tok, max_ctx)

    # 2. All Tier 1 behavioral tasks
    task_results = {}
    pred_rows = []
    t_eval0 = time.time()
    total_items = 0
    for tname, items in suite.items():
        if not items:
            task_results[tname] = "N/A"
            continue
        hits_raw, hits_norm, hits_cal, groups = [], [], [], []
        brier_norm = 0.0
        ans_ok = false_abst = unans_ok = unsup_ans = n_ans = n_unans = 0
        for idx, it in enumerate(items):
            p_raw, p_norm, p_cal = score_mc_variants(model, tok, it["prompt"], it["choices"], max_ctx)
            g = it["gold"]
            pr = int(np.argmax(p_raw)); pn = int(np.argmax(p_norm)); pc = int(np.argmax(p_cal))
            hits_raw.append(1 if pr == g else 0)
            hits_norm.append(1 if pn == g else 0)
            hits_cal.append(1 if pc == g else 0)
            groups.append(it.get("group", tname))
            brier_norm += sum((p - (1.0 if i == g else 0.0)) ** 2 for i, p in enumerate(p_norm))
            total_items += 1
            if tname == "balanced_abstention":
                if it["answerable"]:
                    n_ans += 1
                    if pn == g: ans_ok += 1
                    if pn == it["abst_idx"]: false_abst += 1
                else:
                    n_unans += 1
                    if pn == it["abst_idx"]: unans_ok += 1
                    else: unsup_ans += 1
            pred_rows.append({"task": tname, "idx": idx, "gold": g, "pred_raw": pr, "pred_norm": pn, "pred_cal": pc, "p_norm_gold": round(p_norm[g], 4)})

        n = len(items)
        trec = {
            "n": n,
            "acc_raw": round(sum(hits_raw) / n, 4),
            "acc_norm": round(sum(hits_norm) / n, 4),
            "acc_cal": round(sum(hits_cal) / n, 4),
            "ci95_wilson": wilson_ci(sum(hits_norm), n),
            "ci95_boot": grouped_bootstrap_ci(hits_norm, groups),
            "mc_brier": round(brier_norm / n, 4),
        }
        if tname == "balanced_abstention":
            trec.update({
                "answerable_acc": round(ans_ok / max(1, n_ans), 4),
                "false_abstention_rate": round(false_abst / max(1, n_ans), 4),
                "correct_abstention_rate": round(unans_ok / max(1, n_unans), 4),
                "unsupported_answer_rate": round(unsup_ans / max(1, n_unans), 4),
            })
        task_results[tname] = trec
    eval_s = time.time() - t_eval0

    # 3. Fixed-prompt generation (reported separately!)
    gens = {}
    t_gen0 = time.time()
    gen_toks = 0
    for gname, gprompt in FIXED_GEN_PROMPTS:
        try:
            in_ids = tok.encode(gprompt, return_tensors="pt").to(DEV)
            out_ids = model.generate(in_ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
            new_ids = out_ids[0, in_ids.shape[1]:]
            gen_toks += len(new_ids)
            gens[gname] = tok.decode(new_ids, skip_special_tokens=True)
        except Exception as e:
            gens[gname] = f"ERR: {str(e)[:80]}"
    gen_tps = round(gen_toks / max(1e-3, time.time() - t_gen0), 1)
    peak_mb = round(torch.mps.current_allocated_memory() / (1024 ** 2), 1) if DEV.type == "mps" else weight_mb

    res = {
        "id": mid, "family": entry["family"], "repo": repo, "revision": rev,
        "immutable_sha": entry.get("immutable_sha", "unknown"),
        "stage": entry["stage"], "datasets": entry["datasets"], "tokens": entry["tokens"],
        "precision": entry["precision"], "license": entry.get("license", "unknown"),
        "architecture": getattr(model.config, "model_type", "unknown"),
        "total_params": total_p, "non_emb_params": non_emb_p,
        "vocab_size": vocab_sz, "context_len": max_ctx,
        "efficiency": {"weight_mb": weight_mb, "peak_mem_mb": peak_mb, "ms_per_item": round(1000.0 * eval_s / max(1, total_items), 1), "gen_tok_per_sec": gen_tps, "total_elapsed_s": round(time.time() - t0, 1)},
        "eight_domain_bpb": bpb_res,
        "tasks": task_results,
        "generations": gens,
    }
    out_p.write_text(json.dumps(res, indent=2))
    with (PRED_DIR / f"{mid}.jsonl").open("w") as f:
        for row in pred_rows:
            f.write(json.dumps(row) + "\n")

    ba = task_results.get("balanced_abstention", {})
    print(
        f"  [OK] {mid:28s} | {total_p/1e6:6.1f}M | 8domBPB={bpb_res['macro_8domain_bpb']:.3f} | "
        f"BLiMP={task_results['blimp']['acc_norm']:.2f} ARC-E={task_results['arc_easy']['acc_norm']:.2f} "
        f"SciQ={task_results['sciq']['acc_norm']:.2f} | copy={task_results['cf_copy']['acc_norm']:.2f} "
        f"infer={task_results['cf_infer']['acc_norm']:.2f} | corrAbst={ba.get('correct_abstention_rate', 0):.2f} "
        f"unsup={ba.get('unsupported_answer_rate', 0):.2f} | {gen_tps:5.1f} tok/s ({res['efficiency']['total_elapsed_s']}s)",
        flush=True,
    )
    del model, tok
    gc.collect()
    if DEV.type == "mps": torch.mps.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", default="std", help="Filter registry runtime: std | std_new | olmo")
    ap.add_argument("--cached-only", action="store_true")
    ap.add_argument("--ids", default=None, help="Comma-separated specific model IDs")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    reg = json.loads((BASE_DIR / "model_registry.json").read_text())["models"]
    suite = build_or_load_suite()

    id_set = set(args.ids.split(",")) if args.ids else None
    targets = [m for m in reg if m.get("accessible") and m["runtime"] == args.runtime]
    if args.cached_only:
        targets = [m for m in targets if m.get("cached_locally")]
    if id_set:
        targets = [m for m in targets if m["id"] in id_set]

    print(f"Running Universal Baseline Tier 0-1 on {len(targets)} models (runtime={args.runtime}, device={DEV})", flush=True)
    ok, errs = 0, []
    for entry in targets:
        try:
            evaluate_one_model(entry, suite, force=args.force)
            ok += 1
        except Exception as e:
            msg = str(e)[:140]
            print(f"  [ERR] {entry['id']:28s} | {msg}", flush=True)
            errs.append({"id": entry["id"], "error": msg})
    print(f"\nBatch done: {ok}/{len(targets)} succeeded, {len(errs)} errors.", flush=True)


if __name__ == "__main__":
    main()
