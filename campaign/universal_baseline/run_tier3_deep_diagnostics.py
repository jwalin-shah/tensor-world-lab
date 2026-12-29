#!/usr/bin/env python3
"""Universal Baseline Campaign — Tier 3 Deep Capability Diagnostics.

For representative models across the capacity & training spectrum:
  1. Layerwise paired minimal-pair relational probes (exact BoW identity, lex=0.50 guaranteed!)
     with shuffled-label, lexical BoW, and random-feature controls.
  2. Reasoning depth sweep (1, 2, 3, 4, 6 hops directed graph reachability).
  3. Distractor resistance (0, 2, 5 distractor edges/facts).
  4. Paraphrase robustness (3 distinct prompt phrasings of identical underlying world facts).
"""
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, "/Users/jwalinshah/projects/tensor-world-lab/campaign/eval_v2")
from track2_representation import _fit_ridge_binary_probe, effective_rank

BASE_DIR = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/universal_baseline")
OUT_PATH = BASE_DIR / "tier3_deep_diagnostics.json"
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SYLS = ["Vex", "Kor", "Zan", "Mir", "Tal", "Qor", "Bel", "Nyx", "Sol", "Dax", "Fen", "Jor", "Lum", "Pex", "Ryn", "Tav"]


def build_depth_items(hops: int, n: int = 24, seed: int = 42):
    rng = random.Random(seed + hops * 100)
    items = []
    for i in range(n):
        nodes = [f"{SYLS[(i + k) % len(SYLS)]}{k}" for k in range(hops + 2)]
        pos = (i % 2 == 0)
        if pos:
            edges = [f"{nodes[k]}->{nodes[k+1]}" for k in range(hops)]
            edges.append(f"{nodes[hops+1]}->Dead")
        else:
            edges = [f"{nodes[k]}->{nodes[k+1]}" for k in range(max(1, hops - 1))]
            edges.append(f"{nodes[hops+1]}->{nodes[hops]}")
            edges.append(f"{nodes[max(1, hops - 1)]}->Dead")
        rng.shuffle(edges)
        p = f"Edges: {', '.join(edges)}. Is {nodes[hops]} reachable from {nodes[0]}?\nAnswer:"
        items.append({"prompt": p, "choices": [" Yes", " No"], "gold": 0 if pos else 1})
    return items


def build_distractor_items(n_dist: int, n: int = 24, seed: int = 42):
    rng = random.Random(seed + n_dist * 37)
    items = []
    for i in range(n):
        e = f"{SYLS[i % 16]}-{100 + i}"; v = rng.randint(20, 95)
        facts = [f"{e} has mass {v} kg"]
        for d in range(n_dist):
            de = f"{SYLS[(i + d + 1) % 16]}-{200 + i * 10 + d}"
            dv = rng.randint(20, 95)
            while dv == v: dv = rng.randint(20, 95)
            facts.append(f"{de} has mass {dv} kg")
        rng.shuffle(facts)
        opts = [f" {v} kg", f" {v + 11} kg", f" {v - 7} kg"]
        ord_ = rng.sample(range(3), 3)
        items.append({"prompt": f"Records: {'; '.join(facts)}.\nWhat is the mass of {e}?\nAnswer:", "choices": [opts[k] for k in ord_], "gold": ord_.index(0)})
    return items


def build_paraphrase_items(n: int = 20, seed: int = 42):
    rng = random.Random(seed + 777)
    templates = [
        ("direct", "In {w}, {e} orbits in {v} days. What is {e}'s orbital period in {w}?\nAnswer:"),
        ("formal", "According to the log of {w}, the orbital period of {e} is recorded as {v} days. State the orbital period of {e}:\nAnswer:"),
        ("narrative", "Astronomers studying {w} observed that {e} takes exactly {v} days to complete one orbit. How long does one orbit of {e} take?\nAnswer:"),
    ]
    out = {t[0]: [] for t in templates}
    for i in range(n):
        e = f"{SYLS[i % 16]}-{500 + i}"; w = f"ParaWorld-{i}"; v = rng.randint(25, 390)
        opts = [f" {v} days", f" {v + 17} days", f" {v - 12} days", " 365 days"]
        ord_ = rng.sample(range(4), 4)
        for tname, tpl in templates:
            out[tname].append({"prompt": tpl.format(w=w, e=e, v=v), "choices": [opts[k] for k in ord_], "gold": ord_.index(0)})
    return out


@torch.no_grad()
def score_mc_acc(model, tok, items):
    hits = 0
    for it in items:
        p_ids = tok.encode(it["prompt"], add_special_tokens=True)
        lps = []
        for c in it["choices"]:
            c_ids = tok.encode(c, add_special_tokens=False)
            ids = (p_ids + c_ids)[-512:]
            x = torch.tensor([ids[:-1]], device=DEV)
            logits = model(x).logits[0].float()
            k = min(len(c_ids), len(ids) - 1)
            st = len(ids) - 1 - k
            lp = sum(float(F.log_softmax(logits[st + j], dim=-1)[ids[st + 1 + j]].item()) for j in range(k)) / max(1, k)
            lps.append(lp)
        if int(np.argmax(lps)) == it["gold"]:
            hits += 1
    return round(hits / max(1, len(items)), 4)


@torch.no_grad()
def layerwise_minimal_pair_probe(model, tok):
    """Exact BoW-identical minimal pairs across early/mid/final layers."""
    texts, labels, pids = [], [], []
    for i in range(60):
        m1 = f"{SYLS[i % 16]}{i}"; m2 = f"{SYLS[(i + 5) % 16]}{i + 200}"
        texts.append(f"Edges: Start->{m1}, {m1}->End, {m2}->Dead. Query: Reachable(Start, End)?"); labels.append(1); pids.append(i)
        texts.append(f"Edges: Start->{m1}, {m2}->End, {m1}->Dead. Query: Reachable(Start, End)?"); labels.append(0); pids.append(i)
    y = np.array(labels, dtype=np.int64); pids = np.array(pids)
    tr, va = np.where(pids < 45)[0], np.where(pids >= 45)[0]
    rng = np.random.default_rng(42); y_shuf = rng.permutation(y)

    # Probe 4 representative layer depths: 0 (embed), 1/3, 2/3, final
    bow = np.zeros((len(texts), 512), dtype=np.float32)
    layer_vecs = None
    sample_layers = None
    for idx, txt in enumerate(texts):
        ids = tok.encode(txt, add_special_tokens=True)[-128:]
        for tid in ids: bow[idx, tid % 512] += 1.0
        hs = model(torch.tensor([ids], device=DEV), output_hidden_states=True).hidden_states
        if sample_layers is None:
            L = len(hs) - 1
            sample_layers = sorted({0, max(1, L // 3), max(1, (2 * L) // 3), L})
            layer_vecs = {l: [] for l in sample_layers}
        for l in sample_layers:
            layer_vecs[l].append(hs[l][0, -1].float().cpu().numpy())

    p_lex = round(_fit_ridge_binary_probe(bow[tr], y[tr], bow[va], y[va]), 4)
    by_layer = {}
    for l in sample_layers:
        H = np.stack(layer_vecs[l], axis=0)
        H_rand = rng.standard_normal(H.shape).astype(np.float32)
        p_t = round(_fit_ridge_binary_probe(H[tr], y[tr], H[va], y[va]), 4)
        p_s = round(_fit_ridge_binary_probe(H[tr], y_shuf[tr], H[va], y_shuf[va]), 4)
        p_r = round(_fit_ridge_binary_probe(H_rand[tr], y[tr], H_rand[va], y[va]), 4)
        by_layer[f"L{l}"] = {"true": p_t, "lex": p_lex, "shuf": p_s, "rand": p_r, "net": round(p_t - max(p_lex, p_s, p_r), 4), "eff_rank": round(effective_rank(H), 2)}
    return by_layer


def main():
    reps = [
        ("Pythia-70M-step0", "EleutherAI/pythia-70m-deduped", "step0"),
        ("Pythia-70M", "EleutherAI/pythia-70m-deduped", "step143000"),
        ("BabyLM-OPT-125M", "babylm/opt-125m-strict-2023", "main"),
        ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "main"),
        ("MobileLLM-R1-140M-base", "facebook/MobileLLM-R1-140M-base", "main"),
        ("MobileLLM-R1-140M-R1", "facebook/MobileLLM-R1-140M", "main"),
        ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M", "main"),
        ("Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B-Base", "main"),
    ]
    depth_suite = {h: build_depth_items(h) for h in [1, 2, 3, 4, 6]}
    dist_suite = {d: build_distractor_items(d) for d in [0, 2, 5]}
    para_suite = build_paraphrase_items()

    rows = []
    for lbl, repo, rev in reps:
        gc.collect()
        if DEV.type == "mps": torch.mps.empty_cache()
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
        model.eval()
        rec = {
            "id": lbl, "repo": repo, "revision": rev,
            "layerwise_probe": layerwise_minimal_pair_probe(model, tok),
            "reasoning_depth_acc": {f"{h}hop": score_mc_acc(model, tok, depth_suite[h]) for h in [1, 2, 3, 4, 6]},
            "distractor_resistance_acc": {f"d{d}": score_mc_acc(model, tok, dist_suite[d]) for d in [0, 2, 5]},
            "paraphrase_acc": {k: score_mc_acc(model, tok, v) for k, v in para_suite.items()},
            "elapsed_s": round(time.time() - t0, 1),
        }
        rows.append(rec)
        last_l = list(rec["layerwise_probe"].keys())[-1]
        print(
            f"  [T3] {lbl:24s} | probe({last_l})={rec['layerwise_probe'][last_l]['true']:.2f}(net={rec['layerwise_probe'][last_l]['net']:+.2f}) | "
            f"hops 1/3/6={rec['reasoning_depth_acc']['1hop']:.2f}/{rec['reasoning_depth_acc']['3hop']:.2f}/{rec['reasoning_depth_acc']['6hop']:.2f} | "
            f"dist 0/5={rec['distractor_resistance_acc']['d0']:.2f}/{rec['distractor_resistance_acc']['d5']:.2f} | "
            f"para dir/nar={rec['paraphrase_acc']['direct']:.2f}/{rec['paraphrase_acc']['narrative']:.2f}",
            flush=True,
        )
        del model, tok; gc.collect()

    OUT_PATH.write_text(json.dumps(rows, indent=2))
    print(f"Saved Tier 3 diagnostics -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
