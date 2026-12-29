#!/usr/bin/env python3
"""Track 5: Learnability Analysis (10 / 100 / 1,000 / 10,000 Verified Examples Adaptation Probe).

Teaches identical novel verifiable capabilities to checkpoints at different pretraining stages
and measures:
  1. Adaptation accuracy on held-out in-distribution novel examples
  2. Retention (dev_edu_bpb delta before vs. after adaptation — measures catastrophic forgetting)
  3. Out-of-distribution (OOD) unseen-entity / unseen-composition transfer
"""
import copy
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_v2_harness import _score_item_probs, wilson_ci
from twl_trainer import evaluate_bpb


def generate_novel_rule_dataset(n_train: int, n_id_eval: int = 40, n_ood_eval: int = 40, seed: int = 777) -> Dict[str, List[dict]]:
    """Novel verifiable symbolic operator `op_z(a, b) = (2*a + b) mod 19` with disjoint OOD operands."""
    rng = random.Random(seed)
    def make_item(a, b):
        ans = (2 * a + b) % 19
        d1, d2 = (ans + 3) % 19, (ans + 7) % 19
        opts = [f" {ans}", f" {d1}", f" {d2}"]
        order = [0, 1, 2]; rng.shuffle(order)
        return {
            "text": f"Rule op_z(a,b): a={a}, b={b} => {ans}",
            "prompt": f"Rule op_z(a,b): a={a}, b={b} =>",
            "choices": [opts[i] for i in order],
            "gold": order.index(0),
        }
    train = [make_item(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n_train)]
    id_eval = [make_item(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n_id_eval)]
    # OOD: strictly unseen larger operands (10..18)
    ood_eval = [make_item(rng.randint(10, 18), rng.randint(10, 18)) for _ in range(n_ood_eval)]
    return {"train": train, "id_eval": id_eval, "ood_eval": ood_eval}


def run_learnability_probe(
    model,
    tok: Tokenizer,
    dev_tokens: np.ndarray,
    dev_raw_utf8_bytes: int,
    device: torch.device,
    max_seq: int = 128,
    budgets: Tuple[int, ...] = (10, 100),
    lr: float = 1e-4,
    steps_per_budget: int = 20,
) -> Dict[str, object]:
    """Evaluate zero-shot -> adapted accuracy, dev BPB retention, and OOD transfer across example budgets."""
    base_state = copy.deepcopy(model.state_dict())
    base_bpb = evaluate_bpb(model, dev_tokens, dev_raw_utf8_bytes, max_seq, device, max_batches=16)

    def _eval_split(m, items):
        m.eval()
        hits = 0
        for it in items:
            probs = _score_item_probs(m, tok, it["prompt"], it["choices"], device, max_seq)
            if max(range(len(probs)), key=lambda i: probs[i]) == it["gold"]:
                hits += 1
        return {"hits": hits, "n": len(items), "acc": round(hits / max(1, len(items)), 4), "wilson_ci95": wilson_ci(hits, len(items))}

    results = {}
    for n_ex in budgets:
        model.load_state_dict(base_state)
        ds = generate_novel_rule_dataset(n_train=n_ex, n_id_eval=30, n_ood_eval=30)
        pre_id = _eval_split(model, ds["id_eval"])
        pre_ood = _eval_split(model, ds["ood_eval"])

        # Fine-tune on n_ex verified examples
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        encoded = [tok.encode(it["text"]).ids[-max_seq:] for it in ds["train"]]
        for st in range(steps_per_budget):
            seq = encoded[st % len(encoded)]
            if len(seq) < 2:
                continue
            x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([seq[1:]], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        post_id = _eval_split(model, ds["id_eval"])
        post_ood = _eval_split(model, ds["ood_eval"])
        post_bpb = evaluate_bpb(model, dev_tokens, dev_raw_utf8_bytes, max_seq, device, max_batches=16)
        results[f"n_{n_ex}"] = {
            "pre_id": pre_id,
            "post_id": post_id,
            "id_gain": round(post_id["acc"] - pre_id["acc"], 4),
            "pre_ood": pre_ood,
            "post_ood": post_ood,
            "ood_gain": round(post_ood["acc"] - pre_ood["acc"], 4),
            "base_dev_bpb": round(base_bpb, 4),
            "post_dev_bpb": round(post_bpb, 4),
            "bpb_forgetting_delta": round(post_bpb - base_bpb, 4),
        }

    model.load_state_dict(base_state)
    return {"budgets_tested": list(budgets), "results": results}
