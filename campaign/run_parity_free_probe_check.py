#!/usr/bin/env python3
"""Paired Minimal-Pair Relational Probe (Zero Lexical / Parity Leak Guaranteed).

For every graph pair (mid1, mid2), BOTH the reachable (lbl=1) and unreachable (lbl=0)
versions appear with the EXACT SAME multiset of tokens:
  lbl=1: Edges: Start->{mid1}, {mid1}->End, {mid2}->Dead. Query: Reachable(Start, End)?
  lbl=0: Edges: Start->{mid1}, {mid2}->End, {mid1}->Dead. Query: Reachable(Start, End)?
Train/val split is grouped by pair_id (no entity overlap) and balanced 50/50.
Any bag-of-tokens lexical classifier is mathematically forced to ~0.50 chance!
"""
import gc
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "eval_v2"))
from track2_representation import _fit_ridge_binary_probe, effective_rank

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SYLS = ["Vex", "Kor", "Zan", "Mir", "Tal", "Qor", "Bel", "Nyx", "Sol", "Dax", "Fen", "Jor", "Lum", "Pex", "Ryn", "Tav"]


def build_minimal_pairs(n_pairs: int = 80):
    texts, labels, pair_ids = [], [], []
    for i in range(n_pairs):
        mid1 = f"{SYLS[i % len(SYLS)]}{i}"
        mid2 = f"{SYLS[(i + 5) % len(SYLS)]}{i + 200}"
        texts.append(f"Edges: Start->{mid1}, {mid1}->End, {mid2}->Dead. Query: Reachable(Start, End)?")
        labels.append(1); pair_ids.append(i)
        texts.append(f"Edges: Start->{mid1}, {mid2}->End, {mid1}->Dead. Query: Reachable(Start, End)?")
        labels.append(0); pair_ids.append(i)
    return texts, np.array(labels, dtype=np.int64), np.array(pair_ids, dtype=np.int64)


@torch.no_grad()
def eval_probe(label: str, repo: str, rev: str, texts, y, pair_ids) -> dict:
    gc.collect()
    if DEV.type == "mps": torch.mps.empty_cache()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
    model.eval()
    hs = []
    bow = np.zeros((len(texts), 512), dtype=np.float32)
    for idx, txt in enumerate(texts):
        ids = tok.encode(txt, add_special_tokens=True)[-128:]
        for tid in ids:
            bow[idx, tid % 512] += 1.0
        out = model(torch.tensor([ids], device=DEV), output_hidden_states=True)
        hs.append(out.hidden_states[-1][0, -1].float().cpu().numpy())
    H = np.stack(hs, axis=0)
    # Pair-grouped split: pairs 0..59 train, 60..79 val (zero entity leakage!)
    tr = np.where(pair_ids < 60)[0]
    va = np.where(pair_ids >= 60)[0]
    rng = np.random.default_rng(42)
    y_shuf = rng.permutation(y)
    H_rand = rng.standard_normal(H.shape).astype(np.float32)

    p_true = _fit_ridge_binary_probe(H[tr], y[tr], H[va], y[va])
    p_shuf = _fit_ridge_binary_probe(H[tr], y_shuf[tr], H[va], y_shuf[va])
    p_lex  = _fit_ridge_binary_probe(bow[tr], y[tr], bow[va], y[va])
    p_rf   = _fit_ridge_binary_probe(H_rand[tr], y[tr], H_rand[va], y[va])
    # Verify exact BoW identity between paired examples!
    max_bow_diff = float(np.max(np.abs(bow[0::2] - bow[1::2])))
    del model, tok; gc.collect()
    res = {
        "label": label, "repo": repo, "revision": rev,
        "true_acc": round(p_true, 4), "shuffled_ctrl": round(p_shuf, 4),
        "lexical_bow_ctrl": round(p_lex, 4), "random_feat_ctrl": round(p_rf, 4),
        "true_minus_max_ctrl": round(p_true - max(p_shuf, p_lex, p_rf), 4),
        "max_pair_bow_diff": round(max_bow_diff, 4),
        "eff_rank": round(effective_rank(H), 2),
    }
    print(f"  {label:28s} | true={p_true:.3f} | lex={p_lex:.3f} (bow_diff={max_bow_diff:.1f}) | shuf={p_shuf:.3f} | rand={p_rf:.3f} | net={res['true_minus_max_ctrl']:+.3f}", flush=True)
    return res


def main():
    texts, y, pids = build_minimal_pairs(80)
    models = [
        ("Pythia-70M-step0", "EleutherAI/pythia-70m-deduped", "step0"),
        ("Pythia-70M-final", "EleutherAI/pythia-70m-deduped", "step143000"),
        ("BabyLM-OPT-125M", "babylm/opt-125m-strict-2023", "main"),
        ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "main"),
        ("MobileLLM-R1-140M-pretrain", "facebook/MobileLLM-R1-140M-base", "MobileLLM-R1-140M-pretrain"),
        ("MobileLLM-R1-140M-R1", "facebook/MobileLLM-R1-140M", "main"),
        ("Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B-Base", "main"),
    ]
    out = [eval_probe(l, r, v, texts, y, pids) for l, r, v in models]
    p = Path("campaign/public_v21_parity_free_probe.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p}", flush=True)


if __name__ == "__main__":
    main()
