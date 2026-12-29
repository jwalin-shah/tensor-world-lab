#!/usr/bin/env python3
"""Points 4 & 5: Extended Topology/Length/Distractor Relational Probes + Controlled Causal Activation Patching.

Point 4:
  - Train linear probe on 2-hop linear chain minimal pairs (exact BoW identity, lex=0.50).
  - Evaluate OOD transfer to:
      (a) unseen entities (same topology),
      (b) unseen path length (3-hop chain),
      (c) unseen topology (diamond + fork-distractor),
      (d) adversarial distractors (4 extra dead-end edges).
  - Compare against lexical BoW, positional token-index, and random-feature controls.

Point 5:
  - Controlled Activation Patching: on paired minimal pairs (x_pos, x_neg), cache residual
    stream h_l(x_pos) at each layer l and patch into x_neg's forward pass at the final query
    token position. Measure exact Δ logit(Yes - No) and flip rate!
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, "/Users/jwalinshah/projects/tensor-world-lab/campaign/eval_v2")
from track2_representation import _fit_ridge_binary_probe

BASE_DIR = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/universal_baseline")
OUT_PATH = BASE_DIR / "diag_probe_and_causal_patching.json"
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

TR_SYLS = ["Vex", "Kor", "Zan", "Mir", "Tal", "Qor", "Bel", "Nyx", "Sol", "Dax", "Fen", "Jor"]
TE_SYLS = ["Ael", "Bryn", "Cael", "Drav", "Eris", "Fael", "Gorn", "Hael", "Ivor", "Jyn", "Kael", "Lyra"]


def make_pairs(kind: str, n_pairs: int, syls):
    texts, labels = [], []
    for i in range(n_pairs):
        a = f"{syls[i % len(syls)]}{i}"
        b = f"{syls[(i + 3) % len(syls)]}{i + 100}"
        c = f"{syls[(i + 6) % len(syls)]}{i + 200}"
        d = f"{syls[(i + 9) % len(syls)]}{i + 300}"
        if kind == "chain2":
            p = f"Edges: Start->{a}, {a}->End, {b}->Dead. Query: Reachable(Start, End)?"
            n = f"Edges: Start->{a}, {b}->End, {a}->Dead. Query: Reachable(Start, End)?"
        elif kind == "chain3":
            p = f"Edges: Start->{a}, {a}->{b}, {b}->End, {c}->Dead. Query: Reachable(Start, End)?"
            n = f"Edges: Start->{a}, {a}->{b}, {c}->End, {b}->Dead. Query: Reachable(Start, End)?"
        elif kind == "diamond_fork":
            p = f"Edges: Start->{a}, Start->{b}, {a}->{c}, {c}->End, {b}->Dead. Query: Reachable(Start, End)?"
            n = f"Edges: Start->{a}, Start->{b}, {a}->Dead, {c}->End, {b}->{a}. Query: Reachable(Start, End)?"
        elif kind == "adv_distractors":
            p = f"Edges: {c}->{d}, Start->{a}, {d}->Dead, {a}->End, {b}->Dead, {b}->{c}. Query: Reachable(Start, End)?"
            n = f"Edges: {c}->{d}, Start->{a}, {d}->Dead, {b}->End, {a}->Dead, {b}->{c}. Query: Reachable(Start, End)?"
        else:
            raise ValueError(kind)
        texts.extend([p, n]); labels.extend([1, 0])
    return texts, np.array(labels, dtype=np.int64)


@torch.no_grad()
def extract_feats(model, tok, texts):
    hs = []
    bow = np.zeros((len(texts), 512), dtype=np.float32)
    pos = np.zeros((len(texts), 64), dtype=np.float32)
    for idx, txt in enumerate(texts):
        ids = tok.encode(txt, add_special_tokens=True)[-64:]
        for p_i, tid in enumerate(ids):
            bow[idx, tid % 512] += 1.0
            pos[idx, p_i] = float(tid % 1000) / 1000.0
        out = model(torch.tensor([ids], device=DEV), output_hidden_states=True)
        hs.append(out.hidden_states[-1][0, -1].float().cpu().numpy())
    return np.stack(hs, axis=0), bow, pos


@torch.no_grad()
def run_causal_patching(model, tok, pairs_texts, n_pairs: int = 20):
    """Patch last-token residual stream from x_pos into x_neg at each transformer layer."""
    yes_id = tok.encode(" Yes", add_special_tokens=False)[0]
    no_id = tok.encode(" No", add_special_tokens=False)[0]

    # Locate transformer block list cleanly across Llama/Qwen/GPTNeoX/OPT
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        layers = model.gpt_neox.layers
    else:
        return {"error": "unsupported_layer_attr"}

    n_layers = len(layers)
    probe_layers = sorted({0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1})

    base_pos_gaps, base_neg_gaps = [], []
    layer_deltas = {l: [] for l in probe_layers}
    layer_flips = {l: 0 for l in probe_layers}

    for i in range(min(n_pairs, len(pairs_texts) // 2)):
        xp = pairs_texts[2 * i] + "\nAnswer:"
        xn = pairs_texts[2 * i + 1] + "\nAnswer:"
        id_p = torch.tensor([tok.encode(xp, add_special_tokens=True)], device=DEV)
        id_n = torch.tensor([tok.encode(xn, add_special_tokens=True)], device=DEV)

        out_p = model(id_p, output_hidden_states=True)
        gap_p = float((out_p.logits[0, -1, yes_id] - out_p.logits[0, -1, no_id]).item())
        base_pos_gaps.append(gap_p)

        out_n = model(id_n, output_hidden_states=False)
        gap_n = float((out_n.logits[0, -1, yes_id] - out_n.logits[0, -1, no_id]).item())
        base_neg_gaps.append(gap_n)

        for l in probe_layers:
            # hidden_states[l+1] is the output of layer l
            src_vec = out_p.hidden_states[l + 1][0, -1, :].detach().clone()

            def _hook(_mod, _inp, out, _sv=src_vec):
                if isinstance(out, tuple):
                    h = out[0].clone()
                    h[0, -1, :] = _sv
                    return (h,) + out[1:]
                h = out.clone()
                h[0, -1, :] = _sv
                return h

            handle = layers[l].register_forward_hook(_hook)
            try:
                patched = model(id_n, output_hidden_states=False)
                gap_patched = float((patched.logits[0, -1, yes_id] - patched.logits[0, -1, no_id]).item())
            finally:
                handle.remove()
            layer_deltas[l].append(gap_patched - gap_n)
            if (gap_n <= 0 and gap_patched > 0) or (gap_n > 0 and gap_patched <= 0):
                layer_flips[l] += 1

    mean_pos = float(np.mean(base_pos_gaps))
    mean_neg = float(np.mean(base_neg_gaps))
    behavioral_sep = mean_pos - mean_neg
    res_layers = {}
    for l in probe_layers:
        md = float(np.mean(layer_deltas[l]))
        res_layers[f"L{l}"] = {
            "mean_delta_logit_yes_minus_no": round(md, 4),
            "flip_rate": round(layer_flips[l] / min(n_pairs, len(pairs_texts) // 2), 4),
            "pct_of_behavioral_gap_restored": round(100.0 * md / behavioral_sep, 1) if abs(behavioral_sep) > 1e-4 else "N/A",
        }
    return {
        "n_pairs": min(n_pairs, len(pairs_texts) // 2),
        "mean_pos_logit_gap": round(mean_pos, 4),
        "mean_neg_logit_gap": round(mean_neg, 4),
        "behavioral_pos_minus_neg_gap": round(behavioral_sep, 4),
        "by_layer": res_layers,
    }


def main():
    tr_txt, tr_y = make_pairs("chain2", 50, TR_SYLS)
    eval_sets = {
        "unseen_entities_chain2": make_pairs("chain2", 30, TE_SYLS),
        "unseen_length_chain3": make_pairs("chain3", 30, TE_SYLS),
        "unseen_topology_diamond": make_pairs("diamond_fork", 30, TE_SYLS),
        "adversarial_distractors": make_pairs("adv_distractors", 30, TE_SYLS),
    }

    models = [
        ("Pythia-70M-step0", "EleutherAI/pythia-70m-deduped", "step0"),
        ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "main"),
        ("MobileLLM-R1-140M-R1", "facebook/MobileLLM-R1-140M", "main"),
        ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M", "main"),
        ("Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B-Base", "main"),
    ]
    rows = []
    rng = np.random.default_rng(42)
    for lbl, repo, rev in models:
        gc.collect()
        if DEV.type == "mps": torch.mps.empty_cache()
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
        model.eval()

        H_tr, bow_tr, pos_tr = extract_feats(model, tok, tr_txt)
        H_tr_rand = rng.standard_normal(H_tr.shape).astype(np.float32)

        ood_probes = {}
        for ename, (et, ey) in eval_sets.items():
            H_ev, bow_ev, pos_ev = extract_feats(model, tok, et)
            H_ev_rand = rng.standard_normal(H_ev.shape).astype(np.float32)
            ood_probes[ename] = {
                "true": round(_fit_ridge_binary_probe(H_tr, tr_y, H_ev, ey), 4),
                "lexical_bow": round(_fit_ridge_binary_probe(bow_tr, tr_y, bow_ev, ey), 4),
                "positional_idx": round(_fit_ridge_binary_probe(pos_tr, tr_y, pos_ev, ey), 4),
                "random_feat": round(_fit_ridge_binary_probe(H_tr_rand, tr_y, H_ev_rand, ey), 4),
            }

        patch_res = run_causal_patching(model, tok, eval_sets["unseen_entities_chain2"][0], n_pairs=20)
        rec = {"id": lbl, "ood_probes": ood_probes, "causal_patching": patch_res, "elapsed_s": round(time.time() - t0, 1)}
        rows.append(rec)
        last_l = list(patch_res.get("by_layer", {}).keys())[-1] if "by_layer" in patch_res else "N/A"
        last_d = patch_res["by_layer"][last_l]["mean_delta_logit_yes_minus_no"] if last_l != "N/A" else "N/A"
        print(
            f"  [P4+P5] {lbl:22s} | chain2={ood_probes['unseen_entities_chain2']['true']:.2f}(lex={ood_probes['unseen_entities_chain2']['lexical_bow']:.2f},pos={ood_probes['unseen_entities_chain2']['positional_idx']:.2f}) "
            f"chain3={ood_probes['unseen_length_chain3']['true']:.2f} diam={ood_probes['unseen_topology_diamond']['true']:.2f} adv={ood_probes['adversarial_distractors']['true']:.2f} | "
            f"patch_gap={patch_res.get('behavioral_pos_minus_neg_gap')} Δ({last_l})={last_d}",
            flush=True,
        )
        del model, tok; gc.collect()

    OUT_PATH.write_text(json.dumps(rows, indent=2))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
