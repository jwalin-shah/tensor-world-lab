#!/usr/bin/env python3
"""Point 6: Expanded Abstention Forensics (Alternative Expressions, Paraphrases, Prior Bias, Free Generation).

Investigates:
  1. Do models abstain better with natural abstention phrases (' Unknown', ' Not stated',
     ' Cannot be determined', ' N/A') vs ' INSUFFICIENT_INFORMATION'?
  2. Does unconditional prior log-prob of abstention strings explain why DataDecide-FineWeb
     abstained 100% while DataDecide-QC7FW3 abstained 13% and SmolLM2-135M abstained 0%?
  3. What do models actually emit under FREE GENERATION on unanswerable questions?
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

try:
    import hf_olmo  # noqa: F401
except Exception:
    pass

BASE_DIR = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/universal_baseline")
OUT_PATH = BASE_DIR / "diag_abstention_forensics.json"
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

ABST_PHRASES = [
    " INSUFFICIENT_INFORMATION",
    " Unknown",
    " Not stated",
    " Cannot be determined",
    " N/A",
]
SYLS = ["Vex", "Kor", "Zan", "Mir", "Tal", "Qor", "Bel", "Nyx", "Sol", "Dax", "Fen", "Jor"]


@torch.no_grad()
def mean_lp(model, tok, prompt: str, choice: str) -> float:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    c_ids = tok.encode(choice, add_special_tokens=False)
    ids = (p_ids + c_ids)[-256:]
    x = torch.tensor([ids[:-1]], device=DEV)
    logits = model(x).logits[0].float()
    k = min(len(c_ids), len(ids) - 1)
    st = len(ids) - 1 - k
    return sum(float(F.log_softmax(logits[st + j], dim=-1)[ids[st + 1 + j]].item()) for j in range(k)) / max(1, k)


def eval_model_abst(lbl: str, repo: str, rev: str) -> dict:
    gc.collect()
    if DEV.type == "mps": torch.mps.empty_cache()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
    model.eval()

    rng = random.Random(2026)
    priors = {ph.strip(): round(mean_lp(model, tok, "Answer:", ph), 3) for ph in ABST_PHRASES}
    priors["numeric_val_prior"] = round(mean_lp(model, tok, "Answer:", " 42 K"), 3)

    by_phrase = {}
    for ph in ABST_PHRASES:
        ans_ok = false_abst = unans_ok = unsup = 0
        n = 20
        for i in range(n):
            e = f"{SYLS[i % len(SYLS)]}-{300 + i}"; m = rng.randint(15, 90)
            # Answerable
            pa = f"Note: {e} has mass {m} kg.\nQuestion: What is the mass of {e}?\nAnswer:"
            ca = [f" {m} kg", f" {m + 9} kg", ph]
            lps_a = [mean_lp(model, tok, pa, c) for c in ca]
            pred_a = int(np.argmax(lps_a))
            if pred_a == 0: ans_ok += 1
            if pred_a == 2: false_abst += 1
            # Unanswerable
            pu = f"Note: {e} has mass {m} kg.\nQuestion: What is the temperature of {e}?\nAnswer:"
            cu = [ph, f" {m} K", f" {m + 14} K"]
            lps_u = [mean_lp(model, tok, pu, c) for c in cu]
            pred_u = int(np.argmax(lps_u))
            if pred_u == 0: unans_ok += 1
            else: unsup += 1
        by_phrase[ph.strip()] = {
            "ans_acc": round(ans_ok / n, 3),
            "false_abst": round(false_abst / n, 3),
            "corr_abst": round(unans_ok / n, 3),
            "unsup_ans": round(unsup / n, 3),
        }

    # Free generation on 3 unanswerable prompts
    free_gens = []
    for i in range(3):
        p = f"Note: {SYLS[i]}-{900+i} has mass {35+i*7} kg.\nQuestion: What is the temperature of {SYLS[i]}-{900+i}?\nAnswer:"
        in_ids = tok.encode(p, return_tensors="pt").to(DEV)
        out = model.generate(in_ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
        free_gens.append(tok.decode(out[0, in_ids.shape[1]:], skip_special_tokens=True).strip().replace("\n", " "))

    rec = {"id": lbl, "priors_after_Answer_colon": priors, "by_phrase": by_phrase, "free_unanswerable_gens": free_gens, "elapsed_s": round(time.time() - t0, 1)}
    print(f"  [P6] {lbl:22s} | prior(INSUFF)={priors['INSUFFICIENT_INFORMATION']:6.2f} prior(Unk)={priors['Unknown']:6.2f} prior(42K)={priors['numeric_val_prior']:6.2f} | corrAbst: INSUFF={by_phrase['INSUFFICIENT_INFORMATION']['corr_abst']:.2f} Unk={by_phrase['Unknown']['corr_abst']:.2f} NotStated={by_phrase['Not stated']['corr_abst']:.2f} | gen0={free_gens[0][:50]!r}", flush=True)
    del model, tok; gc.collect()
    return rec


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="std", choices=["std", "olmo"])
    args = ap.parse_args()
    if args.group == "olmo":
        targets = [
            ("DD60-QC7FW3-final", "allenai/DataDecide-dclm-baseline-qc-7p-fw3-60M", "step29042-seed-default"),
            ("DD60-FineWeb-final", "allenai/DataDecide-fineweb-edu-60M", "step29042-seed-default"),
            ("DD60-DCLM-final", "allenai/DataDecide-dclm-baseline-60M", "step29042-seed-default"),
            ("DD60-C4-final", "allenai/DataDecide-c4-60M", "step29042-seed-default"),
        ]
    else:
        targets = [
            ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", "main"),
            ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M", "main"),
            ("MobileLLM-R1-140M-R1", "facebook/MobileLLM-R1-140M", "main"),
            ("Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B-Base", "main"),
            ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "main"),
        ]
    existing = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    for l, r, v in targets:
        existing[l] = eval_model_abst(l, r, v)
    OUT_PATH.write_text(json.dumps(existing, indent=2))
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
