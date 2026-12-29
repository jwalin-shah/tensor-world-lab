#!/usr/bin/env python3
"""Multi-Domain Validation Loss (Cross-Entropy, Perplexity, BPB) + Fixed-Prompt Generation Evaluator.

Evaluates saved TWL checkpoints (and optionally HuggingFace reference models) across independent
held-out validation domains without retraining:
  - Educational web (`fineweb_edu`)
  - General web (`dclm_baseline`)
  - Textbooks (`cosmopedia_v2`)
  - Mathematics (`finemath_4plus`)
  - Programming (`python_edu`)
  - Simple stories (`tinystories`)
  - Procedural worlds (`procedural_worlds`)
  - Unseen synthetic rules (`unseen_rules`)
Plus fixed-prompt greedy text completions for qualitative inspection.
"""
import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twl_trainer import TWLModelConfig, TWLTransformer

FIXED_PROMPTS = [
    "Photosynthesis is the biological process by which plants",
    "In Python, a binary search function on a sorted list",
    "If a train travels 60 miles per hour for 2.5 hours, the distance is",
    "Record (World-99): Planet Kora orbits Star Solis in 420 days. In World-99, Kora's orbital period is",
]


def _build_procedural_and_rule_texts() -> Dict[str, str]:
    proc = " ".join(
        f"Record (World-{i}): Entity Vex-{i} has density {10+i} g/cm3 and links to Kor-{i}. "
        f"In World-{i}, Vex-{i} density is {10+i} g/cm3."
        for i in range(120)
    )
    rules = " ".join(
        f"Rule op_r(a,b)=(3*a+b)%17: for a={i%11+1}, b={i%7+2}, output is {(3*(i%11+1)+(i%7+2))%17}."
        for i in range(120)
    )
    return {"procedural_worlds": proc, "unseen_rules": rules}


@torch.no_grad()
def score_domain_tokens(model, tokens: np.ndarray, raw_utf8_bytes: int, seq_len: int, device: torch.device, max_batches: int = 32) -> Dict[str, float]:
    model.eval()
    total_nats = 0.0
    toks_scored = 0
    n = len(tokens)
    for b in range(max_batches):
        s = b * seq_len
        if s + seq_len + 1 > n:
            break
        chunk = tokens[s : s + seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type in ("cuda", "mps") else torch.no_grad():
            loss = model(x, y)
        total_nats += float(loss.item()) * seq_len
        toks_scored += seq_len
    if toks_scored == 0:
        return {"ce_loss": float("inf"), "ppl": float("inf"), "bpb": float("inf"), "tokens_scored": 0}
    ce = total_nats / toks_scored
    eff_bytes = raw_utf8_bytes * (toks_scored / max(1, n - 1))
    bpb = (total_nats / math.log(2.0)) / max(eff_bytes, 1.0)
    return {"ce_loss": round(ce, 4), "ppl": round(math.exp(min(ce, 20.0)), 2), "bpb": round(bpb, 4), "tokens_scored": toks_scored}


@torch.no_grad()
def greedy_complete(model, tok: Tokenizer, prompt: str, device: torch.device, max_new: int = 40, max_seq: int = 1024) -> str:
    model.eval()
    ids = tok.encode(prompt).ids[-max_seq:]
    for _ in range(max_new):
        x = torch.tensor([ids[-max_seq:]], dtype=torch.long, device=device)
        logits = model(x)[0, -1].float()
        nxt = int(torch.argmax(logits).item())
        ids.append(nxt)
    return tok.decode(ids)


def evaluate_multidomain_checkpoint(
    ckpt_path: Path,
    mcfg: TWLModelConfig,
    tok_key: str,
    tok_path: Path,
    prod_corpus_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    model = TWLTransformer(mcfg).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = Tokenizer.from_file(str(tok_path))

    domains = {}
    sh_dir = prod_corpus_dir / "shards"
    raw_dir = prod_corpus_dir / "raw_jsonl"
    for src in ("fineweb_edu", "dclm_baseline", "cosmopedia_v2", "finemath_4plus", "python_edu", "tinystories"):
        dp = sh_dir / f"dev_{tok_key}_{src}.bin"
        rp = raw_dir / f"{src}.jsonl"
        if not dp.exists() or not rp.exists():
            continue
        arr = np.fromfile(dp, dtype=np.uint16)
        raw_b = 0
        with open(rp) as f:
            for i, line in enumerate(f):
                if i >= 1500:
                    break
                raw_b += len(json.loads(line)["t"].encode("utf-8"))
        domains[src] = score_domain_tokens(model, arr, raw_b, min(mcfg.max_seq_len, 512), device)

    for dname, txt in _build_procedural_and_rule_texts().items():
        ids = np.array(tok.encode(txt).ids, dtype=np.uint16)
        domains[dname] = score_domain_tokens(model, ids, len(txt.encode("utf-8")), min(mcfg.max_seq_len, 256), device, max_batches=16)

    gens = {p[:48]: greedy_complete(model, tok, p, device, max_new=32, max_seq=mcfg.max_seq_len) for p in FIXED_PROMPTS}
    return {
        "checkpoint": str(ckpt_path),
        "tokens_seen": int(ckpt.get("tokens_seen", -1)),
        "domains": domains,
        "generations": gens,
    }


def main():
    ap = argparse.ArgumentParser(description="Retrospective Multi-Domain Validation Loss & Generation Evaluator")
    ap.add_argument("--s1-results", required=True)
    ap.add_argument("--prod-corpus-dir", default="/mnt/scratch/prod_corpus")
    ap.add_argument("--out", default="/mnt/scratch/wave1_out/s1_multidomain_bpb_report.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = json.loads(Path(args.s1_results).read_text())
    prod_dir = Path(args.prod_corpus_dir)
    corpus = json.loads((prod_dir / "production_corpus_manifest.json").read_text())

    out = []
    for r in rows:
        ckpts = r.get("saved_checkpoints", [])
        if not ckpts:
            continue
        sp = r["spec"]
        tk = f"{sp['tok']}_{sp['V']}"
        te = corpus["tokenizers"][tk]
        mcfg = TWLModelConfig(
            vocab_size=te["vocab_size"], d_model=sp["d"], n_layers=sp["L"],
            n_heads=sp["H"], n_kv_heads=sp["KV"], d_ff=sp["d_ff"], max_seq_len=sp["ctx"], tied_embeddings=sp["tied"],
        )
        ev = evaluate_multidomain_checkpoint(Path(ckpts[-1]), mcfg, tk, Path(te["tokenizer_path"]), prod_dir, dev)
        ev["run_id"] = r["id"]
        out.append(ev)
        dom_s = " | ".join(f"{k[:6]}={v['bpb']:.3f}" for k, v in ev["domains"].items())
        print(f"  [MultiDomain] {r['id']:44s} | {dom_s}", flush=True)

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
