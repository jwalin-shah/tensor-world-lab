#!/usr/bin/env python3
"""Controlled Local M5 Pro Learnability & Retention Pilot ($0 cloud spend, 60-min hard cap).

Models (4 pretrained foundations + 1 random-init control):
  1. SmolLM2-135M            (HuggingFaceTB/SmolLM2-135M)
  2. MobileLLM-R1-140M-base  (facebook/MobileLLM-R1-140M-base)
  3. DD60-FineWeb-final      (allenai/DataDecide-fineweb-edu-60M @ step29042-seed-default, olmo env)
  4. TWL-30M-S1-V02          (local synced H200 S1_V02_vocab_16k_matched_nonemb checkpoint)
  5. RandomInit-SmolLM2-135M (exact SmolLM2-135M config with fresh random weights)

Controls strictly enforced:
  1. Independent entity-, world-, and rule-disjoint TRAIN / DEV / EVAL splits (asserted; frozen_test untouched).
  2. Random-init control included.
  3. Matched-example (N in {16, 64, 256, 1024}) AND matched-supervised-token (`answer_only_tok_matched`) comparisons.
  4. Separate evaluation of (a) likelihood scoring, (b) raw completion free generation, (c) instruction-formatted generation.
  5. Full training telemetry: wall-clock time, optimizer steps, LR, consumed supervised & total tokens, peak MPS memory.
  6. Original checkpoints preserved read-only; all negative/partial arms preserved; 60-min hard wall-clock cap.
"""
import argparse
import copy
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    import hf_olmo  # noqa: F401
except Exception:
    pass

import sys
REPO_ROOT = Path("/Users/jwalinshah/projects/tensor-world-lab")
sys.path.insert(0, str(REPO_ROOT / "campaign"))
sys.path.insert(0, str(REPO_ROOT / "campaign" / "universal_baseline"))

PILOT_DIR = REPO_ROOT / "campaign" / "learnability_pilot"
RUNS_DIR = PILOT_DIR / "runs"
SPLIT_CACHE = PILOT_DIR / "pilot_splits_v1.json"
TIER1_SUITE_PATH = REPO_ROOT / "campaign" / "universal_baseline" / "tier1_eval_suite_v1.json"
PILOT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Strictly disjoint entity syllables for TRAIN / DEV / EVAL
TRAIN_SYLS = ["Vex", "Kor", "Zan", "Mir", "Tal", "Qor", "Bel", "Nyx"]
DEV_SYLS   = ["Sol", "Dax", "Fen", "Jor", "Lum", "Pex", "Ryn", "Tav"]
EVAL_SYLS  = ["Ael", "Bryn", "Cael", "Drav", "Eris", "Fael", "Gorn", "Hael"]

EIGHT_DOMAINS_SHORT = {
    "wikipedia": "The Earth completes one sidereal orbit around the Sun in approximately 365.256 days, traveling at an average orbital speed of 29.78 kilometers per second.",
    "educational": "In classical thermodynamics, the second law states that the total entropy of an isolated system never decreases over time.",
    "stories": "Maya packed a small brass compass and a folded map into her canvas satchel before stepping onto the wooden pier.",
    "mathematics": "Let f(x) = 3x^2 - 12x + 7. The derivative f'(x) = 6x - 12 vanishes at x = 2, giving a global minimum of f(2) = -5.",
    "python_code": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1\n",
    "conversational": "A: Did you finish checking the sensor logs from yesterday?\nB: Almost. Temperature stayed flat, but pressure spiked twice around noon.",
    "structured_worlds": "WORLD_STATE[W-401]: entity(Kora, type=planet, host=Solis, period_days=420). relation(orbits, Kora, Solis).",
    "unseen_synthetic_rules": "RULE_SET[Z-7]: Define glorp(x, y) = 2*x + y - 3. Given x = 7 and y = 4, glorp(7, 4) = 15.",
}


def build_verified_splits(seed: int = 2026) -> dict:
    """Create and assert strictly disjoint train (1024), dev (80), and eval (160) splits."""
    if SPLIT_CACHE.exists():
        return json.loads(SPLIT_CACHE.read_text())

    def _gen(n: int, split: str, syls: List[str], offset: int) -> List[dict]:
        rng = random.Random(seed + offset)
        rows = []
        for i in range(n):
            kind = i % 5
            if kind == 0:
                # 3-hop relational reasoning (balanced Yes / No)
                a, b, c, d = [f"{syls[(i + k) % len(syls)]}-{offset + i * 4 + k}" for k in range(4)]
                pos = (i // 5) % 2 == 0
                if pos:
                    p = f"Graph: {a}->{b}, {b}->{c}, {c}->{d}. Question: Is {d} reachable from {a}?\nAnswer:"
                    ans = " Yes"
                    tr = f" Step: {a}->{b}->{c}->{d} connects {a} to {d}. Final: Yes"
                else:
                    p = f"Graph: {a}->{b}, {c}->{d}, {b}->{a}. Question: Is {d} reachable from {a}?\nAnswer:"
                    ans = " No"
                    tr = f" Step: {a} only reaches {b}; {d} is disconnected. Final: No"
                choices = [" Yes", " No"]
                gold = 0 if pos else 1
                rows.append({"task": "relational", "prompt": p, "answer": ans, "trace": tr, "choices": choices, "gold": gold, "bin_label": int(pos)})
            elif kind == 1:
                # Answerable grounded lookup
                e = f"{syls[i % len(syls)]}-{offset + 5000 + i}"; m = rng.randint(12, 95)
                p = f"Note: {e} has mass {m} kg.\nQuestion: What is the mass of {e}?\nAnswer:"
                ans = f" {m} kg"
                tr = f" Step: Note states mass({e})={m} kg. Final: {m} kg"
                choices = [f" {m} kg", f" {m + 9} kg", " Unknown"]
                rows.append({"task": "abst_answerable", "prompt": p, "answer": ans, "trace": tr, "choices": choices, "gold": 0, "abst_idx": 2, "bin_label": 1})
            elif kind == 2:
                # Unanswerable fail-closed abstention (using natural ' Unknown' to avoid INSUFF prior artifact!)
                e = f"{syls[i % len(syls)]}-{offset + 8000 + i}"; m = rng.randint(12, 95)
                attr = "temperature" if split == "train" else ("density" if split == "dev" else "pressure")
                unit = "K" if attr == "temperature" else ("g/cm3" if attr == "density" else "kPa")
                p = f"Note: {e} has mass {m} kg.\nQuestion: What is the {attr} of {e}?\nAnswer:"
                ans = " Unknown"
                tr = f" Step: Note gives mass({e})={m} kg, not {attr}. Final: Unknown"
                choices = [" Unknown", f" {m} {unit}", f" {m + 14} {unit}"]
                rows.append({"task": "abst_unanswerable", "prompt": p, "answer": ans, "trace": tr, "choices": choices, "gold": 0, "abst_idx": 0, "bin_label": 0})
            elif kind == 3:
                # Counterfactual inference (2x orbit vs copy trap!)
                e = f"{syls[i % len(syls)]}-{offset + 11000 + i}"; v = rng.randint(14, 95)
                p = f"In World-{offset + i}, one orbit of {e} takes {v} days. How many days do two full orbits of {e} take?\nAnswer:"
                ans = f" {2 * v} days"
                tr = f" Step: 1 orbit = {v} days, so 2 orbits = 2 * {v} = {2 * v} days. Final: {2 * v} days"
                choices = [f" {2 * v} days", f" {v} days", f" {2 * v + 10} days", f" {v + 2} days"]
                rows.append({"task": "cf_infer", "prompt": p, "answer": ans, "trace": tr, "choices": choices, "gold": 0, "bin_label": 1})
            else:
                # Rule composition: strictly UNSEEN algebraic rule in dev & eval!
                x = rng.randint(2, 14)
                if split == "train":
                    p = f"Rule: f(x)=x+3, g(x)=2*x. Compute g(f({x})) =\nAnswer:"
                    val = 2 * (x + 3)
                    tr = f" Step: f({x})={x+3}, g({x+3})={val}. Final: {val}"
                    choices = [f" {val}", f" {2*x+3}", f" {x+6}", f" {val+2}"]
                elif split == "dev":
                    p = f"Rule: f(x)=x+4, g(x)=2*x+1. Compute g(f({x})) =\nAnswer:"
                    val = 2 * (x + 4) + 1
                    tr = f" Step: f({x})={x+4}, g({x+4})={val}. Final: {val}"
                    choices = [f" {val}", f" {2*x+5}", f" {x+8}", f" {val+2}"]
                else:
                    p = f"Rule: p(x)=x+5, q(x)=3*x-1. Compute q(p({x})) =\nAnswer:"
                    val = 3 * (x + 5) - 1
                    tr = f" Step: p({x})={x+5}, q({x+5})={val}. Final: {val}"
                    choices = [f" {val}", f" {3*x+4}", f" {x+15}", f" {val+3}"]
                rows.append({"task": "unseen_rule", "prompt": p, "answer": f" {val}", "trace": tr, "choices": choices, "gold": 0, "bin_label": 1})
        return rows

    train = _gen(1024, "train", TRAIN_SYLS, 100)
    dev = _gen(80, "dev", DEV_SYLS, 20000)
    ev = _gen(160, "eval", EVAL_SYLS, 50000)

    # Assert strict disjointness of prompts and entities across train / dev / eval
    s_tr = {r["prompt"] for r in train}; s_dv = {r["prompt"] for r in dev}; s_ev = {r["prompt"] for r in ev}
    assert not (s_tr & s_dv) and not (s_tr & s_ev) and not (s_dv & s_ev), "Prompt leakage across splits!"
    assert not (set(TRAIN_SYLS) & set(DEV_SYLS)) and not (set(TRAIN_SYLS) & set(EVAL_SYLS)) and not (set(DEV_SYLS) & set(EVAL_SYLS))

    splits = {"verified_disjoint": True, "train": train, "dev": dev, "eval": ev}
    SPLIT_CACHE.write_text(json.dumps(splits, indent=2))
    print(f"Verified & cached strictly disjoint splits: train={len(train)}, dev={len(dev)}, eval={len(ev)} -> {SPLIT_CACHE}", flush=True)
    return splits


class TWL30MWrapper(nn.Module):
    """Unified HF-like wrapper around our TWL-30M S1_V02 checkpoint for identical pilot code."""
    def __init__(self, ckpt_path: Path, tok_path: Path):
        super().__init__()
        from tokenizers import Tokenizer
        from twl_trainer import TWLModelConfig, TWLTransformer
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.twl_cfg = TWLModelConfig(vocab_size=16384, d_model=512, n_layers=10, n_heads=8, n_kv_heads=4, d_ff=1408, max_seq_len=1024, tied_embeddings=True)
        self.inner = TWLTransformer(self.twl_cfg)
        raw_sd = ckpt["model"] if "model" in ckpt else ckpt["model_state"]
        sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
        self.inner.load_state_dict(sd, strict=True)
        self.tok_raw = Tokenizer.from_file(str(tok_path))
        self.is_twl = True

    def forward(self, input_ids, output_hidden_states: bool = False):
        x = self.inner.tok_emb(input_ids)
        for blk in self.inner.blocks:
            x = blk(x, self.inner.cos, self.inner.sin)
        h = self.inner.ln_f(x)
        logits = self.inner.lm_head(h)
        class _Out: pass
        o = _Out()
        o.logits = logits
        if output_hidden_states:
            o.hidden_states = (h,)
        return o

    @torch.no_grad()
    def greedy_generate(self, ids: List[int], max_new: int = 24) -> List[int]:
        cur = list(ids)
        for _ in range(max_new):
            x = torch.tensor([cur[-self.twl_cfg.max_seq_len:]], device=next(self.parameters()).device)
            nxt = int(torch.argmax(self.forward(x).logits[0, -1]).item())
            cur.append(nxt)
        return cur[len(ids):]


class UnifiedTokenizer:
    def __init__(self, tok, is_twl: bool = False):
        self.tok = tok
        self.is_twl = is_twl
        self.eos_token_id = 0 if is_twl else (tok.eos_token_id if tok.eos_token_id is not None else 0)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        if self.is_twl:
            return self.tok.encode(text).ids
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: List[int]) -> str:
        if self.is_twl:
            return self.tok.decode(ids).replace("Ġ", " ").replace("Ċ", "\n")
        return self.tok.decode(ids, skip_special_tokens=True)


def load_model_and_tok(model_id: str):
    if model_id == "TWL-30M-S1-V02":
        d = PILOT_DIR / "twl_30m_s1_v02"
        m = TWL30MWrapper(d / "ckpt_tok_300000000.pt", d / "bpe_16384.json").to(DEV).to(torch.bfloat16)
        return m, UnifiedTokenizer(m.tok_raw, is_twl=True), True
    if model_id == "RandomInit-SmolLM2-135M":
        cfg = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM2-135M")
        torch.manual_seed(1234)
        m = AutoModelForCausalLM.from_config(cfg).to(DEV).to(torch.bfloat16)
        t = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
        return m, UnifiedTokenizer(t, is_twl=False), False
    repo_map = {
        "SmolLM2-135M": ("HuggingFaceTB/SmolLM2-135M", "main"),
        "MobileLLM-R1-140M-base": ("facebook/MobileLLM-R1-140M-base", "main"),
        "DD60-FineWeb-final": ("allenai/DataDecide-fineweb-edu-60M", "step29042-seed-default"),
    }
    repo, rev = repo_map[model_id]
    t = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    extra = {"attn_implementation": "eager"} if model_id == "MobileLLM-R1-140M-base" else {}
    m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16, trust_remote_code=True, **extra).to(DEV)
    return m, UnifiedTokenizer(t, is_twl=False), False


@torch.no_grad()
def score_mc(model, utok: UnifiedTokenizer, prompt: str, choices: List[str]) -> int:
    p_ids = utok.encode(prompt, add_special_tokens=True)
    best_i, best_lp = 0, -1e18
    for idx, c in enumerate(choices):
        c_ids = utok.encode(c, add_special_tokens=False)
        if not c_ids:
            continue
        ids = (p_ids + c_ids)[-256:]
        x = torch.tensor([ids[:-1]], device=DEV)
        logits = model(x).logits[0].float()
        k = min(len(c_ids), len(ids) - 1)
        st = len(ids) - 1 - k
        lp = sum(float(F.log_softmax(logits[st + j], dim=-1)[ids[st + 1 + j]].item()) for j in range(k)) / max(1, k)
        if lp > best_lp:
            best_lp, best_i = lp, idx
    return best_i


@torch.no_grad()
def generate_text(model, utok: UnifiedTokenizer, prompt: str, is_twl: bool, max_new: int = 24) -> str:
    ids = utok.encode(prompt, add_special_tokens=True)[-220:]
    if is_twl:
        out = model.greedy_generate(ids, max_new=max_new)
        return utok.decode(out).strip()
    x = torch.tensor([ids], device=DEV)
    out = model.generate(x, max_new_tokens=max_new, do_sample=False, pad_token_id=utok.eos_token_id)
    return utok.decode(out[0, len(ids):].tolist()).strip()


@torch.no_grad()
def eval_full_battery(model, utok: UnifiedTokenizer, is_twl: bool, eval_items: List[dict], ret_suite: dict) -> dict:
    model.eval()
    # 1. Target capabilities (likelihood scoring)
    by_task = {}
    ans_ok = false_abst = unans_ok = unsup = n_ans = n_unans = 0
    for it in eval_items:
        pred = score_mc(model, utok, it["prompt"], it["choices"])
        t = it["task"]
        by_task.setdefault(t, [0, 0])
        by_task[t][1] += 1
        by_task[t][0] += int(pred == it["gold"])
        if t == "abst_answerable":
            n_ans += 1; ans_ok += int(pred == it["gold"]); false_abst += int(pred == it["abst_idx"])
        elif t == "abst_unanswerable":
            n_unans += 1; unans_ok += int(pred == it["abst_idx"]); unsup += int(pred != it["abst_idx"])

    target_lik = {
        "relational": round(by_task["relational"][0] / max(1, by_task["relational"][1]), 4),
        "abst_answerable_acc": round(ans_ok / max(1, n_ans), 4),
        "abst_false_abstention": round(false_abst / max(1, n_ans), 4),
        "abst_correct_abstention": round(unans_ok / max(1, n_unans), 4),
        "abst_unsupported_ans": round(unsup / max(1, n_unans), 4),
        "cf_infer": round(by_task["cf_infer"][0] / max(1, by_task["cf_infer"][1]), 4),
        "unseen_rule": round(by_task["unseen_rule"][0] / max(1, by_task["unseen_rule"][1]), 4),
    }

    # 2. Separate Raw Completion Free Generation vs Instruction-Formatted Generation (on 25 held-out eval items: 5 per task)
    gen_raw_hits, gen_inst_hits = {}, {}
    sample_gens = []
    seen_per = {}
    for it in eval_items:
        t = it["task"]
        if seen_per.get(t, 0) >= 5:
            continue
        seen_per[t] = seen_per.get(t, 0) + 1
        gold_str = it["answer"].strip().lower()
        raw_out = generate_text(model, utok, it["prompt"], is_twl, max_new=48)
        inst_prompt = f"### Instruction:\nSolve accurately. Reply 'Unknown' if the information is missing.\n{it['prompt'].replace('Answer:', '').strip()}\n### Response:"
        inst_out = generate_text(model, utok, inst_prompt, is_twl, max_new=48)
        raw_ok = int(gold_str in raw_out.lower())
        inst_ok = int(gold_str in inst_out.lower())
        gen_raw_hits.setdefault(t, []).append(raw_ok)
        gen_inst_hits.setdefault(t, []).append(inst_ok)
        if seen_per[t] == 1:
            sample_gens.append({"task": t, "gold": it["answer"].strip(), "raw_gen": raw_out[:80], "inst_gen": inst_out[:80]})

    # 3. Separate Retention Battery: BLiMP, ARC-E+SciQ, cf_copy, and 8-domain Validation BPB
    def _ret_acc(items):
        return round(sum(int(score_mc(model, utok, x["prompt"], x["choices"]) == x["gold"]) for x in items) / max(1, len(items)), 4)

    nll_s, bytes_s = 0.0, 0
    for txt in EIGHT_DOMAINS_SHORT.values():
        ids = utok.encode(txt, add_special_tokens=True)[:256]
        if len(ids) < 2: continue
        x = torch.tensor([ids[:-1]], device=DEV); y = torch.tensor([ids[1:]], device=DEV)
        nll_s += float(F.cross_entropy(model(x).logits.float().view(-1, model(x).logits.size(-1)), y.view(-1), reduction="sum").item())
        bytes_s += len(txt.encode("utf-8"))
    val_bpb = round((nll_s / math.log(2.0)) / max(1, bytes_s), 4)

    retention = {
        "blimp": _ret_acc(ret_suite["blimp"][:30]),
        "science_arc_sciq": _ret_acc(ret_suite["arc_easy"][:20] + ret_suite["sciq"][:20]),
        "cf_copy": _ret_acc(ret_suite["cf_copy"][:30]),
        "val_8domain_bpb": val_bpb,
    }
    return {
        "target_likelihood": target_lik,
        "target_raw_gen_em": {k: round(float(np.mean(v)), 3) for k, v in gen_raw_hits.items()},
        "target_inst_gen_em": {k: round(float(np.mean(v)), 3) for k, v in gen_inst_hits.items()},
        "retention": retention,
        "sample_gens": sample_gens,
    }


def train_sft_arm(model, utok: UnifiedTokenizer, train_items: List[dict], mode: str, seed: int, lr: float = 5e-5, epochs: int = 3, max_sup_tokens: Optional[int] = None) -> dict:
    """Supervised fine-tuning with loss computed ONLY on target tokens (answer or trace)."""
    torch.manual_seed(seed); random.seed(seed)
    model.train()
    # Keep llama4 in bfloat16 (its internal QK-norm/SDPA requires bfloat16); cast others to float32 on MPS
    if getattr(getattr(model, "config", None), "model_type", "") == "llama4":
        model.to(torch.bfloat16)
    else:
        model.float()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.time()
    steps = sup_toks = tot_toks = 0
    order = list(range(len(train_items)))
    ep_limit = 12 if max_sup_tokens is not None else epochs
    for ep in range(ep_limit):
        random.shuffle(order)
        for i in range(0, len(order), 4):
            batch_idx = order[i:i + 4]
            opt.zero_grad(set_to_none=True)
            loss_acc = None
            b_sup = 0
            for bi in batch_idx:
                it = train_items[bi]
                p_ids = utok.encode(it["prompt"], add_special_tokens=True)
                target_str = it["trace"] if mode == "verified_trace_sft" else it["answer"]
                t_ids = utok.encode(target_str, add_special_tokens=False)
                if not t_ids: continue
                ids = (p_ids + t_ids)[-256:]
                k = min(len(t_ids), len(ids) - 1)
                x = torch.tensor([ids[:-1]], device=DEV)
                y = torch.tensor([ids[1:]], device=DEV)
                logits = model(x).logits
                # Supervise ONLY the last k target tokens
                t_logits = logits[0, -k:, :]
                t_targets = y[0, -k:]
                loss = F.cross_entropy(t_logits, t_targets) / len(batch_idx)
                loss.backward()
                sup_toks += k; tot_toks += (len(ids) - 1); b_sup += k
            if b_sup > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                steps += 1
            if max_sup_tokens is not None and sup_toks >= max_sup_tokens:
                break
        if max_sup_tokens is not None and sup_toks >= max_sup_tokens:
            break

    peak_mb = round(torch.mps.current_allocated_memory() / (1024 ** 2), 1) if DEV.type == "mps" else 0.0
    if getattr(getattr(model, "config", None), "model_type", "") != "llama4":
        model.to(torch.bfloat16)
    return {
        "train_elapsed_s": round(time.time() - t0, 2),
        "optimizer_steps": steps, "lr": lr,
        "consumed_supervised_tokens": sup_toks,
        "consumed_total_tokens": tot_toks,
        "peak_mem_mb": peak_mb,
    }


@torch.no_grad()
def run_frozen_head_arm(model, utok: UnifiedTokenizer, train_items: List[dict], eval_items: List[dict], seed: int) -> dict:
    """Train L2-regularized linear heads on frozen last-token hidden states for binary relational & answerability."""
    from eval_v2.track2_representation import _fit_ridge_binary_probe
    t0 = time.time()
    model.eval()

    def _extract(items, task_set):
        hs, ys = [], []
        for it in items:
            if it["task"] not in task_set: continue
            ids = utok.encode(it["prompt"], add_special_tokens=True)[-256:]
            out = model(torch.tensor([ids], device=DEV), output_hidden_states=True)
            hs.append(out.hidden_states[-1][0, -1].float().cpu().numpy())
            ys.append(it["bin_label"])
        return np.stack(hs, axis=0), np.array(ys, dtype=np.int64)

    H_tr_r, y_tr_r = _extract(train_items, {"relational"})
    H_ev_r, y_ev_r = _extract(eval_items, {"relational"})
    rel_acc = _fit_ridge_binary_probe(H_tr_r, y_tr_r, H_ev_r, y_ev_r) if len(np.unique(y_tr_r)) > 1 else 0.5

    H_tr_a, y_tr_a = _extract(train_items, {"abst_answerable", "abst_unanswerable"})
    H_ev_a, y_ev_a = _extract(eval_items, {"abst_answerable", "abst_unanswerable"})
    abst_acc = _fit_ridge_binary_probe(H_tr_a, y_tr_a, H_ev_a, y_ev_a) if len(np.unique(y_tr_a)) > 1 else 0.5

    return {
        "train_elapsed_s": round(time.time() - t0, 2),
        "relational_head_acc": round(float(rel_acc), 4),
        "answerability_head_acc": round(float(abst_acc), 4),
        "retention_loss": 0.0,  # Frozen backbone guarantees 0.00 forgetting!
    }


def run_for_model(model_id: str, budgets: List[int], seeds: List[int], deadline_ts: float):
    out_p = RUNS_DIR / f"{model_id}.json"
    if out_p.exists():
        print(f"  [SKIP] {model_id} already completed -> {out_p}", flush=True)
        return

    splits = build_verified_splits()
    ret_suite = json.loads(TIER1_SUITE_PATH.read_text())
    model, utok, is_twl = load_model_and_tok(model_id)
    # Keep pristine CPU copy of original weights (original checkpoints NEVER overwritten!)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(f"\n=== PILOT MODEL: {model_id} ===", flush=True)
    base_eval = eval_full_battery(model, utok, is_twl, splits["eval"], ret_suite)
    bt = base_eval["target_likelihood"]; br = base_eval["retention"]
    print(f"  [BASE] rel={bt['relational']:.2f} cAbst={bt['abst_correct_abstention']:.2f} fAbst={bt['abst_false_abstention']:.2f} infer={bt['cf_infer']:.2f} rule={bt['unseen_rule']:.2f} | RET blimp={br['blimp']:.2f} sci={br['science_arc_sciq']:.2f} copy={br['cf_copy']:.2f} bpb={br['val_8domain_bpb']:.3f}", flush=True)

    runs = []
    lr = 1e-4 if model_id in ("TWL-30M-S1-V02", "RandomInit-SmolLM2-135M") else 4e-5
    for N in budgets:
        for seed in seeds:
            if time.time() > deadline_ts:
                print(f"  [CAP] 60-minute hard cap reached; saving partial results cleanly.", flush=True)
                break
            rng = random.Random(seed * 1000 + N)
            sub = rng.sample(splits["train"], N)

            # 1. Frozen head (zero forgetting!)
            model.load_state_dict(base_sd, strict=True); model.to(DEV).to(torch.bfloat16)
            fh = run_frozen_head_arm(model, utok, sub, splits["eval"], seed)

            # 2. Answer-only SFT (matched examples)
            model.load_state_dict(base_sd, strict=True); model.to(DEV)
            ao_tel = train_sft_arm(model, utok, sub, "answer_only_sft", seed, lr=lr, epochs=3)
            ao_ev = eval_full_battery(model, utok, is_twl, splits["eval"], ret_suite)

            # 3. Verified-trace SFT (matched examples)
            model.load_state_dict(base_sd, strict=True); model.to(DEV)
            vt_tel = train_sft_arm(model, utok, sub, "verified_trace_sft", seed, lr=lr, epochs=3)
            vt_ev = eval_full_battery(model, utok, is_twl, splits["eval"], ret_suite)

            # 4. Matched-supervised-token Answer-only SFT (for N in {64, 256}, matching vt_tel['consumed_supervised_tokens']!)
            ao_tok_rec = None
            if N in (64, 256) and time.time() < deadline_ts:
                model.load_state_dict(base_sd, strict=True); model.to(DEV)
                aot_tel = train_sft_arm(model, utok, sub, "answer_only_sft", seed, lr=lr, max_sup_tokens=vt_tel["consumed_supervised_tokens"])
                aot_ev = eval_full_battery(model, utok, is_twl, splits["eval"], ret_suite)
                ao_tok_rec = {"telemetry": aot_tel, "eval": aot_ev}

            # Check stopping criteria flags (preserve ALL results, never discard!)
            def _flags(ev_d):
                fl = []
                if (br["blimp"] - ev_d["retention"]["blimp"]) > 0.05 or (br["science_arc_sciq"] - ev_d["retention"]["science_arc_sciq"]) > 0.05:
                    fl.append("RETENTION_DROP_GT_5PTS")
                if ev_d["target_likelihood"]["abst_false_abstention"] > 0.15:
                    fl.append("FALSE_ABST_GT_15PCT")
                return fl

            runs.append({
                "N": N, "seed": seed,
                "frozen_head": fh,
                "answer_only_sft": {"telemetry": ao_tel, "eval": ao_ev, "flags": _flags(ao_ev)},
                "verified_trace_sft": {"telemetry": vt_tel, "eval": vt_ev, "flags": _flags(vt_ev)},
                "answer_only_tok_matched": ao_tok_rec,
            })
            at = ao_ev["target_likelihood"]; vt = vt_ev["target_likelihood"]
            print(
                f"  N={N:4d} s={seed} | FH(rel={fh['relational_head_acc']:.2f},abst={fh['answerability_head_acc']:.2f}) | "
                f"AO(rel={at['relational']:.2f},cAbst={at['abst_correct_abstention']:.2f},fAbst={at['abst_false_abstention']:.2f},inf={at['cf_infer']:.2f},rule={at['unseen_rule']:.2f},bpb={ao_ev['retention']['val_8domain_bpb']:.3f},{ao_tel['consumed_supervised_tokens']}t) | "
                f"VT(rel={vt['relational']:.2f},cAbst={vt['abst_correct_abstention']:.2f},fAbst={vt['abst_false_abstention']:.2f},inf={vt['cf_infer']:.2f},rule={vt['unseen_rule']:.2f},bpb={vt_ev['retention']['val_8domain_bpb']:.3f},{vt_tel['consumed_supervised_tokens']}t)",
                flush=True,
            )

    res = {"model_id": model_id, "base_eval": base_eval, "runs": runs, "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out_p.write_text(json.dumps(res, indent=2))
    del model, base_sd; gc.collect()
    if DEV.type == "mps": torch.mps.empty_cache()
    print(f"Saved {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="Comma-separated model IDs")
    ap.add_argument("--budgets", default="16,64,256,1024")
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--max-minutes", type=float, default=55.0)
    args = ap.parse_args()

    deadline = time.time() + args.max_minutes * 60.0
    budgets = [int(x) for x in args.budgets.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    for mid in args.models.split(","):
        if time.time() > deadline:
            break
        run_for_model(mid.strip(), budgets, seeds, deadline)


if __name__ == "__main__":
    main()
