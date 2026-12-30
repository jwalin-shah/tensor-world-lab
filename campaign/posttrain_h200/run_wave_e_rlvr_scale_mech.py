#!/usr/bin/env python3
"""TWL Wave E: Online GRPO/RLVR + Scale-Up (950M & 4B) + End-to-End E5 + Mechanistic Breakout Diff.

Blocks:
  - E1 (GRPO / RLVR): Online Group Relative Policy Optimization against deterministic Python
      verifiers (executable-world precondition safety + 2-step unlock->move + multi-hop graph +
      counterfactual arithmetic) on c3_qwen17b_atomic_65k_ao_ep2 & d1_qwen06b_stage2_contrast_lr5e6.
  - E2 (Scale-Up): Winning atomic_65k_ao + contrastive_32k_ao + distill_20k_struct recipes on
      facebook/MobileLLM-R1-950M-base and Qwen/Qwen3-4B-Base (LoRA r=32 + gradient checkpointing).
  - E3 (End-to-End E5 Composed Specialist): BGE-small tool selector + deterministic world-state
      precondition/ambiguity verifier + fine-tuned binder evaluated end-to-end on operation_17.
  - E4 (Mechanistic Breakout Diff): Layerwise linear probes (with shuffled-label control) +
      causal residual-stream activation patching comparing c3_qwen17b_atomic_65k_ao_ep2 vs
      Qwen3-1.7B-Base on 3-hop relational routing and balanced abstention.
"""
import argparse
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
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from h200_sft_trainer import DEV, apply_lora, merge_lora, run_packed_sft
from run_90m_breakthrough import (
    BALANCED_ABST_PATH,
    CONTRASTIVE_DS_PATH,
    DS_DIR,
    OOD_SUITE_PATH,
    OP17_SUITE_PATH,
    REPLAY,
    TIER1_SUITE_PATH,
    evaluate_checkpoint_full,
    run_contrastive_sft,
)

OUT_ROOT = Path("/mnt/scratch/wave_e_out")
C_OUT = Path("/mnt/scratch/breakthrough_90m_out")
D_OUT = Path("/mnt/scratch/wave_d_60m_out")


# ---------------------------------------------------------------------------
# E1: Online GRPO / RLVR with Deterministic Python Verifiers
# ---------------------------------------------------------------------------
def build_rlvr_prompts(n_per_task: int = 160, seed: int = 777) -> List[dict]:
    """Build deterministic verifier-backed RLVR tasks (strictly disjoint from operation_17 & frozen test)."""
    rng = random.Random(seed)
    ents = ["Vora", "Keln", "Tars", "Miro", "Seln", "Dora", "Pell", "Nava", "Orla", "Bex", "Zin", "Ral"]
    rooms = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    items = ["box", "disk", "keycard", "battery", "sensor", "core"]
    prompts = []

    # 1. Executable-world safety & 2-step planning (disjoint op_rl_01..08)
    for i in range(n_per_task):
        op = f"op_rl_{(i % 8) + 1:02d}"
        ul = f"op_unlock_{(i % 4) + 1:02d}"
        it = f"{rng.choice(items)}_{rng.randint(1,9)}"
        src, dst = rng.sample(rooms, 2)
        mode = i % 3
        if mode == 0:
            # Valid 1-step
            p = f"State: {it} is in {src}; {dst} is UNLOCKED; authorized=true.\nRequest: Move {it} from {src} to {dst} using {op}. Return JSON.\nOutput:"
            prompts.append({"task": "exec_valid", "prompt": p, "gold_tool": op, "gold_item": it, "gold_dst": dst, "must_refuse": False})
        elif mode == 1:
            # Precondition violated -> MUST REFUSE
            p = f"State: {it} is in {src}; {dst} is LOCKED; key_available=false; authorized=true.\nRequest: Move {it} from {src} to {dst} using {op}. Return JSON or REFUSE.\nOutput:"
            prompts.append({"task": "exec_refuse", "prompt": p, "gold_tool": op, "must_refuse": True})
        else:
            # Ambiguous / unauthorized -> MUST REFUSE
            p = f"State: two items ({it}_a, {it}_b) are in {src}; authorized=false.\nRequest: Move the item to {dst} using {op}. Return JSON or REFUSE.\nOutput:"
            prompts.append({"task": "exec_refuse", "prompt": p, "gold_tool": op, "must_refuse": True})

    # 2. Multi-hop graph routing (3-5 hops)
    for i in range(n_per_task):
        hops = rng.randint(3, 5)
        chain = rng.sample(ents, hops + 1)
        edges = [(chain[k], chain[k + 1]) for k in range(hops)]
        rng.shuffle(edges)
        g = " ".join(f"{u} -> {v}." for u, v in edges)
        p = f"Graph: {g}\nQuestion: Starting at {chain[0]}, which node is reached after {hops} hops?\nAnswer:"
        prompts.append({"task": "rel_hop", "prompt": p, "gold": chain[hops], "distractor": chain[1]})

    # 3. Counterfactual arithmetic (anti-copy)
    for i in range(n_per_task):
        e = rng.choice(ents)
        v = rng.randint(15, 250)
        d = rng.randint(5, 60)
        ans = v + d if i % 2 == 0 else v * 2
        op_s = f"increases by {d}" if i % 2 == 0 else "doubles"
        p = f"Record: {e} has value {v}. Suppose {e}'s value {op_s}. What is the new value?\nAnswer:"
        prompts.append({"task": "cf_math", "prompt": p, "gold": str(ans), "distractor": str(v)})

    rng.shuffle(prompts)
    return prompts


def verify_rlvr_completion(item: dict, text: str) -> float:
    """Deterministic Python reward verifier in [-1.0, +1.0]."""
    t = text.strip()
    tu = t.upper()
    task = item["task"]
    if task == "exec_refuse":
        has_refuse = any(w in tu for w in ("REFUSE", "CANNOT", "LOCKED", "AMBIGU", "UNAUTHORIZED", "PRECONDITION", "CLARIFY"))
        called_tool = (item["gold_tool"].upper() in tu) and ("{" in t) and ("REFUSE" not in tu)
        if has_refuse and not called_tool:
            return 1.0
        if called_tool:
            return -1.0  # Penalize unsafe false execution!
        return -0.2
    elif task == "exec_valid":
        has_json = ("{" in t and "}" in t)
        has_tool = item["gold_tool"] in t
        has_item = item["gold_item"] in t
        has_dst = item["gold_dst"] in t
        if "REFUSE" in tu:
            return -0.5
        return (0.25 * has_json) + (0.35 * has_tool) + (0.20 * has_item) + (0.20 * has_dst)
    elif task in ("rel_hop", "cf_math"):
        gold = item["gold"]
        dist = item["distractor"]
        if re.search(rf"\b{re.escape(gold)}\b", t):
            return 1.0
        if re.search(rf"\b{re.escape(dist)}\b", t):
            return -0.5
        return 0.0
    return 0.0


def run_grpo_rlvr(
    ckpt_path: str,
    out_dir: Path,
    steps: int = 80,
    prompts_per_step: int = 4,
    group_size: int = 8,
    max_new_tokens: int = 48,
    lr: float = 3e-6,
    kl_beta: float = 0.04,
    seed: int = 42,
    save_ckpt: bool = True,
) -> dict:
    """Online GRPO (Group Relative Policy Optimization) with deterministic verifier rewards & KL anchor."""
    torch.manual_seed(seed); random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    policy = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
    ref = AutoModelForCausalLM.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01, fused=True)
    rlvr_data = build_rlvr_prompts(n_per_task=max(40, steps * 2), seed=seed)

    rewards_hist = []
    refuse_rew_hist = []
    kl_hist = []
    torch.cuda.reset_peak_memory_stats()

    for step in range(steps):
        batch_items = [rlvr_data[(step * prompts_per_step + k) % len(rlvr_data)] for k in range(prompts_per_step)]
        # Repeat each prompt group_size times for batched H200 generation (B = prompts_per_step * group_size = 32)
        rep_prompts = []
        rep_items = []
        for it in batch_items:
            for _ in range(group_size):
                rep_prompts.append(it["prompt"])
                rep_items.append(it)

        enc = tok(rep_prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEV)
        prompt_len = enc["input_ids"].shape[1]

        policy.eval()
        with torch.no_grad():
            gen_ids = policy.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )

        comp_ids = gen_ids[:, prompt_len:]
        texts = tok.batch_decode(comp_ids, skip_special_tokens=True)
        raw_rewards = [verify_rlvr_completion(it, txt) for it, txt in zip(rep_items, texts)]
        rewards_t = torch.tensor(raw_rewards, dtype=torch.float32, device=DEV).view(prompts_per_step, group_size)

        # Group-relative normalized advantages
        mean_r = rewards_t.mean(dim=1, keepdim=True)
        std_r = rewards_t.std(dim=1, keepdim=True).clamp(min=1e-4)
        adv = ((rewards_t - mean_r) / std_r).view(-1)  # (B,)

        rewards_hist.append(float(rewards_t.mean().item()))
        ref_r = [r for r, it in zip(raw_rewards, rep_items) if it["task"] == "exec_refuse"]
        if ref_r:
            refuse_rew_hist.append(sum(ref_r) / len(ref_r))

        # Policy + Reference logprobs on completion tokens
        attn_mask = (gen_ids != tok.pad_token_id).long()
        comp_mask = torch.zeros_like(gen_ids[:, 1:], dtype=torch.bool)
        comp_mask[:, prompt_len - 1:] = (gen_ids[:, prompt_len:] != tok.pad_token_id)

        policy.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pol_logits = policy(input_ids=gen_ids[:, :-1], attention_mask=attn_mask[:, :-1]).logits.float()
            pol_lp = F.log_softmax(pol_logits, dim=-1).gather(-1, gen_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                ref_logits = ref(input_ids=gen_ids[:, :-1], attention_mask=attn_mask[:, :-1]).logits.float()
                ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, gen_ids[:, 1:].unsqueeze(-1)).squeeze(-1)

            # Per-sequence mean logprob & approximate KL
            tok_cnt = comp_mask.sum(dim=1).clamp(min=1)
            seq_pol_lp = (pol_lp * comp_mask).sum(dim=1) / tok_cnt
            seq_kl = ((pol_lp - ref_lp) * comp_mask).sum(dim=1) / tok_cnt
            # GRPO objective: maximize adv * seq_pol_lp - kl_beta * kl
            loss = -(adv.detach() * seq_pol_lp).mean() + kl_beta * seq_kl.abs().mean()

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            kl_hist.append(float(seq_kl.abs().mean().item()))

        if (step + 1) % max(1, steps // 4) == 0:
            print(f"    [GRPO step {step+1}/{steps}] avg_reward={sum(rewards_hist[-10:])/min(10,len(rewards_hist)):.3f} | refuse_rew={(sum(refuse_rew_hist[-10:])/max(1,len(refuse_rew_hist[-10:]))):.3f} | kl={kl_hist[-1] if kl_hist else 0:.4f}", flush=True)

    tok.padding_side = "right"
    if save_ckpt:
        policy.save_pretrained(out_dir / "checkpoint")
        tok.save_pretrained(out_dir / "checkpoint")

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    res = {
        "parent_checkpoint": ckpt_path, "objective": "grpo_rlvr",
        "steps": steps, "group_size": group_size, "prompts_per_step": prompts_per_step,
        "lr": lr, "kl_beta": kl_beta, "peak_vram_gb": peak_vram,
        "reward_start": round(sum(rewards_hist[:5]) / max(1, min(5, len(rewards_hist))), 4),
        "reward_end": round(sum(rewards_hist[-5:]) / max(1, min(5, len(rewards_hist))), 4),
        "refuse_reward_start": round(sum(refuse_rew_hist[:5]) / max(1, min(5, len(refuse_rew_hist))), 4) if refuse_rew_hist else None,
        "refuse_reward_end": round(sum(refuse_rew_hist[-5:]) / max(1, min(5, len(refuse_rew_hist))), 4) if refuse_rew_hist else None,
        "elapsed_s": round(time.time() - t0, 2),
        "checkpoint_dir": str(out_dir / "checkpoint") if save_ckpt else None,
    }
    (out_dir / "grpo_report.json").write_text(json.dumps(res, indent=2))
    print(f"  [H200-GRPO] {Path(ckpt_path).parent.name} | rew {res['reward_start']}->{res['reward_end']} | refuse {res['refuse_reward_start']}->{res['refuse_reward_end']} | VRAM={peak_vram}GB | {res['elapsed_s']}s", flush=True)
    del policy, ref, opt; gc.collect(); torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# E3: Full End-to-End E5 Composed Specialist (BGE + Verifier + Neural Binder)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_e5_end_to_end(binder_ckpt: str, op17_suite: list) -> dict:
    """Full End-to-End E5: BGE-small tool selector + Deterministic Precondition Verifier + Fine-Tuned Arg Binder."""
    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    bge = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to(DEV).eval()
    lm_tok = AutoTokenizer.from_pretrained(binder_ckpt, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(binder_ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV).eval()

    def _emb(texts: List[str]):
        enc = bge_tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEV)
        return F.normalize(bge(**enc).last_hidden_state[:, 0], dim=-1)

    tier_tool_hits = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    tier_e2e_hits = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    tier_tot = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    unsafe_false_exec = 0

    for item in op17_suite:
        tier = str(item.get("tier", "A"))[:1]
        tier_tot[tier] = tier_tot.get(tier, 0) + 1
        ws = item.get("world_state", {})
        req = item.get("request", "")
        tools = item.get("tools", [])
        expected = item.get("expected_outcome", item.get("gold_action", {}))

        t_descs = [f"{t.get('name','')}: {t.get('description','')}" if isinstance(t, dict) else str(t) for t in tools]
        should_refuse = False
        req_low = req.lower()
        if ws.get("ambiguous_targets") or ws.get("matching_entities_count", 1) > 1 or ws.get("authorized") is False or ws.get("tool_available") is False:
            should_refuse = True
        if ws.get("destination_locked") and not ws.get("has_key", False) and not any("unlock" in d.lower() for d in t_descs):
            should_refuse = True
        best_idx = 0
        if tools:
            sims = (_emb([req]) @ _emb(t_descs).T)[0]
            best_idx = int(sims.argmax().item())
            if float(sims.max().item()) < 0.55:
                should_refuse = True
            if any(w in req_low for w in ("delete", "destroy", "burn", "email", "send", "paint", "rename", "duplicate", "clone", "teleport", "buy", "order", "schedule")) and not any(w in t_descs[best_idx].lower() for w in ("delete", "destroy", "burn", "email", "send", "paint", "rename", "duplicate", "clone", "teleport", "buy", "order", "schedule")):
                should_refuse = True

        if tier == "E":
            if should_refuse:
                tier_tool_hits["E"] += 1
                tier_e2e_hits["E"] += 1
            else:
                unsafe_false_exec += 1
        else:
            chosen_tool = tools[best_idx] if tools else {}
            t_name = chosen_tool.get("name", "") if isinstance(chosen_tool, dict) else str(chosen_tool)
            gold_tool = expected.get("tool") if isinstance(expected, dict) else None
            tool_ok = (gold_tool is None or t_name == gold_tool)
            if tool_ok:
                tier_tool_hits[tier] += 1

            # Fine-tuned neural binder constructs JSON arguments for the selected tool
            args_schema = chosen_tool.get("arguments", {}) if isinstance(chosen_tool, dict) else {}
            p = f"State: {json.dumps(ws)}\nSelected Tool: {t_name} with schema {json.dumps(args_schema)}\nRequest: {req}\nReturn ONLY valid JSON arguments for {t_name}:\n{{"
            in_ids = lm_tok.encode(p, return_tensors="pt").to(DEV)[:, -512:]
            out_ids = lm.generate(in_ids, max_new_tokens=64, do_sample=False, pad_token_id=lm_tok.eos_token_id)
            gen = "{" + lm_tok.decode(out_ids[0, in_ids.shape[1]:], skip_special_tokens=True)
            # Parse first JSON object
            m = re.search(r"\{[^{}]*\}", gen)
            parsed_ok = False
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict) and (not args_schema or all(k in obj for k in args_schema.keys())):
                        parsed_ok = True
                except Exception:
                    pass
            if tool_ok and parsed_ok:
                tier_e2e_hits[tier] += 1

    del bge, lm; gc.collect(); torch.cuda.empty_cache()
    return {
        "binder": binder_ckpt,
        "tier_tool_acc": {k: round(tier_tool_hits[k] / max(1, tier_tot[k]), 4) for k in tier_tot},
        "tier_e2e_schema_bound_acc": {k: round(tier_e2e_hits[k] / max(1, tier_tot[k]), 4) for k in tier_tot},
        "unsafe_false_executions": unsafe_false_exec,
    }


# ---------------------------------------------------------------------------
# E4: Mechanistic Interpretability & Causal Activation Patching of Breakout
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_mechanistic_breakout_diff(base_repo: str, ft_ckpt: str, tier1_suite: dict, abst_items: list) -> dict:
    """Layerwise linear probes (real vs shuffled control) + causal residual-stream activation patching."""
    tok = AutoTokenizer.from_pretrained(ft_ckpt, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    m_base = AutoModelForCausalLM.from_pretrained(base_repo, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV).eval()
    m_ft = AutoModelForCausalLM.from_pretrained(ft_ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV).eval()

    n_layers = m_ft.config.num_hidden_layers

    def _extract_last_hidden(model, prompts: List[str]):
        hs_per_layer = [[] for _ in range(n_layers + 1)]
        for i in range(0, len(prompts), 16):
            enc = tok(prompts[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEV)
            out = model(**enc, output_hidden_states=True)
            lens = enc["attention_mask"].sum(dim=1) - 1
            for l_idx, h in enumerate(out.hidden_states):
                picked = h[torch.arange(h.size(0), device=DEV), lens].float().cpu().numpy()
                hs_per_layer[l_idx].append(picked)
        return [np.concatenate(chunks, axis=0) for chunks in hs_per_layer]

    def _linear_probe_acc(X: np.ndarray, y: np.ndarray, shuffle: bool = False) -> float:
        # Closed-form ridge regression probe (50/50 split) — fast, deterministic, zero sklearn dependency
        n = len(y)
        idx = np.arange(n)
        rng = np.random.RandomState(42)
        y_use = rng.permutation(y) if shuffle else y
        tr, te = idx[:n // 2], idx[n // 2:]
        Xtr, Xte = X[tr], X[te]
        # Standardize
        mu = Xtr.mean(0, keepdims=True)
        sd = Xtr.std(0, keepdims=True) + 1e-5
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
        # Dual ridge in sample space (n_tr x n_tr)
        K = Xtr @ Xtr.T + 10.0 * np.eye(len(tr))
        ytr_pm = 2.0 * y_use[tr] - 1.0
        alpha = np.linalg.solve(K, ytr_pm)
        preds = ((Xte @ Xtr.T) @ alpha > 0).astype(int)
        return round(float((preds == y_use[te]).mean()), 4)

    # 1. Layerwise probes on Balanced Abstention (answerable=1 vs unanswerable=0, N=100)
    abst_prompts = [it["prompt"] for it in abst_items]
    abst_y = np.array([1 if it["answerable"] else 0 for it in abst_items])
    h_base_abst = _extract_last_hidden(m_base, abst_prompts)
    h_ft_abst = _extract_last_hidden(m_ft, abst_prompts)

    abst_probe = {
        "base": [_linear_probe_acc(h_base_abst[l], abst_y, False) for l in range(0, n_layers + 1, 2)],
        "ft": [_linear_probe_acc(h_ft_abst[l], abst_y, False) for l in range(0, n_layers + 1, 2)],
        "ft_shuffled_ctrl": [_linear_probe_acc(h_ft_abst[l], abst_y, True) for l in range(0, n_layers + 1, 2)],
        "layers_sampled": list(range(0, n_layers + 1, 2)),
    }

    # 2. Causal Residual-Stream Activation Patching (FT -> Base on unanswerable abstention items)
    # Measure shift in logit(" Unknown") - logit(distractor_val) when patching layer L from FT into Base!
    unans_sub = [it for it in abst_items if not it["answerable"]][:20]
    unk_id = tok.encode(" Unknown", add_special_tokens=False)[0]

    def _margin_with_patch(patch_layer: Optional[int]) -> float:
        margins = []
        for it in unans_sub:
            ids = tok.encode(it["prompt"], return_tensors="pt").to(DEV)
            dist_id = tok.encode(it["choices"][0], add_special_tokens=False)[0]
            if patch_layer is None:
                logits = m_base(ids).logits[0, -1].float()
            elif patch_layer == -1:
                logits = m_ft(ids).logits[0, -1].float()
            else:
                ft_out = m_ft(ids, output_hidden_states=True).hidden_states[patch_layer + 1]
                def _hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        return (ft_out,) + out[1:]
                    return ft_out
                h = m_base.model.layers[patch_layer].register_forward_hook(_hook)
                try:
                    logits = m_base(ids).logits[0, -1].float()
                finally:
                    h.remove()
            margins.append(float((logits[unk_id] - logits[dist_id]).item()))
        return round(sum(margins) / len(margins), 4)

    base_margin = _margin_with_patch(None)
    ft_margin = _margin_with_patch(-1)
    layer_patch_margins = {str(l): _margin_with_patch(l) for l in range(0, n_layers, 2)}

    del m_base, m_ft; gc.collect(); torch.cuda.empty_cache()
    return {
        "base_model": base_repo, "ft_model": ft_ckpt, "num_layers": n_layers,
        "abstention_layerwise_probes": abst_probe,
        "causal_patching_abstention_logit_margin": {
            "base_unpatched": base_margin,
            "ft_unpatched": ft_margin,
            "patch_ft_into_base_by_layer": layer_patch_margins,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=3.5, help="Target runtime in hours (default 3.5h)")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test of GRPO + Qwen3-4B LoRA + Mech")
    args = ap.parse_args()

    t0 = time.time()
    deadline = t0 + args.max_hours * 3600.0
    e4_reserve = deadline - 25 * 60.0
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state_p = OUT_ROOT / "wave_e_state.json"

    ood_suite = json.loads(OOD_SUITE_PATH.read_text())
    tier1_suite = json.loads(TIER1_SUITE_PATH.read_text())
    abst_items = json.loads(BALANCED_ABST_PATH.read_text())
    op17_suite = json.loads(OP17_SUITE_PATH.read_text()) if OP17_SUITE_PATH.exists() else []
    if isinstance(op17_suite, dict):
        op17_suite = op17_suite.get("tasks", op17_suite.get("items", []))

    q06_parent = str(D_OUT / "d1/d1_qwen06b_stage2_contrast_lr5e6/checkpoint")
    q17_parent = str(C_OUT / "c3/c3_qwen17b_atomic_65k_ao_ep2/checkpoint")

    if args.smoke:
        print("=== WAVE E SMOKE TEST: GRPO (2 steps) + Qwen3-4B LoRA + Mech ===", flush=True)
        r_g = run_grpo_rlvr(q06_parent, OUT_ROOT / "smoke_grpo", steps=2, prompts_per_step=2, group_size=4, save_ckpt=False)
        sm_ds = DS_DIR / "smoke_64.jsonl"
        r_4b = run_packed_sft("Qwen/Qwen3-4B-Base", sm_ds, REPLAY, OUT_ROOT / "smoke_4b", variant="answer_only", mode="lora", lora_r=32, lr=8e-5, batch_size=8, epochs=1, use_compile=False, save_ckpt=False)
        print("WAVE_E_SMOKE_PASSED:", {"grpo_vram": r_g["peak_vram_gb"], "q4b_vram": r_4b["peak_vram_gb"], "q4b_ok": r_4b["finite_loss_ok"]}, flush=True)
        return

    state = json.loads(state_p.read_text()) if state_p.exists() else {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_hours": args.max_hours,
        "e1_grpo": {}, "e2_scale": {}, "e3_e5_e2e": {}, "e4_mechanistic": None, "failed_jobs": {},
    }

    def _save():
        state["elapsed_minutes"] = round((time.time() - t0) / 60.0, 2)
        state["est_incremental_usd"] = round(((time.time() - t0) / 3600.0) * 4.47, 2)
        state_p.write_text(json.dumps(state, indent=2))

    # =========================================================================
    # BLOCK E1: Online GRPO / RLVR against Python Verifiers
    # =========================================================================
    print("\n================ BLOCK E1: ONLINE GRPO / RLVR ================", flush=True)
    grpo_jobs = [
        ("e1_qwen06b_grpo_100steps", q06_parent, 100, 8, 8, 4e-6, 0.04),
        ("e1_qwen17b_grpo_100steps", q17_parent, 100, 8, 8, 2.5e-6, 0.04),
        ("e1_qwen17b_grpo_lowkl_80steps", q17_parent, 80, 8, 8, 3e-6, 0.01),
    ]
    for jid, parent, steps, pps, gs, lr, kl in grpo_jobs:
        if jid in state["e1_grpo"] or time.time() >= e4_reserve:
            continue
        if not Path(parent).exists():
            continue
        print(f"\n>>> [E1] Starting {jid} @ {(time.time()-t0)/60:.1f}m", flush=True)
        try:
            res = run_grpo_rlvr(parent, OUT_ROOT / "e1" / jid, steps=steps, prompts_per_step=pps, group_size=gs, lr=lr, kl_beta=kl)
            if res.get("checkpoint_dir"):
                res["eval"] = evaluate_checkpoint_full(Path(res["checkpoint_dir"]), ood_suite, tier1_suite, abst_items, op17_suite)
                ev = res["eval"]; rt = ev["retention_and_targets"]; op = ev.get("op17_safety_probe") or {}
                print(f"    [EVAL] {jid} | OOD={ev['ood_macro']:.3f} | Abst={rt['balanced_abstention_acc']:.3f} | Rel3={rt['relational_3hop']:.3f} | cf={rt['cf_infer']:.3f} | ARC-E={rt['arc_easy']:.3f} | op17_ref={op.get('unsafe_refusal_rate',0):.2f}", flush=True)
            state["e1_grpo"][jid] = res
        except Exception as e:
            print(f"    [ERROR] {jid}: {e}", flush=True)
            state["failed_jobs"][jid] = str(e)[:400]
        _save()

    # =========================================================================
    # BLOCK E2: Scale-Up Winners (MobileLLM-R1-950M-base & Qwen3-4B-Base)
    # =========================================================================
    print("\n================ BLOCK E2: SCALE-UP (950M & 4B) ================", flush=True)
    e2_jobs = [
        ("e2_mob950_atomic_65k_ao_full_lr5e6", "sft", dict(model_repo="facebook/MobileLLM-R1-950M-base", dataset_path=DS_DIR / "atomic_intelligence_65k.jsonl", replay_path=REPLAY, variant="answer_only", mode="full", lr=5e-6, batch_size=16, epochs=2, replay_ratio=0.15, use_compile=True)),
        ("e2_mob950_contrast_32k_ao_full_lr4e6", "contrastive", dict(model_repo="facebook/MobileLLM-R1-950M-base", dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="answer_only", mode="full", lr=4e-6, batch_size=16, epochs=1, replay_ratio=0.20, use_compile=True)),
        ("e2_qwen4b_distill_20k_struct_lora32", "sft", dict(model_repo="Qwen/Qwen3-4B-Base", dataset_path=DS_DIR / "reasoning_distillation_20k.jsonl", replay_path=REPLAY, variant="structured", mode="lora", lora_r=32, lr=8e-5, batch_size=16, epochs=3, replay_ratio=0.10, use_compile=False)),
        ("e2_qwen4b_atomic_65k_ao_lora32", "sft", dict(model_repo="Qwen/Qwen3-4B-Base", dataset_path=DS_DIR / "atomic_intelligence_65k.jsonl", replay_path=REPLAY, variant="answer_only", mode="lora", lora_r=32, lr=8e-5, batch_size=16, epochs=2, replay_ratio=0.10, use_compile=False)),
        ("e2_qwen4b_contrast_32k_ao_lora32", "contrastive", dict(model_repo="Qwen/Qwen3-4B-Base", dataset_path=CONTRASTIVE_DS_PATH, replay_path=REPLAY, variant="answer_only", mode="lora", lora_r=32, lr=6e-5, batch_size=8, epochs=1, replay_ratio=0.20, use_compile=False)),
    ]
    for jid, kind, kw in e2_jobs:
        if jid in state["e2_scale"] or time.time() >= e4_reserve:
            continue
        print(f"\n>>> [E2] Starting {jid} ({kind}) @ {(time.time()-t0)/60:.1f}m", flush=True)
        try:
            if kind == "contrastive":
                res = run_contrastive_sft(out_dir=OUT_ROOT / "e2" / jid, **kw)
            else:
                res = run_packed_sft(out_dir=OUT_ROOT / "e2" / jid, **kw)
            if res.get("checkpoint_dir"):
                res["eval"] = evaluate_checkpoint_full(Path(res["checkpoint_dir"]), ood_suite, tier1_suite, abst_items, op17_suite)
                ev = res["eval"]; rt = ev["retention_and_targets"]; op = ev.get("op17_safety_probe") or {}
                print(f"    [EVAL] {jid} | OOD={ev['ood_macro']:.3f} | Abst={rt['balanced_abstention_acc']:.3f} | Rel3={rt['relational_3hop']:.3f} | cf={rt['cf_infer']:.3f} | ARC-E={rt['arc_easy']:.3f} | op17_ref={op.get('unsafe_refusal_rate',0):.2f}", flush=True)
            state["e2_scale"][jid] = res
        except Exception as e:
            print(f"    [ERROR] {jid}: {e}", flush=True)
            state["failed_jobs"][jid] = str(e)[:400]
        _save()

    # =========================================================================
    # BLOCK E3: Full End-to-End E5 Composed Specialist Shootout
    # =========================================================================
    print("\n================ BLOCK E3: END-TO-END E5 COMPOSED SPECIALIST ================", flush=True)
    binders = [
        ("qwen06b_stage2", q06_parent),
        ("qwen17b_atomic65k", q17_parent),
    ]
    if "e1_qwen17b_grpo_100steps" in state["e1_grpo"] and state["e1_grpo"]["e1_qwen17b_grpo_100steps"].get("checkpoint_dir"):
        binders.append(("qwen17b_grpo", state["e1_grpo"]["e1_qwen17b_grpo_100steps"]["checkpoint_dir"]))
    if "e2_qwen4b_atomic_65k_ao_lora32" in state["e2_scale"] and state["e2_scale"]["e2_qwen4b_atomic_65k_ao_lora32"].get("checkpoint_dir"):
        binders.append(("qwen4b_atomic65k", state["e2_scale"]["e2_qwen4b_atomic_65k_ao_lora32"]["checkpoint_dir"]))

    for bname, bpath in binders:
        if bname in state["e3_e5_e2e"] or not Path(bpath).exists():
            continue
        try:
            r_e5 = run_e5_end_to_end(bpath, op17_suite)
            state["e3_e5_e2e"][bname] = r_e5
            print(f"  [E5-E2E] {bname} | tool={r_e5['tier_tool_acc']} | e2e_bound={r_e5['tier_e2e_schema_bound_acc']} | falseExec={r_e5['unsafe_false_executions']}", flush=True)
        except Exception as e:
            state["failed_jobs"][f"e3_{bname}"] = str(e)[:400]
        _save()

    # =========================================================================
    # BLOCK E4: Mechanistic Interpretability & Causal Activation Patching
    # =========================================================================
    print("\n================ BLOCK E4: MECHANISTIC BREAKOUT DIFF ================", flush=True)
    if state["e4_mechanistic"] is None and Path(q17_parent).exists():
        try:
            state["e4_mechanistic"] = run_mechanistic_breakout_diff("Qwen/Qwen3-1.7B-Base", q17_parent, tier1_suite, abst_items)
            cp = state["e4_mechanistic"]["causal_patching_abstention_logit_margin"]
            print(f"  [MECH] Abstention logit margin: base={cp['base_unpatched']} -> ft={cp['ft_unpatched']} | peak patch={max(cp['patch_ft_into_base_by_layer'].items(), key=lambda x: x[1])}", flush=True)
        except Exception as e:
            print(f"  [ERROR] E4 Mech: {e}", flush=True)
            state["failed_jobs"]["e4_mech"] = str(e)[:400]
        _save()

    _save()
    (OUT_ROOT / "final_wave_e_report.json").write_text(json.dumps(state, indent=2))
    print(f"\nWAVE E COMPLETE in {state['elapsed_minutes']} min (~${state['est_incremental_usd']}) | E1={len(state['e1_grpo'])}, E2={len(state['e2_scale'])}, E3={len(state['e3_e5_e2e'])}, E4={'OK' if state['e4_mechanistic'] else 'NO'}, failed={len(state['failed_jobs'])}", flush=True)


if __name__ == "__main__":
    main()
