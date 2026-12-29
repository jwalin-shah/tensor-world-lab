#!/usr/bin/env python3
"""Track 3: Causal Analysis (Residual-Stream Activation Patching & Attention-Head Ablation).

Tests whether probed internal representations actually drive model behavior by:
  1. Residual-stream activation patching: patch layer `l` output from clean prompt into
     corrupted prompt and measure logit-difference recovery toward the clean target token.
  2. Attention-head ablation: zero out individual attention heads at layer `l` and measure
     change in gold-vs-distractor logit margin.
"""
from typing import Dict, List, Tuple
import torch
from tokenizers import Tokenizer


@torch.no_grad()
def _logit_diff(model, ids: List[int], tok_pos: int, tok_neg: int, device: torch.device) -> float:
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(x)[0, -1].float()
    return float(logits[tok_pos].item() - logits[tok_neg].item())


@torch.no_grad()
def run_residual_activation_patching(
    model,
    tok: Tokenizer,
    clean_prompt: str,
    corrupt_prompt: str,
    target_pos_str: str,
    target_neg_str: str,
    device: torch.device,
    max_seq: int = 256,
) -> Dict[str, object]:
    """Patch each layer's last-token residual activation from clean -> corrupt prompt."""
    model.eval()
    c_ids = tok.encode(clean_prompt).ids[-max_seq:]
    x_ids = tok.encode(corrupt_prompt).ids[-max_seq:]
    p_tok = tok.encode(target_pos_str).ids[0]
    n_tok = tok.encode(target_neg_str).ids[0]

    # 1. Capture clean layer activations
    n_layers = len(model.blocks)
    clean_acts = {}
    hooks = []
    for i, blk in enumerate(model.blocks):
        def _mk(idx):
            def _h(_m, _inp, out):
                clean_acts[idx] = out[:, -1:, :].detach().clone()
            return _h
        hooks.append(blk.register_forward_hook(_mk(i)))
    try:
        clean_ld = _logit_diff(model, c_ids, p_tok, n_tok, device)
    finally:
        for h in hooks:
            h.remove()

    corrupt_ld = _logit_diff(model, x_ids, p_tok, n_tok, device)
    denom = clean_ld - corrupt_ld

    # 2. Patch one layer at a time into corrupt run
    layer_recovery = {}
    for i, blk in enumerate(model.blocks):
        def _patch(_m, _inp, out, act=clean_acts[i]):
            patched = out.clone()
            patched[:, -1:, :] = act
            return patched
        h = blk.register_forward_hook(_patch)
        try:
            patched_ld = _logit_diff(model, x_ids, p_tok, n_tok, device)
        finally:
            h.remove()
        recovery = (patched_ld - corrupt_ld) / denom if abs(denom) > 1e-6 else 0.0
        layer_recovery[f"layer_{i}"] = {
            "patched_logit_diff": round(patched_ld, 4),
            "normalized_recovery": round(recovery, 4),
        }

    return {
        "clean_logit_diff": round(clean_ld, 4),
        "corrupt_logit_diff": round(corrupt_ld, 4),
        "layer_patching": layer_recovery,
    }


@torch.no_grad()
def run_attention_head_ablation(
    model,
    tok: Tokenizer,
    prompt: str,
    target_pos_str: str,
    target_neg_str: str,
    device: torch.device,
    max_seq: int = 256,
) -> Dict[str, object]:
    """Zero-ablate each attention head's contribution into o_proj and measure logit-diff drop."""
    model.eval()
    ids = tok.encode(prompt).ids[-max_seq:]
    p_tok = tok.encode(target_pos_str).ids[0]
    n_tok = tok.encode(target_neg_str).ids[0]
    base_ld = _logit_diff(model, ids, p_tok, n_tok, device)

    impacts = {}
    for l_idx, blk in enumerate(model.blocks):
        n_heads = blk.attn.n_heads
        hd = blk.attn.head_dim
        layer_imp = {}
        for h_idx in range(n_heads):
            def _ablate(_m, inp, hi=h_idx, head_dim=hd):
                x = inp[0].clone()
                x[:, :, hi * head_dim : (hi + 1) * head_dim] = 0.0
                return (x,)
            hk = blk.attn.o_proj.register_forward_pre_hook(_ablate)
            try:
                ab_ld = _logit_diff(model, ids, p_tok, n_tok, device)
            finally:
                hk.remove()
            layer_imp[f"head_{h_idx}"] = round(ab_ld - base_ld, 4)
        impacts[f"layer_{l_idx}"] = layer_imp

    return {"base_logit_diff": round(base_ld, 4), "head_ablation_delta": impacts}
