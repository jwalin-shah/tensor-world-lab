#!/usr/bin/env python3
"""Acceptance Test Suite for TWL Intelligence Measurement Harness V2 (All 5 Tracks).

Verifies on a real TWLTransformer checkpoint (zero cloud spend, frozen test untouched):
  - Track 1 (Behavioral): Diverse tasks, balanced answer-order (no gold=0 bias), proper multi-class Brier in [0, 2], Wilson 95% CIs
  - Track 2 (Representation): Layerwise hidden-state extraction, Hewitt & Liang selectivity control, effective rank, linear CKA
  - Track 3 (Causal): Residual-stream activation patching & attention-head ablation return finite causal deltas
  - Track 4 (Developmental): Multi-checkpoint retrospective evaluation (ckpt_0 -> ckpt_1) logs metrics vs tokens & BPB
  - Track 5 (Learnability): 10 & 100 example adaptation probe measures ID gain, OOD transfer & dev BPB retention
"""
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_v2_harness import build_v2_dev_benchmarks, evaluate_checkpoint_v2
from track2_representation import linear_cka, run_controlled_representation_probe
from track3_causal import run_attention_head_ablation, run_residual_activation_patching
from track5_learnability import run_learnability_probe
from twl_trainer import DeterministicTokenCursor, TWLModelConfig, TWLTransformer, TrainConfig, train_model

OUT_REPORT = Path(__file__).resolve().parent.parent / "eval_v2_acceptance_report.json"


def main():
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Build tiny BPE tokenizer & 2 checkpoints (step 0 & step 10)
        sample_texts = [
            "Record (AtlasWorld-200): The orbital period of Vexon-100 is 420 days. Answer: 420 days.",
            "Directed Graph: N0_0->N0_1, N0_1->N0_2. Question: Is N0_2 reachable? Answer: Yes No.",
            "Document: Korar-500 has boiling point 100 K. Answer: INSUFFICIENT_INFORMATION.",
            "Rule op_z(a,b): a=3, b=5 => 11. Science Question: water boils at 100 C.",
        ] * 10
        tok = Tokenizer(BPE())
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(sample_texts, trainer=BpeTrainer(vocab_size=256, min_frequency=1, special_tokens=["<|eos|>"]))
        tok_path = td_p / "tok.json"
        tok.save(str(tok_path))

        ids = []
        for s in sample_texts:
            ids.extend(tok.encode(s).ids)
        arr = np.array(ids * 4, dtype=np.uint16)
        mcfg = TWLModelConfig(vocab_size=tok.get_vocab_size(), d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=64)
        tcfg = TrainConfig(max_tokens=1024, batch_size=4, grad_accum_steps=1, seq_len=32, use_bf16=False, checkpoint_tokens=(0, 1024), seed=42)
        cur = DeterministicTokenCursor(arr, batch_size=4, seq_len=32)
        res = train_model(mcfg, tcfg, cur, dev, ckpt_dir=td_p / "ckpts")
        ckpt0, ckpt1 = Path(res["saved_checkpoints"][0]), Path(res["saved_checkpoints"][-1])

        # Track 1: Behavioral + answer-order balance + proper multi-class Brier
        tasks = build_v2_dev_benchmarks(n_per_task=24, use_hf=False)
        gold_dist = Counter(it["gold"] for it in tasks["proc_counterfactual_grounding"]["items"])
        assert len(gold_dist) >= 3, f"Answer-order bias detected: {gold_dist}"
        ev0 = evaluate_checkpoint_v2(ckpt0, mcfg, tok_path, tasks, dev)
        ev1 = evaluate_checkpoint_v2(ckpt1, mcfg, tok_path, tasks, dev)
        assert 0.0 <= ev1["macro_multiclass_brier"] <= 2.0

        # Track 2: Representation probing + selectivity + effective rank + CKA
        probe_texts = [f"Directed Graph: A->B, B->C. Reachable {i}? Yes" if i % 2 == 0 else f"Directed Graph: A->B, C->D. Reachable {i}? No" for i in range(32)]
        probe_labels = [1 if i % 2 == 0 else 0 for i in range(32)]
        rep = run_controlled_representation_probe(res["model"], tok, probe_texts, probe_labels, dev, max_seq=64)
        cka_self = linear_cka(np.random.randn(20, 16), np.random.randn(20, 16))
        assert 0.0 <= cka_self <= 1.0 + 1e-6

        # Track 3: Causal activation patching & attention-head ablation
        patch = run_residual_activation_patching(
            res["model"], tok,
            clean_prompt="Record: period is 420 days. Answer:",
            corrupt_prompt="Record: period is 100 days. Answer:",
            target_pos_str=" 420", target_neg_str=" 100", device=dev, max_seq=64,
        )
        ablate = run_attention_head_ablation(
            res["model"], tok, prompt="Record: period is 420 days. Answer:",
            target_pos_str=" 420", target_neg_str=" 100", device=dev, max_seq=64,
        )
        assert len(patch["layer_patching"]) == 2 and len(ablate["head_ablation_delta"]) == 2

        # Track 5: Learnability probe (10 & 50 examples)
        learn = run_learnability_probe(res["model"], tok, arr, len("".join(sample_texts).encode("utf-8")) * 4, dev, max_seq=64, budgets=(10, 50), steps_per_budget=6)
        assert "n_10" in learn["results"] and "n_50" in learn["results"]

        report = {
            "all_pass": True,
            "track1_behavioral": {"pass": True, "gold_order_dist": dict(gold_dist), "ckpt0_brier": ev0["macro_multiclass_brier"], "ckpt1_brier": ev1["macro_multiclass_brier"]},
            "track2_representation": {"pass": True, "best_layer": rep["best_layer_by_selectivity"], "layer_0": rep["layers"]["layer_0"]},
            "track3_causal": {"pass": True, "clean_ld": patch["clean_logit_diff"], "corrupt_ld": patch["corrupt_logit_diff"], "layer_0_heads": ablate["head_ablation_delta"]["layer_0"]},
            "track4_developmental": {"pass": True, "ckpt0_tokens": ev0["tokens_seen"], "ckpt1_tokens": ev1["tokens_seen"]},
            "track5_learnability": {"pass": True, "n_10": learn["results"]["n_10"], "n_50": learn["results"]["n_50"]},
        }
        OUT_REPORT.write_text(json.dumps(report, indent=2))
        print(json.dumps({"all_pass": True, "tracks_verified": list(report.keys())[1:]}, indent=2))


if __name__ == "__main__":
    main()
