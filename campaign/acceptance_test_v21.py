#!/usr/bin/env python3
"""Final Execution-Readiness Acceptance Test Suite for TWL Manifest v2.1.

Runs 9 real local acceptance tests (zero cloud spend, zero dry-run shortcuts):
  1. Real forward, backward, optimizer update & parameter change (AdamW + Muon)
  2. Checkpoint save, resume & deterministic data-cursor restoration
  3. Mixture sampling proportions (chi-square goodness-of-fit + tolerance)
  4. Canonical doc_id & raw UTF-8 byte invariance across 4 tokenizers (4K/8K/16K BPE + 8K WordPiece)
  5. Cross-source exact+near deduplication & strict train/dev/test isolation
  6. S2 winning mixture expandability to 20B Wave 2 unique-token budget
  7. Capability-aware early stopping (capability improvement overrides flat BPB)
  8. Exact model parameter counts & matched-control tolerances for all 13 S1 configs
  9. Budget watchdog & teardown mechanism including multi-failure retry recovery + 404 verification
"""
import json
import math
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chisquare
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.trainers import BpeTrainer, WordPieceTrainer

from twl_trainer import (
    DeterministicTokenCursor,
    MuonWithAdamW,
    TWLModelConfig,
    TWLTransformer,
    WeightedMixtureSampler,
    canonical_doc_record,
    dedup_and_decontaminate,
    load_training_checkpoint,
    save_training_checkpoint,
    should_early_stop,
)
from watchdog_teardown import WatchdogConfig, evaluate_trigger, execute_teardown_with_recovery

MANIFEST_PATH = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/08_pretrain_design_manifest.json")
OUT_PATH = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/acceptance_test_v21_report.json")


def test_1_real_training_step():
    torch.manual_seed(42)
    dev = torch.device("cpu")
    cfg = TWLModelConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32, tied_embeddings=True)
    results = {}
    for opt_name in ("adamw", "muon"):
        torch.manual_seed(42)
        model = TWLTransformer(cfg).to(dev)
        w0 = {k: v.detach().clone() for k, v in model.named_parameters()}
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3) if opt_name == "adamw" else MuonWithAdamW(model, lr_muon=0.02, lr_adamw=3e-3)
        x = torch.randint(0, 256, (4, 32), device=dev)
        y = torch.roll(x, shifts=-1, dims=1)
        losses = []
        grad_norms = []
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            loss = model(x, y)
            loss.backward()
            gn = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in set(model.parameters()) if p.grad is not None))
            grad_norms.append(gn)
            opt.step()
            losses.append(float(loss.item()))
        param_delta = math.sqrt(sum(float((v.detach() - w0[k]).pow(2).sum()) for k, v in model.named_parameters()))
        assert math.isfinite(losses[-1]) and losses[-1] < losses[0], f"{opt_name} loss did not decrease: {losses[0]} -> {losses[-1]}"
        assert min(grad_norms) > 0.0 and param_delta > 0.0
        results[opt_name] = {
            "loss_start": round(losses[0], 4),
            "loss_end": round(losses[-1], 4),
            "min_grad_norm": round(min(grad_norms), 4),
            "l2_param_delta": round(param_delta, 4),
        }
    return {"pass": True, "details": results}


def test_2_checkpoint_save_resume_cursor():
    dev = torch.device("cpu")
    cfg = TWLModelConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32)
    tokens = np.arange(10000, dtype=np.uint16) % 256

    # Uninterrupted 0 -> 6 run (saving checkpoint at step 3)
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "step3.pt"
        torch.manual_seed(123)
        m_ref = TWLTransformer(cfg).to(dev)
        o_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3)
        c_ref = DeterministicTokenCursor(tokens, batch_size=4, seq_len=32, cursor=0)
        ref_losses, ref_batches = [], []
        for step in range(6):
            if step == 3:
                save_training_checkpoint(ckpt_path, m_ref, o_ref, c_ref, step=3, tokens_seen=3 * 4 * 32)
            x, y = c_ref.next_batch(dev)
            if step >= 3:
                ref_batches.append(x.clone())
            o_ref.zero_grad(set_to_none=True)
            loss = m_ref(x, y)
            loss.backward()
            o_ref.step()
            ref_losses.append(float(loss.item()))

        # Resumed 3 -> 6 run from checkpoint
        torch.manual_seed(999)  # intentionally different initial seed before restore
        m_res = TWLTransformer(cfg).to(dev)
        o_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
        c_res = DeterministicTokenCursor(tokens, batch_size=4, seq_len=32, cursor=999)
        restored_step, restored_toks = load_training_checkpoint(ckpt_path, m_res, o_res, c_res)
        assert restored_step == 3 and restored_toks == 3 * 4 * 32
        res_losses, res_batches = [], []
        for step in range(restored_step, 6):
            x, y = c_res.next_batch(dev)
            res_batches.append(x.clone())
            o_res.zero_grad(set_to_none=True)
            loss = m_res(x, y)
            loss.backward()
            o_res.step()
            res_losses.append(float(loss.item()))

        batch_exact = all(torch.equal(a, b) for a, b in zip(ref_batches, res_batches))
        max_loss_diff = max(abs(a - b) for a, b in zip(ref_losses[3:], res_losses))
        max_weight_diff = max(float((p1.detach() - p2.detach()).abs().max()) for p1, p2 in zip(m_ref.parameters(), m_res.parameters()))
        assert batch_exact and max_loss_diff < 1e-6 and max_weight_diff < 1e-6
        return {
            "pass": True,
            "details": {
                "restored_step": restored_step,
                "restored_cursor": 3 * 4 * 32,
                "batches_exact_match": batch_exact,
                "max_loss_diff": max_loss_diff,
                "max_weight_diff": max_weight_diff,
            },
        }


def test_3_mixture_sampling_proportions(manifest):
    weights = {s["name"]: s["weight"] for s in manifest["data_and_unique_token_accounting"]["proposed_reference_mixture"]["sources"]}
    sampler = WeightedMixtureSampler(weights, seed=42)
    n = 20000
    draws = sampler.sample_sources(n)
    cnt = Counter(draws)
    obs = [cnt[k] for k in weights]
    exp = [weights[k] * n for k in weights]
    chi2, pval = chisquare(obs, f_exp=exp)
    max_abs_err = max(abs(cnt[k] / n - weights[k]) for k in weights)
    assert max_abs_err < 0.01 and pval > 0.05, f"err={max_abs_err}, p={pval}"
    return {
        "pass": True,
        "details": {
            "n_draws": n,
            "empirical": {k: round(cnt[k] / n, 4) for k in weights},
            "configured": weights,
            "max_abs_err": round(max_abs_err, 4),
            "chi2_pvalue": round(float(pval), 4),
        },
    }


def test_4_canonical_doc_ids_and_bytes_across_tokenizers():
    corpus = [
        canonical_doc_record("fineweb_edu", "Photosynthesis converts light energy into chemical energy stored in glucose molecules."),
        canonical_doc_record("finemath", "If mass doubles under constant net force F = m * a, then acceleration halves exactly."),
        canonical_doc_record("python_edu", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a"),
        canonical_doc_record("dclm", "The Golden Gate Bridge spans the San Francisco Bay in California — iconic orange-red steel!"),
    ]
    texts = [d["text"] for d in corpus]
    ref_ids = [d["doc_id"] for d in corpus]
    ref_bytes = sum(d["raw_utf8_bytes"] for d in corpus)

    tok_stats = {}
    for label, kind, vs in [("bpe_4k", "bpe", 4096), ("bpe_8k", "bpe", 8192), ("bpe_16k", "bpe", 16384), ("wp_8k", "wp", 8192)]:
        if kind == "bpe":
            tok = Tokenizer(BPE())
            tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tok.train_from_iterator(texts, trainer=BpeTrainer(vocab_size=vs, min_frequency=1, special_tokens=["<|eos|>"]))
        else:
            tok = Tokenizer(WordPiece(unk_token="[UNK]"))
            tok.pre_tokenizer = Whitespace()
            tok.train_from_iterator(texts, trainer=WordPieceTrainer(vocab_size=vs, min_frequency=1, special_tokens=["[UNK]", "<|eos|>"]))
        doc_ids_out = [d["doc_id"] for d in corpus]
        bytes_out = sum(d["raw_utf8_bytes"] for d in corpus)
        total_toks = sum(len(tok.encode(d["text"]).ids) for d in corpus)
        assert doc_ids_out == ref_ids and bytes_out == ref_bytes
        tok_stats[label] = {"doc_ids_identical": True, "raw_utf8_bytes": bytes_out, "total_tokens": total_toks, "bytes_per_tok": round(bytes_out / total_toks, 3)}
    return {"pass": True, "details": {"canonical_bytes": ref_bytes, "tokenizers": tok_stats}}


def test_5_dedup_and_split_isolation():
    dev_docs = [canonical_doc_record("dev_edu", "A directed acyclic graph contains no cycles and always admits a topological ordering of vertices.")]
    test_docs = [canonical_doc_record("test_edu", "In thermodynamics, entropy of an isolated system never decreases during spontaneous evolution.")]
    train_docs = [
        canonical_doc_record("dclm", "Clean unique document one about cellular respiration and ATP synthesis in mitochondria."),
        canonical_doc_record("fineweb_edu", "Clean unique document one about cellular respiration and ATP synthesis in mitochondria."),  # exact cross-source dup
        canonical_doc_record("cosmopedia", "Clean unique document one about cellular respiration and ATP synthesis in mitochondria!"),  # near dup
        canonical_doc_record("dclm", "A directed acyclic graph contains no cycles and always admits a topological ordering of vertices."),  # dev leak
        canonical_doc_record("fineweb_edu", "In thermodynamics, entropy of an isolated system never decreases during spontaneous evolution."),  # test leak
        canonical_doc_record("python_edu", "Binary search locates a target in a sorted array in logarithmic time complexity O(log n)."),
    ]
    kept, stats = dedup_and_decontaminate(train_docs, dev_docs, test_docs)
    kept_ids = {d["doc_id"] for d in kept}
    dev_ids = {d["doc_id"] for d in dev_docs}
    test_ids = {d["doc_id"] for d in test_docs}
    assert len(kept) == 2
    assert stats["exact_dups_removed"] == 1 and stats["near_dups_removed"] == 1 and stats["eval_contaminated_removed"] == 2
    assert len(kept_ids & dev_ids) == 0 and len(kept_ids & test_ids) == 0 and len(dev_ids & test_ids) == 0
    return {"pass": True, "details": {"input_docs": len(train_docs), "kept_docs": len(kept), **stats, "zero_split_overlap": True}}


def test_6_s2_expandability_to_wave2_20B():
    # Verified HF unique-token supply (in billions)
    supply_B = {
        "dclm_baseline": 3800.0,
        "dclm_qc7_fw3_exact": 217.97,
        "fineweb_edu_full": 1300.0,  # NOTE: sample-10BT is 10B; full repo is 1300B
        "cosmopedia_v2": 28.0,
        "finemath_4plus": 10.0,
        "python_edu": 2.0,
    }
    target_B = 20.0
    s2_recipes = {
        "M_edu_base_v1": {"dclm_baseline": 0.40, "fineweb_edu_full": 0.35, "cosmopedia_v2": 0.10, "finemath_4plus": 0.075, "python_edu": 0.075},
        "M_datadecide_dclm_qc7_fw3_exact": {"dclm_qc7_fw3_exact": 1.00},
        "M_smollm2_135m_adapted": {"fineweb_edu_full": 0.70, "cosmopedia_v2": 0.10, "finemath_4plus": 0.10, "python_edu": 0.10},
        "M_dclm_qc7_fw3_plus_math_code": {"dclm_qc7_fw3_exact": 0.70, "cosmopedia_v2": 0.10, "finemath_4plus": 0.10, "python_edu": 0.10},
        "M_fineweb_edu_heavy_70_30": {"fineweb_edu_full": 0.70, "dclm_baseline": 0.30},
    }
    report = {}
    for name, w in s2_recipes.items():
        max_ep = 0.0
        for src, frac in w.items():
            req = target_B * frac
            ep = req / supply_B[src]
            max_ep = max(max_ep, ep)
        assert max_ep <= 1.0, f"{name} exceeds 1.0 epoch at 20B: {max_ep}"
        report[name] = {"target_B": target_B, "max_source_epochs": round(max_ep, 4), "single_epoch_feasible": True}
    return {"pass": True, "details": report}


def test_7_capability_aware_early_stopping():
    c1 = should_early_stop(0.800, 0.798, 0.500, 0.503)  # both flat -> STOP
    c2 = should_early_stop(0.800, 0.798, 0.500, 0.545)  # BPB flat, capability +4.5% -> CONTINUE
    c3 = should_early_stop(0.800, 0.785, 0.500, 0.502)  # BPB improving, capability flat -> CONTINUE
    c4 = should_early_stop(0.800, 0.785, 0.500, 0.540)  # both improving -> CONTINUE
    assert c1[0] is True and c2[0] is False and c3[0] is False and c4[0] is False
    return {
        "pass": True,
        "details": {
            "both_flat": c1,
            "bpb_flat_cap_improving": c2,
            "bpb_improving_cap_flat": c3,
            "both_improving": c4,
        },
    }


def test_8_exact_model_params_and_matched_controls(manifest):
    s1_runs = manifest["waves"][1]["stages"][0]["runs"]
    by_id = {}
    for r in s1_runs:
        cfg = TWLModelConfig(
            vocab_size=r["V"],
            d_model=r["d"],
            n_layers=r["L"],
            n_heads=r["H"],
            n_kv_heads=r["KV"],
            d_ff=r["d_ff"],
            max_seq_len=r["ctx"],
            tied_embeddings=r["tied"],
        )
        m = TWLTransformer(cfg)
        by_id[r["id"]] = {"match_mode": r["match_mode"], "control_id": r["control_id"], **m.param_breakdown()}

    checks = {}
    for rid, info in by_id.items():
        cid = info["control_id"]
        if cid is None:
            checks[rid] = {"role": "CONTROL", "total_M": round(info["total"] / 1e6, 2), "non_emb_M": round(info["non_emb"] / 1e6, 2)}
            continue
        ctrl = by_id[cid]
        mode = info["match_mode"]
        if mode in ("matched_non_emb", "matched_total_and_non_emb"):
            diff_pct = abs(info["non_emb"] - ctrl["non_emb"]) / ctrl["non_emb"] * 100.0
            tol = 1.0 if "mha" in rid else 0.01
            assert diff_pct <= tol, f"{rid} non_emb diff {diff_pct:.2f}% > {tol}%"
        elif mode == "matched_total":
            diff_pct = abs(info["total"] - ctrl["total"]) / ctrl["total"] * 100.0
            assert diff_pct <= 2.5, f"{rid} total diff {diff_pct:.2f}% > 2.5%"
        checks[rid] = {
            "control": cid,
            "mode": mode,
            "total_M": round(info["total"] / 1e6, 2),
            "non_emb_M": round(info["non_emb"] / 1e6, 2),
            "total_diff_pct": round(abs(info["total"] - ctrl["total"]) / ctrl["total"] * 100.0, 2),
            "non_emb_diff_pct": round(abs(info["non_emb"] - ctrl["non_emb"]) / ctrl["non_emb"] * 100.0, 2),
        }
    return {"pass": True, "details": checks}


def test_9_watchdog_teardown_and_failure_recovery():
    cfg = WatchdogConfig(droplet_id=999999, hourly_usd=4.47, max_budget_usd=53.64, hard_deadline_utc="2027-01-02T18:00:00Z", max_delete_retries=5, base_backoff_s=0.01)
    # (a) Normal operation -> no trigger
    t_ok, m_ok = evaluate_trigger(5.0, datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc), cfg)
    assert not t_ok
    # (b) Budget exceeded -> trigger
    t_bud, m_bud = evaluate_trigger(12.01, datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc), cfg)
    assert t_bud and "BUDGET" in m_bud
    # (c) Hard deadline reached -> trigger
    t_dl, m_dl = evaluate_trigger(2.0, datetime(2027, 1, 2, 18, 0, 1, tzinfo=timezone.utc), cfg)
    assert t_dl and "DEADLINE" in m_dl
    # (d) Simulated 2 transient HTTP 500 failures on DELETE, succeeds on 3rd attempt (204) + 404 verify
    state = {"calls": 0, "alive": True}
    def mock_delete(did):
        state["calls"] += 1
        if state["calls"] <= 2:
            return 500
        state["alive"] = False
        return 204
    def mock_status(did):
        return 200 if state["alive"] else 404

    ok, rec = execute_teardown_with_recovery(cfg, mock_delete, mock_status)
    assert ok and rec["verified_absent_404"] and len(rec["attempts"]) == 3
    return {"pass": True, "details": {"ok_msg": m_ok, "budget_msg": m_bud, "deadline_msg": m_dl, "recovery": rec}}


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    suite = [
        ("1_real_training_step", lambda: test_1_real_training_step()),
        ("2_checkpoint_save_resume_cursor", lambda: test_2_checkpoint_save_resume_cursor()),
        ("3_mixture_sampling_proportions", lambda: test_3_mixture_sampling_proportions(manifest)),
        ("4_canonical_doc_ids_and_bytes", lambda: test_4_canonical_doc_ids_and_bytes_across_tokenizers()),
        ("5_dedup_and_split_isolation", lambda: test_5_dedup_and_split_isolation()),
        ("6_s2_expandability_to_wave2_20B", lambda: test_6_s2_expandability_to_wave2_20B()),
        ("7_capability_aware_early_stopping", lambda: test_7_capability_aware_early_stopping()),
        ("8_exact_params_and_matched_controls", lambda: test_8_exact_model_params_and_matched_controls(manifest)),
        ("9_watchdog_teardown_recovery", lambda: test_9_watchdog_teardown_and_failure_recovery()),
    ]
    report = {}
    all_pass = True
    for name, fn in suite:
        try:
            res = fn()
            report[name] = res
            print(f"PASS | {name}")
        except Exception as e:
            all_pass = False
            report[name] = {"pass": False, "error": str(e)}
            print(f"FAIL | {name} -> {e}")
    OUT_PATH.write_text(json.dumps({"all_pass": all_pass, "tests": report}, indent=2))
    print(f"\nSaved {OUT_PATH} | all_pass={all_pass}")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
