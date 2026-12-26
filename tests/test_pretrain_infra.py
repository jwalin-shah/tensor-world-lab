"""Unit & smoke tests for Small Model Pretraining Infrastructure (Sections 2-8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from twlab.pretrain.corpus import (
    DEFAULT_PUBLIC_MIXTURE,
    make_local_smoke_corpus_streams,
    save_corpus_manifest,
    stream_interleaved_mixture,
)
from twlab.pretrain.eval_suite import (
    build_heldout_eval_suite,
    deterministic_non_neural_baseline,
    evaluate_predictor_on_suite,
)
from twlab.pretrain.model import PRESET_CONFIGS, TWLTransformerLM
from twlab.pretrain.playground import MODEL_PLAYGROUND_REGISTRY
from twlab.pretrain.tokenizer_exp import run_tokenizer_comparison
from twlab.pretrain.trainer import PretrainRunConfig, run_pretrain


def test_exact_parameter_accounting_10m_30m_125m():
    p10 = TWLTransformerLM(PRESET_CONFIGS["10m"]).parameter_accounting()
    p30 = TWLTransformerLM(PRESET_CONFIGS["30m"]).parameter_accounting()
    p125 = TWLTransformerLM(PRESET_CONFIGS["125m"]).parameter_accounting()

    assert 9_500_000 <= p10["total_params"] <= 10_500_000
    assert 29_000_000 <= p30["total_params"] <= 31_000_000
    assert 122_000_000 <= p125["total_params"] <= 127_000_000
    assert p10["breakdown"]["lm_head_untied"] == 0


def test_public_corpus_streaming_dedup_and_no_split_leakage(tmp_path: Path):
    weights = {s.name: s.weight for s in DEFAULT_PUBLIC_MIXTURE}
    bundle = stream_interleaved_mixture(
        make_local_smoke_corpus_streams(seed=42), weights, seed=42, max_docs=300
    )
    assert bundle["axioms_data_included"] is False
    train_hashes = {d["doc_hash"] for d in bundle["splits"]["train"]}
    val_hashes = {d["doc_hash"] for d in bundle["splits"]["val"]}
    test_hashes = {d["doc_hash"] for d in bundle["splits"]["test"]}
    assert train_hashes.isdisjoint(val_hashes)
    assert train_hashes.isdisjoint(test_hashes)
    assert val_hashes.isdisjoint(test_hashes)

    manifest_path = save_corpus_manifest(bundle, tmp_path / "corpus_manifest.json")
    assert manifest_path.exists()


def test_tokenizer_4k_8k_16k_trained_on_train_only(tmp_path: Path):
    weights = {s.name: s.weight for s in DEFAULT_PUBLIC_MIXTURE}
    bundle = stream_interleaved_mixture(
        make_local_smoke_corpus_streams(seed=42), weights, seed=42, max_docs=400
    )
    train_texts = [d["text"] for d in bundle["splits"]["train"]]
    rows = run_tokenizer_comparison(
        train_texts, tmp_path / "toks", vocab_sizes=(4096, 8192, 16384), include_smollm2=False
    )
    assert len(rows) == 3
    for r in rows:
        assert r.mean_bytes_per_token > 1.0
        assert r.emb_params_untied_d256 == 2 * r.emb_params_tied_d256


def test_pretrain_adamw_muon_and_interruption_recovery(tmp_path: Path):
    cfg = PRESET_CONFIGS["smoke"]
    rng = np.random.default_rng(7)
    tr_toks = rng.integers(0, cfg.vocab_size, size=8000, dtype=np.int32)
    va_toks = rng.integers(0, cfg.vocab_size, size=2000, dtype=np.int32)

    # 1. AdamW with milestone + resume
    out_adam = tmp_path / "adamw"
    rc1 = PretrainRunConfig(
        run_id="SMOKE-ADAM-1",
        model_preset="smoke",
        optimizer="adamw",
        device="cpu",
        batch_size=4,
        seq_len=64,
        max_tokens=1024,
        eval_interval_steps=2,
        checkpoint_milestones=[512, 1024],
    )
    m1 = run_pretrain(cfg, rc1, tr_toks, va_toks, out_adam, resume=False)
    assert m1["tokens_seen"] == 1024
    assert (out_adam / "checkpoints" / "tokens_512.pt").exists()

    # Resume to 2048 tokens
    rc2 = PretrainRunConfig(
        run_id="SMOKE-ADAM-1",
        model_preset="smoke",
        optimizer="adamw",
        device="cpu",
        batch_size=4,
        seq_len=64,
        max_tokens=2048,
        eval_interval_steps=2,
        checkpoint_milestones=[512, 1024, 2048],
    )
    m2 = run_pretrain(cfg, rc2, tr_toks, va_toks, out_adam, resume=True)
    assert m2["tokens_seen"] == 2048
    assert m2["steps_completed"] > m1["steps_completed"]

    # 2. Separate Muon optimizer check
    out_muon = tmp_path / "muon"
    rc_muon = PretrainRunConfig(
        run_id="SMOKE-MUON-1",
        model_preset="smoke",
        optimizer="muon",
        device="cpu",
        batch_size=4,
        seq_len=64,
        max_tokens=1024,
        eval_interval_steps=2,
        checkpoint_milestones=[1024],
    )
    m_muon = run_pretrain(cfg, rc_muon, tr_toks, va_toks, out_muon, resume=False)
    assert m_muon["tokens_seen"] == 1024
    assert m_muon["final_val_loss"] > 0.0


def test_independent_9domain_eval_suite_and_registry():
    from twlab.pretrain.eval_suite import check_ngram_contamination

    suite = build_heldout_eval_suite()
    domains = {t.domain for t in suite}
    assert len(domains) == 9
    assert len(suite) == 180
    res = evaluate_predictor_on_suite(deterministic_non_neural_baseline, suite)
    assert res["overall_acc"] >= 0.90
    assert "overall_ci95" in res
    assert {"memorization", "interpolation", "ood"} == set(res["by_regime"].keys())
    contam = check_ngram_contamination(["unrelated clean training document about physics"], suite, n=13)
    assert contam["contaminated_task_count"] == 0
    assert "tinystories-1m" in MODEL_PLAYGROUND_REGISTRY
    assert "smollm2-135m" in MODEL_PLAYGROUND_REGISTRY
    assert "mobilellm-r1-140m" in MODEL_PLAYGROUND_REGISTRY
    assert "qwen3-0.6b" in MODEL_PLAYGROUND_REGISTRY
    assert "mamba-130m" in MODEL_PLAYGROUND_REGISTRY
    assert "lfm2-350m" in MODEL_PLAYGROUND_REGISTRY
    assert "uground-v1-2b" in MODEL_PLAYGROUND_REGISTRY


def test_mlx_numerical_parity_and_structured_jepa():
    from twlab.benchmarks.jepa_structured import run_structured_jepa_benchmark
    from twlab.pretrain.mlx_trainer import verify_mlx_pytorch_numerical_parity

    parity = verify_mlx_pytorch_numerical_parity(PRESET_CONFIGS["smoke"], seed=42)
    assert parity["parity_passed"] is True
    assert parity["pt_params"] == parity["mlx_params"]

    jepa_res = {r.model_name: r for r in run_structured_jepa_benchmark(seed=42, epochs=25)}
    assert jepa_res["structured-jepa-vicreg"].distractor_invariance_cos > jepa_res["structured-pixel-ae"].distractor_invariance_cos


def test_custom_data_ablations_remain_disabled():
    cfg_path = Path("configs/pretrain/custom_data_ablations_DISABLED.yaml")
    data = yaml.safe_load(cfg_path.read_text())
    assert data["enabled"] is False
    for ab in data["ablations"].values():
        assert ab["enabled"] is False
