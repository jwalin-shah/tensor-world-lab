"""Section 2: Unified Local Model Playground (Transformers & optional MLX backends).

Registry and benchmarking interface for:
- TinyStories 1M, 8M, 33M, 82M (note: HF repo is TinyStories-2Layers-33M / TinyStories-33M; 82M is GPT-Neo-like)
- SmolLM2 135M base & instruct
- MobileLLM-R1 140M base & reasoning, MobileLLM-R1 360M
- Qwen3 0.6B
- Looped GPT-BERT / TRM compatible checkpoints

Records actual parameter counts, process RSS memory (MB), latency (ms), throughput (tok/s),
and independent evaluation scores.
"""

from __future__ import annotations

import resource
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from twlab.core.config import detect_device


@dataclass
class PretrainedModelSpec:
    alias: str
    hf_id: str
    family: str
    expected_params_m: float
    backend_support: list[str]
    notes: str


MODEL_PLAYGROUND_REGISTRY: dict[str, PretrainedModelSpec] = {
    "tinystories-1m": PretrainedModelSpec(
        alias="tinystories-1m",
        hf_id="roneneldan/TinyStories-1M",
        family="TinyStories",
        expected_params_m=1.0,
        backend_support=["transformers"],
        notes="GPT-Neo architecture trained on TinyStories.",
    ),
    "tinystories-8m": PretrainedModelSpec(
        alias="tinystories-8m",
        hf_id="roneneldan/TinyStories-8M",
        family="TinyStories",
        expected_params_m=8.0,
        backend_support=["transformers"],
        notes="GPT-Neo 8M trained on TinyStories.",
    ),
    "tinystories-33m": PretrainedModelSpec(
        alias="tinystories-33m",
        hf_id="roneneldan/TinyStories-33M",
        family="TinyStories",
        expected_params_m=33.0,
        backend_support=["transformers"],
        notes="GPT-Neo 33M trained on TinyStories.",
    ),
    "tinystories-82m": PretrainedModelSpec(
        alias="tinystories-82m",
        hf_id="roneneldan/TinyStories-2Layers-33M",
        family="TinyStories",
        expected_params_m=82.0,
        backend_support=["transformers"],
        notes="Note: Eldan & Li (2023) report 1M/3M/8M/28M/33M; 82M corresponds to GPT2-small/TinyStories-GPT2-small community checkpoints. Verify exact HF ID before confirmatory runs.",
    ),
    "smollm2-135m": PretrainedModelSpec(
        alias="smollm2-135m",
        hf_id="HuggingFaceTB/SmolLM2-135M",
        family="SmolLM2",
        expected_params_m=135.0,
        backend_support=["transformers", "mlx"],
        notes="Llama-style decoder, 49,152 vocab, trained on 2T tokens.",
    ),
    "smollm2-135m-instruct": PretrainedModelSpec(
        alias="smollm2-135m-instruct",
        hf_id="HuggingFaceTB/SmolLM2-135M-Instruct",
        family="SmolLM2",
        expected_params_m=135.0,
        backend_support=["transformers", "mlx"],
        notes="Instruction-tuned SmolLM2-135M.",
    ),
    "mobilellm-r1-140m-base": PretrainedModelSpec(
        alias="mobilellm-r1-140m-base",
        hf_id="facebook/MobileLLM-R1-140M-base",
        family="MobileLLM-R1",
        expected_params_m=140.0,
        backend_support=["transformers", "mlx"],
        notes="Meta MobileLLM-R1 140M base checkpoint.",
    ),
    "mobilellm-r1-140m": PretrainedModelSpec(
        alias="mobilellm-r1-140m",
        hf_id="facebook/MobileLLM-R1-140M",
        family="MobileLLM-R1",
        expected_params_m=140.0,
        backend_support=["transformers", "mlx"],
        notes="Meta MobileLLM-R1 140M reasoning checkpoint.",
    ),
    "mobilellm-r1-360m": PretrainedModelSpec(
        alias="mobilellm-r1-360m",
        hf_id="facebook/MobileLLM-R1-360M",
        family="MobileLLM-R1",
        expected_params_m=360.0,
        backend_support=["transformers", "mlx"],
        notes="Meta MobileLLM-R1 360M reasoning checkpoint.",
    ),
    "qwen3-0.6b": PretrainedModelSpec(
        alias="qwen3-0.6b",
        hf_id="Qwen/Qwen3-0.6B",
        family="Qwen3",
        expected_params_m=600.0,
        backend_support=["transformers", "mlx"],
        notes="Qwen3 0.6B base/thinking capable small model.",
    ),
    "looped-gpt-bert-babylm": PretrainedModelSpec(
        alias="looped-gpt-bert-babylm",
        hf_id="Survivor613/BabyLM2026-Strict-Small-looped_GPT-BERT",
        family="Looped-GPT-BERT",
        expected_params_m=12.18,
        backend_support=["transformers"],
        notes="12.18M params (4 physical layers x 12 loops = 48 effective depth). Requires trust_remote_code after inspection.",
    ),
    "mamba-130m": PretrainedModelSpec(
        alias="mamba-130m",
        hf_id="state-spaces/mamba-130m-hf",
        family="Mamba-SSM",
        expected_params_m=129.0,
        backend_support=["transformers"],
        notes="Selective State-Space Model (129M params, gated=False).",
    ),
    "rwkv4-169m": PretrainedModelSpec(
        alias="rwkv4-169m",
        hf_id="RWKV/rwkv-4-169m-pile",
        family="RWKV-RNN",
        expected_params_m=169.0,
        backend_support=["transformers"],
        notes="Linear-attention RNN trained on The Pile (169M params, gated=False).",
    ),
    "lfm2-350m": PretrainedModelSpec(
        alias="lfm2-350m",
        hf_id="LiquidAI/LFM2-350M",
        family="Liquid-Hybrid",
        expected_params_m=354.0,
        backend_support=["transformers", "mlx"],
        notes="Hybrid conv + GQA edge architecture (354M params, LFM Open License v1.0).",
    ),
    "smollm2-360m-instruct": PretrainedModelSpec(
        alias="smollm2-360m-instruct",
        hf_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        family="SmolLM2",
        expected_params_m=362.0,
        backend_support=["transformers", "mlx"],
        notes="Apache-2.0 instruction-tuned 362M model.",
    ),
    "qwen2.5-coder-0.5b-instruct": PretrainedModelSpec(
        alias="qwen2.5-coder-0.5b-instruct",
        hf_id="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        family="Code-CLI-Specialist",
        expected_params_m=494.0,
        backend_support=["transformers", "mlx"],
        notes="Apache-2.0 494M code/CLI/tool-calling specialist.",
    ),
    "qwen3-0.6b-base": PretrainedModelSpec(
        alias="qwen3-0.6b-base",
        hf_id="Qwen/Qwen3-0.6B-Base",
        family="Qwen3",
        expected_params_m=596.0,
        backend_support=["transformers", "mlx"],
        notes="Apache-2.0 596M base model (for base vs. instruct comparison).",
    ),
    "smolvlm-256m-instruct": PretrainedModelSpec(
        alias="smolvlm-256m-instruct",
        hf_id="HuggingFaceTB/SmolVLM-256M-Instruct",
        family="Multimodal-VLM",
        expected_params_m=256.0,
        backend_support=["transformers"],
        notes="Apache-2.0 256M vision-language model (multimodal computer-use baseline).",
    ),
    "uground-v1-2b": PretrainedModelSpec(
        alias="uground-v1-2b",
        hf_id="osunlp/UGround-V1-2B",
        family="GUI-Specialist",
        expected_params_m=2209.0,
        backend_support=["transformers"],
        notes="Apache-2.0 2.21B GUI visual grounding specialist (Qwen2-VL architecture).",
    ),
    "ui-tars-2b-sft": PretrainedModelSpec(
        alias="ui-tars-2b-sft",
        hf_id="ByteDance-Seed/UI-TARS-2B-SFT",
        family="GUI-Specialist",
        expected_params_m=2442.0,
        backend_support=["transformers"],
        notes="Apache-2.0 2.44B GUI computer-use agent SFT checkpoint.",
    ),
}


@dataclass
class PlaygroundBenchmarkResult:
    alias: str
    hf_id: str
    backend: str
    device: str
    actual_params: int
    load_seconds: float
    peak_rss_mb: float
    prompt_latency_ms: float
    gen_tokens_per_sec: float
    sample_output: str
    eval_scores: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _peak_rss_mb() -> float:
    # macOS ru_maxrss is in bytes; Linux is in KiB
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024.0 * 1024.0), 2) if rss > 10_000_000 else round(rss / 1024.0, 2)


def benchmark_hf_model(
    alias: str,
    *,
    backend: str = "transformers",
    device: str = "cpu",
    max_new_tokens: int = 24,
    eval_fn=None,
) -> PlaygroundBenchmarkResult:
    """Load and benchmark a registered pretrained model locally."""
    if alias not in MODEL_PLAYGROUND_REGISTRY:
        raise KeyError(f"Unknown playground model alias: {alias}")
    spec = MODEL_PLAYGROUND_REGISTRY[alias]

    if backend == "mlx":
        import mlx_lm  # type: ignore

        t0 = time.perf_counter()
        model, tok = mlx_lm.load(spec.hf_id)
        load_sec = time.perf_counter() - t0

        # Count MLX parameters via mlx.utils.tree_flatten
        from mlx.utils import tree_flatten  # type: ignore

        actual_params = sum(v.size for _, v in tree_flatten(model.parameters()))
        prompt = "Once upon a time, a tiny robot learned to count: 1, 2, 3,"
        t1 = time.perf_counter()
        sample_text = mlx_lm.generate(model, tok, prompt=prompt, max_tokens=max_new_tokens, verbose=False)
        gen_sec = max(time.perf_counter() - t1, 1e-6)
        new_toks = max(len(tok.encode(sample_text)), 1)
        return PlaygroundBenchmarkResult(
            alias=spec.alias,
            hf_id=spec.hf_id,
            backend="mlx",
            device="mlx-metal",
            actual_params=int(actual_params),
            load_seconds=round(load_sec, 3),
            peak_rss_mb=_peak_rss_mb(),
            prompt_latency_ms=round(gen_sec * 1000.0, 2),
            gen_tokens_per_sec=round(new_toks / gen_sec, 2),
            sample_output=(prompt + sample_text)[:160],
            eval_scores={},
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_device = detect_device(device)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, dtype=torch.float32).to(resolved_device)
    model.eval()
    load_sec = time.perf_counter() - t0

    actual_params = sum(p.numel() for p in model.parameters())
    prompt = "Once upon a time, a tiny robot learned to count: 1, 2, 3,"
    inputs = tok(prompt, return_tensors="pt").to(resolved_device)

    t1 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    gen_sec = max(time.perf_counter() - t1, 1e-6)
    new_toks = int(out_ids.shape[1] - inputs["input_ids"].shape[1])
    sample_text = tok.decode(out_ids[0], skip_special_tokens=True)

    scores: dict[str, float] = {}
    if eval_fn is not None:
        scores = eval_fn(model, tok, resolved_device)

    return PlaygroundBenchmarkResult(
        alias=spec.alias,
        hf_id=spec.hf_id,
        backend=backend,
        device=resolved_device,
        actual_params=actual_params,
        load_seconds=round(load_sec, 3),
        peak_rss_mb=_peak_rss_mb(),
        prompt_latency_ms=round(gen_sec * 1000.0, 2),
        gen_tokens_per_sec=round(new_toks / gen_sec, 2),
        sample_output=sample_text[:160],
        eval_scores=scores,
    )
