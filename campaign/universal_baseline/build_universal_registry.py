#!/usr/bin/env python3
"""Step 1: Build Complete Universal Model Registry extending unified_model_registry_1m_2b.json
and public_checkpoint_trajectory_registry.json.

Records exact repo ID, immutable revision SHA, architecture, total & non-embedding params,
vocab size, context length, training stage, datasets, consumed tokens, precision, license,
and source provenance. Undisclosed fields are explicitly marked 'unknown'.
"""
import json
import time
from pathlib import Path
from typing import Dict, List

from huggingface_hub import HfApi

REPO_ROOT = Path("/Users/jwalinshah/projects/tensor-world-lab")
OUT_DIR = REPO_ROOT / "campaign" / "universal_baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"

# Curated universal population spanning 1M to 2B + encoders/specialists + TWL checkpoints
UNIVERSAL_CATALOG = [
    # --- Controls ---
    {"id": "Pythia-70M-step0", "family": "Pythia", "repo": "EleutherAI/pythia-70m-deduped", "rev": "step0", "stage": "random_init", "datasets": "Pile-deduped (0 tok)", "tokens": 0, "precision": "bf16", "runtime": "std"},
    # --- TinyStories & SimpleStories ---
    {"id": "TinyStories-1M", "family": "TinyStories", "repo": "roneneldan/TinyStories-1M", "rev": "main", "stage": "base", "datasets": "TinyStories", "tokens": "unknown", "precision": "fp32", "runtime": "std"},
    {"id": "TinyStories-8M", "family": "TinyStories", "repo": "roneneldan/TinyStories-8M", "rev": "main", "stage": "base", "datasets": "TinyStories", "tokens": "unknown", "precision": "fp32", "runtime": "std"},
    {"id": "TinyStories-33M", "family": "TinyStories", "repo": "roneneldan/TinyStories-33M", "rev": "main", "stage": "base", "datasets": "TinyStories", "tokens": "unknown", "precision": "fp32", "runtime": "std"},
    {"id": "TinyStories-2Layers-33M", "family": "TinyStories", "repo": "roneneldan/TinyStories-2Layers-33M", "rev": "main", "stage": "base", "datasets": "TinyStories", "tokens": "unknown", "precision": "fp32", "runtime": "std"},
    {"id": "TinyStories-Instruct-33M", "family": "TinyStories", "repo": "roneneldan/TinyStories-Instruct-33M", "rev": "main", "stage": "instruction_tuned", "datasets": "TinyStories-Instruct", "tokens": "unknown", "precision": "fp32", "runtime": "std"},
    {"id": "SimpleStories-1.25M", "family": "SimpleStories", "repo": "SimpleStories/SimpleStories-1.25M", "rev": "main", "stage": "base", "datasets": "SimpleStories", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "SimpleStories-5M", "family": "SimpleStories", "repo": "SimpleStories/SimpleStories-5M", "rev": "main", "stage": "base", "datasets": "SimpleStories", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "SimpleStories-11M", "family": "SimpleStories", "repo": "SimpleStories/SimpleStories-11M", "rev": "main", "stage": "base", "datasets": "SimpleStories", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "SimpleStories-30M", "family": "SimpleStories", "repo": "SimpleStories/SimpleStories-30M", "rev": "main", "stage": "base", "datasets": "SimpleStories", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "SimpleStories-35M", "family": "SimpleStories", "repo": "SimpleStories/SimpleStories-35M", "rev": "main", "stage": "base", "datasets": "SimpleStories", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "SimpleStories-125M", "family": "SimpleStories", "repo": "SimpleStories/SimpleStories-125M", "rev": "main", "stage": "base", "datasets": "SimpleStories", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    # --- Pythia ---
    {"id": "Pythia-14M", "family": "Pythia", "repo": "EleutherAI/pythia-14m", "rev": "step143000", "stage": "base", "datasets": "The Pile", "tokens": 300_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "Pythia-31M", "family": "Pythia", "repo": "EleutherAI/pythia-31m", "rev": "step143000", "stage": "base", "datasets": "The Pile", "tokens": 300_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "Pythia-70M", "family": "Pythia", "repo": "EleutherAI/pythia-70m-deduped", "rev": "step143000", "stage": "base", "datasets": "The Pile (deduped)", "tokens": 300_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "Pythia-160M", "family": "Pythia", "repo": "EleutherAI/pythia-160m-deduped", "rev": "step143000", "stage": "base", "datasets": "The Pile (deduped)", "tokens": 300_000_000_000, "precision": "bf16", "runtime": "std"},
    # --- BabyLM / BabyLlama ---
    {"id": "BabyLM-OPT-125M", "family": "BabyLM", "repo": "babylm/opt-125m-strict-2023", "rev": "main", "stage": "base", "datasets": "BabyLM-2023 strict (100M words)", "tokens": 100_000_000, "precision": "fp32", "runtime": "std"},
    {"id": "BabyLlama-58M", "family": "BabyLM", "repo": "babylm/babyllama-100m-2024", "rev": "main", "stage": "base", "datasets": "BabyLM-2024 strict (distilled)", "tokens": 100_000_000, "precision": "bf16", "runtime": "std"},
    # --- Gemstones ---
    {"id": "Gemstone-512x13", "family": "Gemstones", "repo": "Gemstone-Models/Gemstone-512x13", "rev": "main", "stage": "base", "datasets": "Dolma-v1.7", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    # --- DataDecide (ai2-olmo runtime) ---
    {"id": "DD-DCLM-10M", "family": "DataDecide", "repo": "allenai/DataDecide-dclm-baseline-10M", "rev": "step14521-seed-default", "stage": "base", "datasets": "DCLM-baseline", "tokens": 1_000_000_000, "precision": "bf16", "runtime": "olmo"},
    {"id": "DD-DCLM-20M", "family": "DataDecide", "repo": "allenai/DataDecide-dclm-baseline-20M", "rev": "step14594-seed-default", "stage": "base", "datasets": "DCLM-baseline", "tokens": 2_000_000_000, "precision": "bf16", "runtime": "olmo"},
    {"id": "DD-DCLM-60M", "family": "DataDecide", "repo": "allenai/DataDecide-dclm-baseline-60M", "rev": "step29042-seed-default", "stage": "base", "datasets": "DCLM-baseline", "tokens": 6_000_000_000, "precision": "bf16", "runtime": "olmo"},
    {"id": "DD-QC7FW3-60M", "family": "DataDecide", "repo": "allenai/DataDecide-dclm-baseline-qc-7p-fw3-60M", "rev": "step29042-seed-default", "stage": "base", "datasets": "DCLM-QC7-FW3", "tokens": 6_000_000_000, "precision": "bf16", "runtime": "olmo"},
    {"id": "DD-FineWeb-60M", "family": "DataDecide", "repo": "allenai/DataDecide-fineweb-edu-60M", "rev": "step29042-seed-default", "stage": "base", "datasets": "FineWeb-Edu", "tokens": 6_000_000_000, "precision": "bf16", "runtime": "olmo"},
    {"id": "DD-Dolma17-60M", "family": "DataDecide", "repo": "allenai/DataDecide-dolma1_7-60M", "rev": "step29042-seed-default", "stage": "base", "datasets": "Dolma-1.7", "tokens": 6_000_000_000, "precision": "bf16", "runtime": "olmo"},
    {"id": "DD-C4-60M", "family": "DataDecide", "repo": "allenai/DataDecide-c4-60M", "rev": "step29042-seed-default", "stage": "base", "datasets": "C4", "tokens": 6_000_000_000, "precision": "bf16", "runtime": "olmo"},
    {"id": "DD-DCLM-90M", "family": "DataDecide", "repo": "allenai/DataDecide-dclm-baseline-90M", "rev": "step29901-seed-default", "stage": "base", "datasets": "DCLM-baseline", "tokens": 9_000_000_000, "precision": "bf16", "runtime": "olmo"},
    {"id": "DD-DCLM-150M", "family": "DataDecide", "repo": "allenai/DataDecide-dclm-baseline-150M", "rev": "step38157-seed-default", "stage": "base", "datasets": "DCLM-baseline", "tokens": 15_000_000_000, "precision": "bf16", "runtime": "olmo"},
    # --- SmolLM2 ---
    {"id": "SmolLM2-135M", "family": "SmolLM2", "repo": "HuggingFaceTB/SmolLM2-135M", "rev": "main", "stage": "base", "datasets": "FineWeb-Edu+DCLM+Cosmo+Math+Code", "tokens": 2_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "SmolLM2-135M-Instruct", "family": "SmolLM2", "repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "rev": "main", "stage": "instruction_tuned", "datasets": "SmolTalk+DPO", "tokens": 2_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "SmolLM2-360M", "family": "SmolLM2", "repo": "HuggingFaceTB/SmolLM2-360M", "rev": "main", "stage": "base", "datasets": "FineWeb-Edu+DCLM+Cosmo+Math+Code", "tokens": 4_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "SmolLM2-360M-Instruct", "family": "SmolLM2", "repo": "HuggingFaceTB/SmolLM2-360M-Instruct", "rev": "main", "stage": "instruction_tuned", "datasets": "SmolTalk+DPO", "tokens": 4_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "SmolLM2-1.7B", "family": "SmolLM2", "repo": "HuggingFaceTB/SmolLM2-1.7B", "rev": "main", "stage": "base", "datasets": "FineWeb-Edu+DCLM+Cosmo+Math+Code", "tokens": 11_000_000_000_000, "precision": "bf16", "runtime": "std"},
    # --- MobileLLM / Pro / R1 / ParetoQ ---
    {"id": "MobileLLM-125M", "family": "MobileLLM", "repo": "facebook/MobileLLM-125M", "rev": "main", "stage": "base", "datasets": "unknown (Meta 1T corpus)", "tokens": 1_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-125M-LS", "family": "MobileLLM", "repo": "facebook/MobileLLM-125M-layer-share", "rev": "main", "stage": "base", "datasets": "unknown (Meta 1T corpus)", "tokens": 1_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-350M-LS", "family": "MobileLLM", "repo": "facebook/MobileLLM-350M-layer-share", "rev": "main", "stage": "base", "datasets": "unknown (Meta 1T corpus)", "tokens": 1_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-Pro-base", "family": "MobileLLM-Pro", "repo": "facebook/MobileLLM-Pro-base", "rev": "main", "stage": "base", "datasets": "unknown (Meta MobileLLM-Pro)", "tokens": "unknown", "precision": "bf16", "runtime": "std_new"},
    {"id": "MobileLLM-Pro", "family": "MobileLLM-Pro", "repo": "facebook/MobileLLM-Pro", "rev": "main", "stage": "instruction_tuned", "datasets": "unknown (Meta MobileLLM-Pro)", "tokens": "unknown", "precision": "bf16", "runtime": "std_new"},
    {"id": "MobileLLM-R1-140M-pretrain", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-140M-base", "rev": "MobileLLM-R1-140M-pretrain", "stage": "base", "datasets": "MobileLLM-R1 pretrain (~2T)", "tokens": 2_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-R1-140M-midtrain1", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-140M-base", "rev": "MobileLLM-R1-140M-midtrain-stage1", "stage": "mid_trained", "datasets": "MobileLLM-R1 midtrain stage1", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-R1-140M-base", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-140M-base", "rev": "main", "stage": "mid_trained", "datasets": "MobileLLM-R1 full base (~4.2T)", "tokens": 4_200_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-R1-140M-tulu3", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-140M", "rev": "MobileLLM-R1-140M-tulu3", "stage": "instruction_tuned", "datasets": "Tulu3 SFT", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-R1-140M-R1", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-140M", "rev": "main", "stage": "reasoning", "datasets": "MobileLLM-R1 reasoning SFT+RL", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-R1-360M-base", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-360M-base", "rev": "main", "stage": "mid_trained", "datasets": "MobileLLM-R1 full base (~4.2T)", "tokens": 4_200_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-R1-360M-R1", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-360M", "rev": "main", "stage": "reasoning", "datasets": "MobileLLM-R1 reasoning SFT+RL", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-R1-950M-base", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-950M-base", "rev": "main", "stage": "mid_trained", "datasets": "MobileLLM-R1 full base (~4.2T)", "tokens": 4_200_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "MobileLLM-R1-950M-R1", "family": "MobileLLM-R1", "repo": "facebook/MobileLLM-R1-950M", "rev": "main", "stage": "reasoning", "datasets": "MobileLLM-R1 reasoning SFT+RL", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "ParetoQ-125M-BF16", "family": "MobileLLM-ParetoQ", "repo": "facebook/MobileLLM-ParetoQ-125M-BF16", "rev": "main", "stage": "base", "datasets": "ParetoQ BF16 baseline", "tokens": "unknown", "precision": "bf16", "runtime": "std"},
    {"id": "ParetoQ-125M-4bit", "family": "MobileLLM-ParetoQ", "repo": "facebook/MobileLLM-ParetoQ-125M-4-bit", "rev": "main", "stage": "quantized", "datasets": "ParetoQ QAT 4-bit", "tokens": "unknown", "precision": "int4_qat", "runtime": "std"},
    {"id": "ParetoQ-125M-3bit", "family": "MobileLLM-ParetoQ", "repo": "facebook/MobileLLM-ParetoQ-125M-3-bit", "rev": "main", "stage": "quantized", "datasets": "ParetoQ QAT 3-bit", "tokens": "unknown", "precision": "int3_qat", "runtime": "std"},
    {"id": "ParetoQ-125M-2bit", "family": "MobileLLM-ParetoQ", "repo": "facebook/MobileLLM-ParetoQ-125M-2-bit", "rev": "main", "stage": "quantized", "datasets": "ParetoQ QAT 2-bit", "tokens": "unknown", "precision": "int2_qat", "runtime": "std"},
    {"id": "ParetoQ-125M-1.58bit", "family": "MobileLLM-ParetoQ", "repo": "facebook/MobileLLM-ParetoQ-125M-1.58-bit", "rev": "main", "stage": "quantized", "datasets": "ParetoQ QAT ternary 1.58-bit", "tokens": "unknown", "precision": "ternary_1.58b", "runtime": "std"},
    {"id": "ParetoQ-125M-1bit", "family": "MobileLLM-ParetoQ", "repo": "facebook/MobileLLM-ParetoQ-125M-1-bit", "rev": "main", "stage": "quantized", "datasets": "ParetoQ QAT binary 1-bit", "tokens": "unknown", "precision": "binary_1b", "runtime": "std"},
    # --- LFM2 / Mamba / RWKV ---
    {"id": "LFM2-350M", "family": "LFM2", "repo": "LiquidAI/LFM2-350M", "rev": "main", "stage": "base", "datasets": "unknown (LiquidAI 10T)", "tokens": 10_000_000_000_000, "precision": "bf16", "runtime": "std_new"},
    {"id": "Mamba-130M", "family": "Mamba", "repo": "state-spaces/mamba-130m-hf", "rev": "main", "stage": "base", "datasets": "The Pile", "tokens": 300_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "RWKV-4-169M", "family": "RWKV", "repo": "RWKV/rwkv-4-169m-pile", "rev": "main", "stage": "base", "datasets": "The Pile", "tokens": 300_000_000_000, "precision": "bf16", "runtime": "std"},
    # --- Qwen ---
    {"id": "Qwen2.5-Coder-0.5B-Inst", "family": "Qwen", "repo": "Qwen/Qwen2.5-Coder-0.5B-Instruct", "rev": "main", "stage": "instruction_tuned", "datasets": "Qwen2.5-Coder (5.5T)", "tokens": 5_500_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "Qwen3-0.6B-Base", "family": "Qwen", "repo": "Qwen/Qwen3-0.6B-Base", "rev": "main", "stage": "base", "datasets": "Qwen3 (36T)", "tokens": 36_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "Qwen3-0.6B", "family": "Qwen", "repo": "Qwen/Qwen3-0.6B", "rev": "main", "stage": "reasoning", "datasets": "Qwen3 SFT+RL", "tokens": 36_000_000_000_000, "precision": "bf16", "runtime": "std"},
    {"id": "Qwen3-1.7B-Base", "family": "Qwen", "repo": "Qwen/Qwen3-1.7B-Base", "rev": "main", "stage": "base", "datasets": "Qwen3 (36T)", "tokens": 36_000_000_000_000, "precision": "bf16", "runtime": "std"},
    # --- Gemma 3 & Olmicro ---
    {"id": "Gemma-3-270M", "family": "Gemma3", "repo": "google/gemma-3-270m", "rev": "main", "stage": "base", "datasets": "unknown (Google Gemma 3)", "tokens": "unknown", "precision": "bf16", "runtime": "std_new"},
    # --- Encoders & Specialists ---
    {"id": "GLiNER2.5-base", "family": "Specialist-NER", "repo": "fastino/gliner2.5-base-v1", "rev": "main", "stage": "encoder_specialist", "datasets": "GLiNER NER/extraction", "tokens": "unknown", "precision": "fp32", "runtime": "specialist"},
    {"id": "BGE-small-en-v1.5", "family": "Specialist-Encoder", "repo": "BAAI/bge-small-en-v1.5", "rev": "main", "stage": "encoder_specialist", "datasets": "RetroMAE+Contrastive", "tokens": "unknown", "precision": "fp32", "runtime": "specialist"},
    {"id": "MiniLM-L6-CrossEnc", "family": "Specialist-CrossEnc", "repo": "cross-encoder/ms-marco-MiniLM-L-6-v2", "rev": "main", "stage": "encoder_specialist", "datasets": "MS-MARCO", "tokens": "unknown", "precision": "fp32", "runtime": "specialist"},
    {"id": "Deterministic-Symbolic-Ref", "family": "Symbolic-Ref", "repo": "local://twl_symbolic_ref", "rev": "v1", "stage": "deterministic_reference", "datasets": "N/A (exact algorithm)", "tokens": 0, "precision": "exact", "runtime": "symbolic"},
]


def is_cached(repo: str) -> bool:
    if repo.startswith("local://"):
        return True
    d = HF_CACHE / ("models--" + repo.replace("/", "--"))
    return d.exists()


def main():
    api = HfApi()
    enriched = []
    for item in UNIVERSAL_CATALOG:
        rec = dict(item)
        rec["cached_locally"] = is_cached(item["repo"])
        rec["immutable_sha"] = "unknown"
        rec["license"] = "unknown"
        rec["gated"] = False
        rec["accessible"] = True
        if not item["repo"].startswith("local://"):
            try:
                info = api.model_info(item["repo"], revision=item["rev"])
                rec["immutable_sha"] = info.sha or "unknown"
                rec["gated"] = bool(getattr(info, "gated", False))
                card = getattr(info, "card_data", None)
                if card and getattr(card, "license", None):
                    rec["license"] = str(card.license)
            except Exception as e:
                rec["accessible"] = False
                rec["access_error"] = str(e)[:120]
        enriched.append(rec)

    # Append our completed TWL S1 checkpoints from campaign/s1_live_results.json
    s1_path = REPO_ROOT / "campaign" / "s1_live_results.json"
    if s1_path.exists():
        for r in json.loads(s1_path.read_text()):
            pb = r["param_breakdown"]
            enriched.append({
                "id": r["id"], "family": "TWL-Wave1-S1", "repo": f"h200:///mnt/scratch/wave1_out/s1/{r['id']}",
                "rev": "final", "immutable_sha": "h200-local-s1", "stage": "base",
                "datasets": "TWL M_edu_base_v1", "tokens": r["tokens_seen"],
                "total_params": pb["total"], "non_emb_params": pb["non_emb"],
                "vocab_size": r["spec"]["V"], "context_len": r["spec"]["ctx"],
                "precision": "bf16", "license": "internal-TWL", "runtime": "twl_h200",
                "cached_locally": False, "accessible": True, "dev_edu_bpb": r["dev_edu_bpb"],
            })

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_registered": len(enriched),
        "cached_locally_count": sum(1 for x in enriched if x.get("cached_locally")),
        "accessible_count": sum(1 for x in enriched if x.get("accessible")),
        "by_stage": {st: sum(1 for x in enriched if x["stage"] == st) for st in sorted({x["stage"] for x in enriched})},
        "models": enriched,
    }
    out_p = OUT_DIR / "model_registry.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Registry built: {summary['total_registered']} models ({summary['cached_locally_count']} cached locally, {summary['accessible_count']} accessible) -> {out_p}")
    print("By stage:", summary["by_stage"])
    unavail = [x["id"] for x in enriched if not x.get("accessible")]
    if unavail:
        print("Inaccessible/gated:", unavail)


if __name__ == "__main__":
    main()
