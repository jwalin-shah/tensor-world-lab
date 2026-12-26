"""Section 4: Tokenizer Experiments (4K, 8K, 16K Byte-Level BPE vs. SmolLM2).

Trains byte-level BPE tokenizers EXCLUSIVELY on training documents, measures
compression across English, Python, Mathematics, Lean 4, and structured tool calls,
and accounts for exact embedding + output projection parameter costs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Held-out multi-domain probe corpus for compression benchmarking
DOMAIN_PROBES: dict[str, list[str]] = {
    "english": [
        "Scientific inquiry progresses by formulating falsifiable hypotheses, running controlled baselines, and measuring out-of-distribution generalization.",
        "When evaluating small language models, embedding tables can consume over twenty percent of the total parameter budget.",
    ],
    "python": [
        "def transitive_closure(adj: list[list[int]]) -> list[list[int]]:\n    n = len(adj)\n    reach = [row[:] for row in adj]\n    for k in range(n):\n        for i in range(n):\n            for j in range(n):\n                reach[i][j] = reach[i][j] or (reach[i][k] and reach[k][j])\n    return reach\n",
    ],
    "mathematics": [
        "For any matrix C in GF(2)^{m x d} and linear transition T, T(ker(C)) <= ker(C) iff C * T * b = 0 (mod 2) for every basis vector b of ker(C).",
        "E(theta, omega) = (1/2) * L^2 * omega^2 + g * L * (1 - cos(theta)), d(omega)/dt = -(g/L) * sin(theta).",
    ],
    "lean": [
        "theorem add_zero_right (n : Nat) : n + 0 = n := by\n  induction n with\n  | zero => rfl\n  | succ k ih => simp [Nat.succ_add, ih]\n",
    ],
    "tool_calls": [
        '{"tool": "run_experiment", "arguments": {"model": "twl-10m", "optimizer": "adamw", "max_tokens": 100000000, "seed": 42, "checkpoint_milestones": [10000000, 50000000, 100000000]}}',
    ],
}


@dataclass
class TokenizerBenchmarkRow:
    name: str
    vocab_size: int
    bytes_per_token_by_domain: dict[str, float]
    mean_bytes_per_token: float
    emb_params_tied_d256: int
    emb_params_untied_d256: int
    emb_share_10m_tied_pct: float
    emb_params_tied_d768: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_byte_level_bpe(
    train_texts: list[str], vocab_size: int, save_path: Path | None = None
) -> Tokenizer:
    """Train a deterministic byte-level BPE tokenizer strictly on `train_texts`."""
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|pad|>", "<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(train_texts, trainer=trainer)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(save_path))
    return tok


def evaluate_tokenizer_compression(
    name: str,
    encode_fn,
    vocab_size: int,
    probes: dict[str, list[str]] | None = None,
) -> TokenizerBenchmarkRow:
    """Measure bytes-per-token across 5 technical domains + exact embedding costs."""
    probes = probes or DOMAIN_PROBES
    bpt: dict[str, float] = {}
    for domain, texts in probes.items():
        total_bytes = sum(len(t.encode("utf-8")) for t in texts)
        total_toks = sum(max(len(encode_fn(t)), 1) for t in texts)
        bpt[domain] = round(total_bytes / total_toks, 3)

    emb_tied_256 = vocab_size * 256
    emb_untied_256 = 2 * emb_tied_256
    # Non-embedding body of twl-10m (10 layers, d=256, d_ff=704) is 8,033,536 params
    twl10m_body = 8_033_536
    share_10m = round(100.0 * emb_tied_256 / (twl10m_body + emb_tied_256), 2)

    return TokenizerBenchmarkRow(
        name=name,
        vocab_size=vocab_size,
        bytes_per_token_by_domain=bpt,
        mean_bytes_per_token=round(sum(bpt.values()) / len(bpt), 3),
        emb_params_tied_d256=emb_tied_256,
        emb_params_untied_d256=emb_untied_256,
        emb_share_10m_tied_pct=share_10m,
        emb_params_tied_d768=vocab_size * 768,
    )


def run_tokenizer_comparison(
    train_texts: list[str],
    out_dir: Path,
    *,
    vocab_sizes: tuple[int, ...] = (4096, 8192, 16384),
    include_smollm2: bool = True,
) -> list[TokenizerBenchmarkRow]:
    """Train 4K, 8K, 16K BPE tokenizers on train_texts and compare with SmolLM2."""
    rows: list[TokenizerBenchmarkRow] = []
    for v in vocab_sizes:
        tok = train_byte_level_bpe(train_texts, vocab_size=v, save_path=out_dir / f"bpe_{v}.json")
        rows.append(
            evaluate_tokenizer_compression(
                f"twl-bpe-{v // 1024}k",
                lambda s, t=tok: t.encode(s).ids,
                vocab_size=tok.get_vocab_size(),
            )
        )

    if include_smollm2:
        try:
            from transformers import AutoTokenizer

            smol_tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
            rows.append(
                evaluate_tokenizer_compression(
                    "smollm2-49k",
                    lambda s, t=smol_tok: t.encode(s, add_special_tokens=False),
                    vocab_size=len(smol_tok),
                )
            )
        except Exception:
            # Offline fallback: report exact SmolLM2 parameter cost metadata transparently
            rows.append(
                TokenizerBenchmarkRow(
                    name="smollm2-49k (offline-unloaded)",
                    vocab_size=49152,
                    bytes_per_token_by_domain={},
                    mean_bytes_per_token=0.0,
                    emb_params_tied_d256=49152 * 256,
                    emb_params_untied_d256=2 * 49152 * 256,
                    emb_share_10m_tied_pct=round(100.0 * (49152 * 256) / (8_033_536 + 49152 * 256), 2),
                    emb_params_tied_d768=49152 * 768,
                )
            )
    return rows
