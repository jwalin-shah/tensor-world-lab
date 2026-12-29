#!/usr/bin/env python3
"""EleutherAI lm-evaluation-harness Adapter for Saved TWL Checkpoints.

Allows evaluating any saved TWLTransformer checkpoint directly on standard `lm-eval`
benchmarks (BLiMP, ARC-Easy, PIQA, HellaSwag, WinoGrande, LAMBADA, WikiText) using
identical likelihood scoring as HuggingFace reference models (SmolLM2-135M, Pythia, Qwen3).
"""
from pathlib import Path
from typing import List, Tuple
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from twl_trainer import TWLModelConfig, TWLTransformer


def build_lm_eval_wrapper(ckpt_path: Path, mcfg: TWLModelConfig, tok_path: Path, device: str = "cuda"):
    """Return an `lm_eval.api.model.LM` subclass wrapping a saved TWL checkpoint."""
    from lm_eval.api.model import LM

    class TWLLMEvalModel(LM):
        def __init__(self):
            super().__init__()
            self._dev = torch.device(device if torch.cuda.is_available() else "cpu")
            self.model = TWLTransformer(mcfg).to(self._dev)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ckpt["model"])
            self.model.eval()
            self.tok = Tokenizer.from_file(str(tok_path))
            self.max_len = mcfg.max_seq_len

        @torch.no_grad()
        def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
            out = []
            for req in requests:
                ctx, cont = req.args
                c_ids = self.tok.encode(ctx).ids if ctx else []
                t_ids = self.tok.encode(cont).ids
                ids = (c_ids + t_ids)[-self.max_len :]
                if len(ids) < 2 or not t_ids:
                    out.append((0.0, False))
                    continue
                x = torch.tensor([ids[:-1]], dtype=torch.long, device=self._dev)
                logits = self.model(x)[0].float()
                k = min(len(t_ids), len(ids) - 1)
                start = len(ids) - 1 - k
                lp = 0.0
                greedy = True
                for i in range(k):
                    logp = F.log_softmax(logits[start + i], dim=-1)
                    tgt = ids[start + 1 + i]
                    lp += float(logp[tgt].item())
                    if int(torch.argmax(logp).item()) != tgt:
                        greedy = False
                out.append((lp, greedy))
            return out

        @torch.no_grad()
        def loglikelihood_rolling(self, requests) -> List[Tuple[float,]]:
            out = []
            for req in requests:
                (text,) = req.args
                ids = self.tok.encode(text).ids
                tot = 0.0
                for s in range(0, max(1, len(ids) - 1), self.max_len - 1):
                    chunk = ids[s : s + self.max_len]
                    if len(chunk) < 2:
                        break
                    x = torch.tensor([chunk[:-1]], dtype=torch.long, device=self._dev)
                    y = torch.tensor([chunk[1:]], dtype=torch.long, device=self._dev)
                    tot -= float(self.model(x, y).item()) * (len(chunk) - 1)
                out.append((tot,))
            return out

        def generate_until(self, requests) -> List[str]:
            return ["" for _ in requests]

    return TWLLMEvalModel()
