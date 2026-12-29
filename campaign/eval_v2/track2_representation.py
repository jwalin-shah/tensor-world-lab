#!/usr/bin/env python3
"""Track 2: Layerwise Representation Analysis (Controlled Linear Probes, Effective Rank & CKA).

Implements Hewitt & Liang (2019) selectivity controls (true-label probe accuracy minus
random-label control-task accuracy) to prevent probe overfitting from masquerading as
learned internal representations.
"""
from typing import Dict, List, Tuple
import numpy as np
import torch
from tokenizers import Tokenizer


@torch.no_grad()
def extract_layerwise_hidden_states(
    model,
    tok: Tokenizer,
    texts: List[str],
    device: torch.device,
    max_seq: int = 256,
) -> Dict[int, np.ndarray]:
    """Capture last-token residual-stream activations after every Transformer block."""
    model.eval()
    n_layers = len(model.blocks)
    captured: Dict[int, List[np.ndarray]] = {i: [] for i in range(n_layers)}
    hooks = []

    def make_hook(layer_idx):
        def _hook(_mod, _inp, out):
            # out: (1, T, d) -> take last token vector
            captured[layer_idx].append(out[0, -1].float().cpu().numpy())
        return _hook

    for i, blk in enumerate(model.blocks):
        hooks.append(blk.register_forward_hook(make_hook(i)))

    try:
        for txt in texts:
            ids = tok.encode(txt).ids[-max_seq:]
            if not ids:
                ids = [0]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            _ = model(x)
    finally:
        for h in hooks:
            h.remove()

    return {i: np.stack(captured[i], axis=0) for i in range(n_layers)}


def effective_rank(H: np.ndarray) -> float:
    """Roy & Vetterli (2007) spectral effective rank = exp(Shannon entropy of normalized singular values)."""
    Hc = H - H.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Hc, compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (Kornblith et al., ICML 2019) between two representation matrices."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    den = np.linalg.norm(Xc.T @ Xc, ord="fro") * np.linalg.norm(Yc.T @ Yc, ord="fro")
    return float(num / max(den, 1e-12))


def _fit_ridge_binary_probe(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, lam: float = 1.0) -> float:
    """Closed-form L2-regularized linear probe (zero external sklearn dependency, deterministic)."""
    d = X_tr.shape[1]
    Xb_tr = np.hstack([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)])
    Xb_va = np.hstack([X_va, np.ones((len(X_va), 1), dtype=np.float32)])
    y_pm = 2.0 * y_tr.astype(np.float32) - 1.0
    reg = lam * np.eye(d + 1, dtype=np.float32)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xb_tr.T @ Xb_tr + reg, Xb_tr.T @ y_pm)
    preds = (Xb_va @ w > 0.0).astype(np.int64)
    return float((preds == y_va).mean())


def run_controlled_representation_probe(
    model,
    tok: Tokenizer,
    texts: List[str],
    labels: List[int],
    device: torch.device,
    max_seq: int = 256,
    seed: int = 42,
) -> Dict[str, object]:
    """Train layerwise linear probes + Hewitt & Liang random-label control probes + effective rank."""
    assert len(texts) == len(labels) and len(texts) >= 16
    H_by_layer = extract_layerwise_hidden_states(model, tok, texts, device, max_seq=max_seq)
    y = np.array(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    split = int(0.75 * len(y))
    tr_idx, va_idx = perm[:split], perm[split:]
    y_rand = rng.integers(0, 2, size=len(y))

    layer_stats = {}
    for l_idx, H in H_by_layer.items():
        acc_true = _fit_ridge_binary_probe(H[tr_idx], y[tr_idx], H[va_idx], y[va_idx])
        acc_ctrl = _fit_ridge_binary_probe(H[tr_idx], y_rand[tr_idx], H[va_idx], y_rand[va_idx])
        layer_stats[f"layer_{l_idx}"] = {
            "probe_acc": round(acc_true, 4),
            "control_acc": round(acc_ctrl, 4),
            "selectivity": round(acc_true - acc_ctrl, 4),
            "effective_rank": round(effective_rank(H), 2),
        }
    best_layer = max(layer_stats.keys(), key=lambda k: layer_stats[k]["selectivity"])
    return {"n_samples": len(texts), "best_layer_by_selectivity": best_layer, "layers": layer_stats}
