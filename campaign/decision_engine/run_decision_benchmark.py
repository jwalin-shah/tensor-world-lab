#!/usr/bin/env python3
"""CPU-Only Multi-Architecture Decision Engine & Dual-Encoder Benchmark (24 vCPUs / 226 GiB RAM, $0 GPU).

Compares 6 distinct architectures trained FROM SCRATCH on identical splits:
  1. Logistic Regression (TF-IDF char/word n-grams) + TF-IDF Cosine Zero-Shot Dual Baseline
  2. MLP Classifier (~100K & ~1M params)
  3. 1D-CNN Text Classifier (~100K & ~1M params)
  4. BiGRU Text Classifier (~1M params)
  5. Transformer Encoder Classifier (~1M & ~5M params)
  6. Dual-Encoder (Request Encoder x Tool-Description Encoder, ~1M & ~5M params, InfoNCE loss)
     -> Evaluates BOTH Seen-Tool Routing AND Zero-Shot UNSEEN-Tool Routing (8 never-seen tools!)

Measures:
  - Routing accuracy across supervision budgets N in {100, 1000, 10000}
  - Zero-shot UNSEEN-tool accuracy (N/A for fixed-head classifiers!)
  - Out-of-Scope (OOS) abstention AUROC (CLINC150 & LifeOps)
  - Calibration (ECE & multiclass Brier)
  - Exact CPU training time, single-request CPU inference latency (ms), param count, and memory (MB).
"""
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Strictly CPU only — ZERO interference with H200 GPU!
os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.set_num_threads(16)
DEV = torch.device("cpu")

DATA_DIR = Path("/mnt/scratch/decision_engine_data")
OUT_PATH = DATA_DIR / "cpu_decision_engine_benchmark.json"


class HashWordVocab:
    """Fast deterministic word+subword tokenizer for from-scratch CPU neural encoders."""
    def __init__(self, vocab_size: int = 8192):
        self.vocab_size = vocab_size

    def encode(self, text: str, max_len: int = 40) -> List[int]:
        toks = re.findall(r"[a-z0-9_]+", text.lower())
        ids = [(hash(t) % (self.vocab_size - 2)) + 2 for t in toks[:max_len]]
        return ids if ids else [1]

    def batch_encode(self, texts: List[str], max_len: int = 40) -> torch.Tensor:
        out = torch.zeros((len(texts), max_len), dtype=torch.long)
        for i, t in enumerate(texts):
            ids = self.encode(t, max_len)
            out[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        return out


# --- Neural Backbones (shared across fixed-head classifiers AND Dual-Encoder!) ---
class MLPEncoder(nn.Module):
    def __init__(self, vocab_size: int, d: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()
        h = (self.emb(x) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.net(h)


class CNNEncoder(nn.Module):
    def __init__(self, vocab_size: int, d: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        c = max(32, d // 2)
        self.convs = nn.ModuleList([nn.Conv1d(d, c, k, padding=k // 2) for k in (2, 3, 4)])
        self.proj = nn.Sequential(nn.Linear(c * 3, d), nn.LayerNorm(d))

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        feats = [F.relu(conv(e)).max(dim=-1).values for conv in self.convs]
        return self.proj(torch.cat(feats, dim=-1))


class BiGRUEncoder(nn.Module):
    def __init__(self, vocab_size: int, d: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.gru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        out, _ = self.gru(self.emb(x))
        mask = (x != 0).unsqueeze(-1).float()
        h = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.norm(h)


class TransformerTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(64, d)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=d * 3, batch_first=True, activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.enc(self.emb(x) + self.pos(pos), src_key_padding_mask=(x == 0))
        mask = (x != 0).unsqueeze(-1).float()
        return self.norm((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0))


class ClassifierModel(nn.Module):
    def __init__(self, encoder: nn.Module, d: int, n_classes: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x))


class DualEncoderRouter(nn.Module):
    """Shared-weight Bi-Encoder scoring Request x Tool Description via scaled cosine similarity."""
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.logit_scale = nn.Parameter(torch.tensor(math.log(15.0)))

    def encode_norm(self, x):
        return F.normalize(self.encoder(x), dim=-1)

    def score(self, req_x, tool_x):
        r = self.encode_norm(req_x)
        t = self.encode_norm(tool_x)
        return (r @ t.T) * self.logit_scale.exp().clamp(max=50.0)


def compute_ece_brier(probs: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    n, C = probs.shape
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    acc = (preds == y_true).astype(np.float32)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (confs >= lo) & (confs < hi if b < 9 else confs <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(confs[m].mean()))
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    return round(ece, 4), round(brier, 4)


def bench_sklearn_tfidf(name: str, tr_texts, tr_y, va_texts, va_y, va_oos_texts=None, tool_descs=None, unseen_texts=None, unseen_y=None, unseen_descs=None) -> dict:
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)
    X_tr = vec.fit_transform(tr_texts)
    clf = LogisticRegression(max_iter=300, C=4.0)
    clf.fit(X_tr, tr_y)
    train_s = time.time() - t0

    t_inf = time.time()
    X_va = vec.transform(va_texts)
    probs = clf.predict_proba(X_va)
    lat_ms = 1000.0 * (time.time() - t_inf) / max(1, len(va_texts))
    acc = float((np.argmax(probs, axis=1) == np.array(va_y)).mean())
    ece, brier = compute_ece_brier(probs, np.array(va_y))

    oos_auroc = "N/A"
    if va_oos_texts:
        p_oos = clf.predict_proba(vec.transform(va_oos_texts))
        y_bin = np.array([1] * len(va_texts) + [0] * len(va_oos_texts))
        sc = np.concatenate([probs.max(axis=1), p_oos.max(axis=1)])
        oos_auroc = round(float(roc_auc_score(y_bin, sc)), 4)

    unseen_acc = "N/A"
    if unseen_texts and unseen_descs:
        # TF-IDF cosine zero-shot similarity against unseen tool descriptions
        T_un = vec.transform(unseen_descs)
        Q_un = vec.transform(unseen_texts)
        sims = (Q_un @ T_un.T).toarray()
        unseen_acc = round(float((np.argmax(sims, axis=1) == np.array(unseen_y)).mean()), 4)

    n_params = int(clf.coef_.size + clf.intercept_.size)
    return {
        "model": name, "params": n_params, "train_s": round(train_s, 2), "ms_per_req": round(lat_ms, 3),
        "seen_acc": round(acc, 4), "unseen_zero_shot_acc": unseen_acc, "oos_auroc": oos_auroc,
        "ece": ece, "brier": brier,
    }


def bench_neural_classifier(name: str, enc_fn, vocab: HashWordVocab, d: int, n_classes: int, tr_texts, tr_y, va_texts, va_y, va_oos_texts=None, epochs: int = 8) -> dict:
    torch.manual_seed(42)
    model = ClassifierModel(enc_fn(), d, n_classes).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    X_tr = vocab.batch_encode(tr_texts)
    y_tr = torch.tensor(tr_y, dtype=torch.long)
    X_va = vocab.batch_encode(va_texts)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    t0 = time.time()
    model.train()
    bs = 64
    for _ in range(epochs):
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
    train_s = time.time() - t0

    model.eval()
    with torch.no_grad():
        t_inf = time.time()
        probs = F.softmax(model(X_va), dim=-1).numpy()
        lat_ms = 1000.0 * (time.time() - t_inf) / max(1, len(va_texts))
        oos_auroc = "N/A"
        if va_oos_texts:
            p_oos = F.softmax(model(vocab.batch_encode(va_oos_texts)), dim=-1).numpy()
            y_bin = np.array([1] * len(va_texts) + [0] * len(va_oos_texts))
            sc = np.concatenate([probs.max(axis=1), p_oos.max(axis=1)])
            oos_auroc = round(float(roc_auc_score(y_bin, sc)), 4)

    acc = float((np.argmax(probs, axis=1) == np.array(va_y)).mean())
    ece, brier = compute_ece_brier(probs, np.array(va_y))
    return {
        "model": name, "params": n_params, "train_s": round(train_s, 2), "ms_per_req": round(lat_ms, 3),
        "seen_acc": round(acc, 4), "unseen_zero_shot_acc": "N/A", "oos_auroc": oos_auroc,
        "ece": ece, "brier": brier,
    }


def bench_dual_encoder(name: str, enc_fn, vocab: HashWordVocab, tr_texts, tr_y, seen_descs, va_texts, va_y, va_oos_texts, unseen_texts, unseen_y, unseen_descs, epochs: int = 10) -> dict:
    torch.manual_seed(42)
    model = DualEncoderRouter(enc_fn()).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    X_tr = vocab.batch_encode(tr_texts)
    y_tr = torch.tensor(tr_y, dtype=torch.long)
    T_seen = vocab.batch_encode(seen_descs)
    T_unseen = vocab.batch_encode(unseen_descs)
    X_va = vocab.batch_encode(va_texts)
    X_un = vocab.batch_encode(unseen_texts)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    t0 = time.time()
    model.train()
    bs = 64
    for _ in range(epochs):
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            logits = model.score(X_tr[idx], T_seen)
            loss = F.cross_entropy(logits, y_tr[idx])
            loss.backward()
            opt.step()
    train_s = time.time() - t0

    model.eval()
    with torch.no_grad():
        t_inf = time.time()
        # Pre-encode tool table once (realistic deployment latency!)
        t_emb_seen = model.encode_norm(T_seen)
        r_emb_va = model.encode_norm(X_va)
        logits_va = (r_emb_va @ t_emb_seen.T) * model.logit_scale.exp().clamp(max=50.0)
        probs = F.softmax(logits_va, dim=-1).numpy()
        lat_ms = 1000.0 * (time.time() - t_inf) / max(1, len(va_texts))

        # ZERO-SHOT UNSEEN TOOLS (never seen in training — only descriptions!)
        logits_un = model.score(X_un, T_unseen)
        unseen_acc = round(float((logits_un.argmax(dim=-1).numpy() == np.array(unseen_y)).mean()), 4)

        # OOS abstention via max cosine similarity
        r_oos = model.encode_norm(vocab.batch_encode(va_oos_texts))
        max_sim_in = (r_emb_va @ t_emb_seen.T).max(dim=-1).values.numpy()
        max_sim_oos = (r_oos @ t_emb_seen.T).max(dim=-1).values.numpy()
        y_bin = np.array([1] * len(va_texts) + [0] * len(va_oos_texts))
        oos_auroc = round(float(roc_auc_score(y_bin, np.concatenate([max_sim_in, max_sim_oos]))), 4)

    acc = float((np.argmax(probs, axis=1) == np.array(va_y)).mean())
    ece, brier = compute_ece_brier(probs, np.array(va_y))
    return {
        "model": name, "params": n_params, "train_s": round(train_s, 2), "ms_per_req": round(lat_ms, 3),
        "seen_acc": round(acc, 4), "unseen_zero_shot_acc": unseen_acc, "oos_auroc": oos_auroc,
        "ece": ece, "brier": brier,
    }


def main():
    t0 = time.time()
    results = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cpu_threads": 16, "benchmarks": {}}

    # === BENCHMARK 1: LifeOps Seen + Zero-Shot UNSEEN Tools + OOS Abstention across N in {100, 1000, 10000} ===
    lo = json.loads((DATA_DIR / "lifeops_tools.json").read_text())
    tr_all = [r for r in lo["train"] if not r["is_oos"]]
    va_in = [r for r in lo["val_seen"] if not r["is_oos"]]
    va_oos = [r["text"] for r in lo["val_seen"] if r["is_oos"]]
    un_in = [r for r in lo["val_unseen"] if not r["is_oos"]]
    seen_descs = [f"{t['name']}: {t['description']}" for t in lo["seen_tools"]]
    unseen_descs = [f"{t['name']}: {t['description']}" for t in lo["unseen_tools"]]
    n_seen = len(seen_descs)

    vocab_s = HashWordVocab(4096)
    vocab_m = HashWordVocab(8192)
    lo_rows = []
    print("=== BENCHMARK 1: LIFEOPS TOOL ROUTING (SEEN + 8 UNSEEN ZERO-SHOT + OOS) ===", flush=True)
    for N in [100, 1000, 10000]:
        sub = tr_all[:N]
        tx, ty = [r["text"] for r in sub], [r["tool_id"] for r in sub]
        vx, vy = [r["text"] for r in va_in], [r["tool_id"] for r in va_in]
        ux, uy = [r["text"] for r in un_in], [r["tool_id"] for r in un_in]

        suite = [
            bench_sklearn_tfidf(f"LogReg-TFIDF (N={N})", tx, ty, vx, vy, va_oos, seen_descs, ux, uy, unseen_descs),
            bench_neural_classifier(f"MLP-300K (N={N})", lambda: MLPEncoder(4096, 64), vocab_s, 64, n_seen, tx, ty, vx, vy, va_oos, epochs=12),
            bench_neural_classifier(f"CNN-1M (N={N})", lambda: CNNEncoder(8192, 128), vocab_m, 128, n_seen, tx, ty, vx, vy, va_oos, epochs=10),
            bench_neural_classifier(f"BiGRU-1.2M (N={N})", lambda: BiGRUEncoder(8192, 128), vocab_m, 128, n_seen, tx, ty, vx, vy, va_oos, epochs=8),
            bench_neural_classifier(f"TransformerEnc-1.5M (N={N})", lambda: TransformerTextEncoder(8192, 128, 2, 4), vocab_m, 128, n_seen, tx, ty, vx, vy, va_oos, epochs=8),
            bench_dual_encoder(f"DualEnc-CNN-1M (N={N})", lambda: CNNEncoder(8192, 128), vocab_m, tx, ty, seen_descs, vx, vy, va_oos, ux, uy, unseen_descs, epochs=12),
            bench_dual_encoder(f"DualEnc-Trans-1.5M (N={N})", lambda: TransformerTextEncoder(8192, 128, 2, 4), vocab_m, tx, ty, seen_descs, vx, vy, va_oos, ux, uy, unseen_descs, epochs=10),
            bench_dual_encoder(f"DualEnc-Trans-5M (N={N})", lambda: TransformerTextEncoder(8192, 256, 4, 4), vocab_m, tx, ty, seen_descs, vx, vy, va_oos, ux, uy, unseen_descs, epochs=8),
        ]
        for r in suite:
            r["N"] = N
            lo_rows.append(r)
            print(f"  {r['model']:28s} | {r['params']/1e6:5.2f}M | train={r['train_s']:5.1f}s | lat={r['ms_per_req']:5.3f}ms | seen={r['seen_acc']:.3f} | UNSEEN_0SHOT={str(r['unseen_zero_shot_acc']):>6s} | OOS_AUC={str(r['oos_auroc']):>6s} | ECE={r['ece']:.3f}", flush=True)
    results["benchmarks"]["lifeops_tools"] = lo_rows

    # === BENCHMARK 2: Public CLINC150 (150 intents + OOS) & BANKING77 (77 intents) ===
    for bname, fname in [("clinc150", "clinc150.json"), ("banking77", "banking77.json")]:
        p = DATA_DIR / fname
        if not p.exists(): continue
        d = json.loads(p.read_text())
        print(f"\n=== BENCHMARK: {bname.upper()} ===", flush=True)
        if bname == "clinc150":
            tr = [r for r in d["train"] if not r["is_oos"]]
            va = [r for r in d["val"] if not r["is_oos"]]
            oos = [r["text"] for r in d["val"] if r["is_oos"]]
            n_cls = len(d["label_names"])
        else:
            tr, va, oos = d["train"], d["val"], None
            n_cls = len({r["label"] for r in tr})
        tx, ty = [r["text"] for r in tr], [r["label"] for r in tr]
        vx, vy = [r["text"] for r in va], [r["label"] for r in va]
        rows = [
            bench_sklearn_tfidf(f"LogReg-TFIDF", tx, ty, vx, vy, oos),
            bench_neural_classifier(f"MLP-1M", lambda: MLPEncoder(8192, 128), vocab_m, 128, n_cls, tx, ty, vx, vy, oos, epochs=12),
            bench_neural_classifier(f"CNN-1.2M", lambda: CNNEncoder(8192, 128), vocab_m, 128, n_cls, tx, ty, vx, vy, oos, epochs=10),
            bench_neural_classifier(f"BiGRU-1.2M", lambda: BiGRUEncoder(8192, 128), vocab_m, 128, n_cls, tx, ty, vx, vy, oos, epochs=8),
            bench_neural_classifier(f"TransformerEnc-1.5M", lambda: TransformerTextEncoder(8192, 128, 2, 4), vocab_m, 128, n_cls, tx, ty, vx, vy, oos, epochs=8),
        ]
        for r in rows:
            print(f"  {r['model']:24s} | {r['params']/1e6:5.2f}M | train={r['train_s']:5.1f}s | lat={r['ms_per_req']:5.3f}ms | acc={r['seen_acc']:.3f} | OOS_AUC={str(r['oos_auroc']):>6s} | ECE={r['ece']:.3f}", flush=True)
        results["benchmarks"][bname] = rows

    results["total_elapsed_s"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nALL CPU DECISION ENGINE BENCHMARKS COMPLETE in {results['total_elapsed_s']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
