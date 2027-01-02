#!/usr/bin/env python3
"""Encoder vs decoder on CPU: same tiny transformer, same data and steps, different objective.

Objectives: clm (causal next token = decoder), mlm15 and mlm40 (bidirectional masked LM = encoder, 15% /
40% masking), plus an untrained random-init control. Then freeze each and linear-probe its features:
  source : which of 7 corpus sources a 128-token dev segment comes from (bag-of-tokens baseline given)
  order  : original segment vs the same tokens shuffled (a bag of tokens cannot solve this; it needs
           word-order information in the features)
Features: mean-pooled last hidden state (and last-token state for clm).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

torch.set_num_threads(12)
SHARDS = Path("/mnt/scratch/prod_corpus/shards")
TOK = "bpe_16384"
V = 16384
MASK = V            # extra id
SOURCES = ["dclm_baseline", "dclm_qc7_fw3_exact", "fineweb_edu", "cosmopedia_v2",
           "finemath_4plus", "python_edu", "tinystories"]
SEQ, BATCH, STEPS, D, L, H = 128, 64, 5000, 192, 4, 4


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V + 1, D)
        self.pos = nn.Parameter(torch.randn(SEQ, D) * 0.02)
        layer = nn.TransformerEncoderLayer(D, H, 4 * D, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.body = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)
        nn.init.normal_(self.emb.weight, std=0.02)   # tied output head: default N(0,1) gives loss ~140 at step 0

    def forward(self, x, causal):
        mask = nn.Transformer.generate_square_subsequent_mask(x.shape[1]) if causal else None
        h = self.body(self.emb(x) + self.pos[: x.shape[1]], mask=mask, is_causal=causal)
        return self.norm(h)

    def logits(self, h):
        return h @ self.emb.weight[:V].T


def batches(kind, rng):
    arrs = [np.memmap(SHARDS / f"{kind}_{TOK}_{s}.bin", dtype=np.uint16, mode="r") for s in SOURCES]
    while True:
        out = []
        for i in range(BATCH):
            a = arrs[i % len(arrs)]
            st = rng.integers(0, len(a) - SEQ)
            out.append(np.asarray(a[st:st + SEQ], dtype=np.int64))
        yield torch.from_numpy(np.stack(out))


def loss_fn(model, x, obj, gen):
    if obj == "clm":
        h = model(x[:, :-1], causal=True)
        return F.cross_entropy(model.logits(h).reshape(-1, V), x[:, 1:].reshape(-1))
    rate = 0.15 if obj == "mlm15" else 0.40
    m = torch.rand(x.shape, generator=gen) < rate
    xin = x.clone()
    r = torch.rand(x.shape, generator=gen)
    xin[m & (r < 0.8)] = MASK
    rnd = m & (r >= 0.8) & (r < 0.9)
    xin[rnd] = torch.randint(0, V, (int(rnd.sum()),), generator=gen)
    h = model(xin, causal=False)
    return F.cross_entropy(model.logits(h[m]), x[m])


def train(obj):
    torch.manual_seed(0)
    model = Tiny()
    if obj == "random":
        return model, {"steps": 0}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
    gen, rng = torch.Generator().manual_seed(1), np.random.default_rng(0)
    it, curve, t0 = batches("train", rng), [], time.time()
    for step in range(STEPS):
        lr = 1e-3 * min(1.0, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / STEPS))
        for g in opt.param_groups:
            g["lr"] = lr
        loss = loss_fn(model, next(it), obj, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == STEPS - 1:
            curve.append((step, round(loss.item(), 4)))
            print(f"{obj} step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    model.eval()
    with torch.no_grad():
        dgen, dit = torch.Generator().manual_seed(5), batches("dev", np.random.default_rng(5))
        dev = float(np.mean([loss_fn(model, next(dit), obj, dgen).item() for _ in range(20)]))
    return model, {"steps": STEPS, "train_s": round(time.time() - t0, 1), "curve": curve, "dev_loss": round(dev, 4)}


def probe_data(n_per=1500):
    rng = np.random.default_rng(11)
    X, y = [], []
    for i, s in enumerate(SOURCES):
        a = np.memmap(SHARDS / f"dev_{TOK}_{s}.bin", dtype=np.uint16, mode="r")
        for _ in range(n_per):
            st = rng.integers(0, len(a) - SEQ)
            X.append(np.asarray(a[st:st + SEQ], dtype=np.int64))
            y.append(i)
    X, y = np.stack(X), np.array(y)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    shuf = X.copy()
    order_lab = np.zeros(len(y), int)
    for j in range(0, len(y), 2):       # every other segment is token-shuffled
        rng.shuffle(shuf[j])
        order_lab[j] = 1
    return X, y, shuf, order_lab


@torch.no_grad()
def feats(model, X, causal):
    mean, last = [], []
    for i in range(0, len(X), 256):
        h = model(torch.from_numpy(X[i:i + 256]), causal=causal)
        mean.append(h.mean(1).numpy())
        last.append(h[:, -1].numpy())
    return np.concatenate(mean), np.concatenate(last)


def probe(F_, y):
    k = int(len(y) * 0.8)
    m = LogisticRegression(max_iter=1000, C=1.0).fit(F_[:k], y[:k])
    return round(accuracy_score(y[k:], m.predict(F_[k:])), 4)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    X, y, S, oy = probe_data()
    bag = np.zeros((len(X), V), np.float32)
    for i, row in enumerate(X):
        np.add.at(bag[i], row, 1.0)
    bag = np.log1p(bag)
    res = {"config": {"seq": SEQ, "batch": BATCH, "steps": STEPS, "d": D, "layers": L,
                      "params_non_emb": None},
           "baselines": {"source_bag_of_tokens": probe(bag, y), "order_chance": 0.5}, "runs": {}}
    print("bag-of-tokens source probe", res["baselines"]["source_bag_of_tokens"], flush=True)
    for obj in ("random", "clm", "mlm15", "mlm40"):
        model, info = train(obj)
        model.eval()
        causal = obj == "clm"
        fm, fl = feats(model, X, causal)
        sm, sl = feats(model, S, causal)
        info["probe_source_mean"] = probe(fm, y)
        info["probe_order_mean"] = probe(sm, oy)
        if causal:
            info["probe_source_last"] = probe(fl, y)
            info["probe_order_last"] = probe(sl, oy)
        res["runs"][obj] = info
        res["config"]["params_non_emb"] = sum(p.numel() for n, p in model.named_parameters() if "emb" not in n)
        print(obj, {k: v for k, v in info.items() if k != "curve"}, flush=True)
        (out / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
