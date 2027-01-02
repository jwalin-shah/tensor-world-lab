#!/usr/bin/env python3
"""Linear probes on finished MemoryDecide models (CPU): at which layer is a person's city, and their
country (never trained as a fact about the person), linearly readable from the hidden state?

For each model, run "{name} lives in" and keep the hidden state at the last prompt token after every
block (layer 0 = embeddings). Fit a logistic regression per layer, splitting by person (70/30):
  city_x64 / city_x16 : 200-way city, people whose fact was seen 64 / 16 times
  country_x64 / country_x16 : 20-way country (two hops: person -> city -> country)
  city_unseen : people never shown (control; should be chance)
Watches the output dirs and probes each new final.pt, until the follow-on chain reports done.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from md_layers import MDConfig, MDTransformer  # noqa: E402
from md_world import REPS, make_world  # noqa: E402

torch.set_num_threads(12)
ROOT = Path("/mnt/scratch/memorydecide")
DIRS = ("ladder", "main", "table_sweep", "rung5", "long")
DONE_FLAG = (ROOT / "chain2.log", "rung5+long done")
TOKENIZER = "/mnt/scratch/prod_corpus/tokenizers/bpe_16384.json"


def load_model(d: Path):
    spec = json.loads((d / "result.json").read_text())["spec"]
    cfg = MDConfig(vocab_size=16384, d_model=spec["d"], n_layers=spec["L"], n_heads=spec["H"],
                   n_kv_heads=spec["KV"], d_ff=spec["d_ff"], max_seq_len=1024, n_experts=spec["n_experts"],
                   engram_layers=tuple(spec["engram_layers"]) if spec["engram_table_params"] else (),
                   engram_table_params=spec["engram_table_params"], engram_dim=spec["engram_dim"])
    m = MDTransformer(cfg)
    sd = torch.load(d / "final.pt", map_location="cpu")
    sd = {k.replace("_orig_mod.", ""): v.float() if v.is_floating_point() else v for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing if "lm_head" not in k] and not unexpected, (missing, unexpected)
    return m.eval(), spec


@torch.no_grad()
def hidden_states(model, tok, names):
    """-> array [n_layers+1, n_people, d] at the last prompt token."""
    states = []
    hooks = [b.register_forward_hook(lambda _m, _i, o: states.append(o)) for b in model.blocks]
    enc = [tok.encode(f"{n} lives in").ids for n in names]
    out = np.zeros((len(model.blocks) + 1, len(names), model.cfg.d_model), np.float32)
    by_len = {}
    for i, e in enumerate(enc):
        by_len.setdefault(len(e), []).append(i)
    for ln, idxs in by_len.items():
        for j in range(0, len(idxs), 256):
            ii = idxs[j:j + 256]
            x = torch.tensor([enc[i] for i in ii])
            states.clear()
            emb = model.tok_emb(x)
            model(x)
            out[0, ii] = emb[:, -1].numpy()
            for L, s in enumerate(states):
                out[L + 1, ii] = s[:, -1].float().numpy()
    for h in hooks:
        h.remove()
    return out


def probe(X, y, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(y))
    k = int(len(y) * 0.7)
    tr, te = p[:k], p[k:]
    sc = StandardScaler().fit(X[tr])
    m = LogisticRegression(C=0.5, max_iter=400).fit(sc.transform(X[tr]), y[tr])
    return round(float((m.predict(sc.transform(X[te])) == y[te]).mean()), 4)


def probe_model(d: Path, tok, world):
    model, spec = load_model(d)
    t0 = time.time()
    people = world.people
    H = hidden_states(model, tok, [p["name"] for p in people])
    city_id = {c: i for i, c in enumerate(world.cities)}
    ctry_id = {c: i for i, c in enumerate(world.countries)}
    groups = {f"x{REPS[g]}": [i for i, p in enumerate(people) if p["group"] == g] for g in range(len(REPS))}
    groups["unseen"] = [i for i, p in enumerate(people) if p["group"] < 0]
    yc = np.array([city_id[p["city"]] for p in people])
    yk = np.array([ctry_id[world.city_country[p["city"]]] for p in people])
    tasks = {"city_x64": ("x64", yc), "city_x16": ("x16", yc), "country_x64": ("x64", yk),
             "country_x16": ("x16", yk), "city_unseen": ("unseen", yc), "country_unseen": ("unseen", yk)}
    res = {"id": spec["id"], "arch": spec["arch"], "rung": spec["rung"], "chance": {"city": 1 / 200, "country": 1 / 20},
           "by_layer": {}}
    for t, (g, y) in tasks.items():
        idx = np.array(groups[g])
        res["by_layer"][t] = [probe(H[L][idx], y[idx]) for L in range(H.shape[0])]
    res["elapsed_s"] = round(time.time() - t0, 1)
    (d / "probe.json").write_text(json.dumps(res, indent=1))
    best = {t: max(v) for t, v in res["by_layer"].items()}
    print(f"{spec['id']}: best-layer acc {best} ({res['elapsed_s']}s)", flush=True)


def main(out: Path):
    from tokenizers import Tokenizer
    tok, world = Tokenizer.from_file(TOKENIZER), make_world(seed=0)
    while True:
        finished = DONE_FLAG[0].exists() and DONE_FLAG[1] in DONE_FLAG[0].read_text()
        todo = [p.parent for D in DIRS for p in sorted((ROOT / D).glob("*/final.pt"))
                if (p.parent / "result.json").exists() and not (p.parent / "probe.json").exists()]
        for d in todo:
            try:
                probe_model(d, tok, world)
            except Exception as e:  # keep the night queue alive; record the failure
                print(f"FAILED {d.name}: {e!r}", flush=True)
                (d / "probe.json").write_text(json.dumps({"error": repr(e)}))
        if finished and not todo:
            break
        time.sleep(600)
    (out / "result.json").write_text(json.dumps({"done": time.strftime("%FT%TZ", time.gmtime())}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
