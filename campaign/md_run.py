#!/usr/bin/env python3
"""MemoryDecide grid runner: dense vs MoE vs Engram vs MoE+Engram, from scratch, on the wave 1 corpus.

  python md_run.py --plan smoke|ladder|main --out DIR [--concurrency 4] [--dry-run]

Environment: uv run --no-project --with torch --with numpy --with "tokenizers<1" python md_run.py ...
(tokenizers 1.0 removed Tokenizer.encode; the corpus tokenizers were built with 0.x.)

Each job runs in its own process and writes DIR/<job_id>/result.json (skipped if present, so a
plan can be re-run to resume). Evaluations happen at token milestones during training; the
interventions (Engram off / rows shuffled / row hits, expert ablation / routing per source) run
once on the final model.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CORPUS_MANIFEST = "/mnt/scratch/prod_corpus/production_corpus_manifest.json"
TOKENIZER_KEY = "bpe_16384"
MIX = {"fineweb_edu": 0.7, "dclm_baseline": 0.3}          # wave 1 winning mixture
DEV_SOURCES = ("fineweb_edu", "dclm_baseline", "python_edu", "finemath_4plus", "tinystories", "cosmopedia_v2")
MILESTONES = (1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000, 300_000_000, 750_000_000, 1_500_000_000)

# rung -> (layers, width, heads, kv_heads, d_ff, tokens, seeds)
RUNGS = {
    1: (4, 128, 4, 2, 352, 60_000_000, 3),
    2: (6, 256, 4, 2, 704, 170_000_000, 2),
    3: (8, 384, 6, 3, 1024, 400_000_000, 2),
    4: (10, 512, 8, 4, 1408, 750_000_000, 2),
    5: (12, 768, 12, 4, 2048, 1_500_000_000, 1),
}


def job_spec(rung: int, arch: str, seed: int, tokens: int | None = None, table_mult: float = 1.0) -> Dict:
    L, d, H, KV, dff, toks, _ = RUNGS[rung]
    ffn = 3 * d * dff
    spec = dict(rung=rung, arch=arch, seed=seed, tokens=tokens or toks, L=L, d=d, H=H, KV=KV, d_ff=dff,
                n_experts=0, engram_table_params=0, engram_layers=[1, L // 2], engram_dim=max(16, d // 8),
                lr=round(3e-4 * math.sqrt(512 / d), 6))
    if arch == "moe":
        spec["n_experts"] = 4
    elif arch == "engram":
        spec["engram_table_params"] = int(3 * ffn * L * table_mult)  # x1 = the 3 extra experts of "moe"
    elif arch == "moe_engram":
        spec["n_experts"] = 3
        spec["engram_table_params"] = ffn * L          # 3 experts + 1 expert's worth of table
    elif arch == "dense_large":
        assert rung == 4
        spec.update(L=15, d=768, H=12, KV=4, d_ff=2048, lr=3e-4)
    elif arch != "dense":
        raise ValueError(arch)
    spec["id"] = (f"r{rung}_{arch}_s{seed}" + ("" if tokens is None else f"_t{tokens // 1_000_000}m")
                  + ("" if table_mult == 1.0 else f"_tab{table_mult:g}x"))
    return spec


def plan(name: str) -> List[Dict]:
    if name == "smoke":
        return [job_spec(1, a, 0, tokens=4_000_000) for a in ("dense", "moe", "engram", "moe_engram")] + \
               [job_spec(4, a, 0, tokens=20_000_000) for a in ("dense", "moe", "engram", "moe_engram", "dense_large")]
    if name == "ladder":
        return [job_spec(r, a, s) for r in (1, 2, 3) for s in range(RUNGS[r][6]) for a in ("dense", "moe", "engram")]
    if name == "main":
        return [job_spec(4, a, s) for s in range(2) for a in ("dense", "moe", "engram", "moe_engram", "dense_large")]
    # follow-on plans, run after main
    if name == "main_s2":       # third seed of the main grid: tighter error bars
        return [job_spec(4, a, 2) for a in ("dense", "moe", "engram", "moe_engram", "dense_large")]
    if name == "table_sweep":   # does memory capacity matter? Engram table x0.25..x4 at rung 3
        return [job_spec(3, "engram", 0, table_mult=m) for m in (0.25, 0.5, 2.0, 4.0)]
    if name == "rung5":         # extend the ladder one size up
        return [job_spec(5, a, 0) for a in ("dense", "moe", "engram")]
    if name == "long":          # does Engram's edge survive 2.7x more data at rung 4?
        return [job_spec(4, a, 0, tokens=2_000_000_000) for a in ("dense", "engram")]
    raise ValueError(name)


# ----------------------------------------------------------------------------- one job


def run_job(spec: Dict, out_root: Path) -> None:
    import numpy as np
    import torch
    from tokenizers import Tokenizer

    from md_layers import MDConfig, MDTransformer
    from md_world import build_questions, make_world, score_sets, world_token_stream
    from twl_trainer import DeterministicTokenCursor, TokenWeightedMixtureSampler, TrainConfig, evaluate_bpb, train_model

    out = out_root / spec["id"]
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    corpus = json.loads(Path(CORPUS_MANIFEST).read_text())["tokenizers"][TOKENIZER_KEY]
    tok = Tokenizer.from_file(corpus["tokenizer_path"])
    shard_dir = Path(corpus["dev_bin"]).parent

    world = make_world(seed=0)
    wstream = world_token_stream(world, tok, seed=0)
    w_share = len(wstream) / spec["tokens"]
    arrays = {s: np.memmap(corpus["sources"][s]["path"], dtype=np.uint16, mode="r") for s in MIX}
    arrays["world"] = wstream
    weights = {s: w * (1 - w_share) for s, w in MIX.items()}
    weights["world"] = 1.0 - sum(weights.values())
    for s, w in MIX.items():
        need = spec["tokens"] * w
        assert need < 0.95 * corpus["sources"][s]["unique_tokens"], f"{s}: would repeat data"
    sampler = TokenWeightedMixtureSampler(arrays, weights, seed=spec["seed"])
    for s in MIX:  # a different, non-overlapping-start window of the corpus per seed
        sampler.cursors[s] = (spec["seed"] * 97_000_003) % len(arrays[s])

    seq = 1024
    mcfg = MDConfig(vocab_size=corpus["vocab_size"], d_model=spec["d"], n_layers=spec["L"], n_heads=spec["H"],
                    n_kv_heads=spec["KV"], d_ff=spec["d_ff"], max_seq_len=seq, n_experts=spec["n_experts"],
                    engram_layers=tuple(spec["engram_layers"]) if spec["engram_table_params"] else (),
                    engram_table_params=spec["engram_table_params"], engram_dim=spec["engram_dim"])
    torch.manual_seed(spec["seed"])
    model = MDTransformer(mcfg)
    tcfg = TrainConfig(max_tokens=spec["tokens"], batch_size=32, seq_len=seq, optimizer="adamw", lr=spec["lr"],
                       schedule="wsd", use_compile=(dev.type == "cuda"),
                       eval_every_steps=5, checkpoint_tokens=(), seed=spec["seed"])
    cursor = DeterministicTokenCursor(None, batch_size=32, seq_len=seq, mixture_sampler=sampler)

    dev_all = np.fromfile(corpus["dev_bin"], dtype=np.uint16)
    dev_src = {s: np.memmap(shard_dir / f"dev_{TOKENIZER_KEY}_{s}.bin", dtype=np.uint16, mode="r") for s in DEV_SOURCES}
    q_small = build_questions(world, n_per_group=100)
    q_full = build_questions(world, n_per_group=250)

    @torch.no_grad()
    def nats_per_token(m, arr, batches: int = 8, bs: int = 8) -> float:
        m.eval()
        tot, n = 0.0, 0
        for b in range(batches):
            st = b * bs * (seq + 1)
            if st + bs * (seq + 1) > len(arr):
                break
            chunk = torch.from_numpy(np.asarray(arr[st : st + bs * (seq + 1)], dtype=np.int64)).view(bs, seq + 1).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = m(chunk[:, :-1], chunk[:, 1:])
            tot += float(loss) * bs * seq
            n += bs * seq
        m.train()
        return round(tot / max(1, n), 4)

    def source_nats(m) -> Dict[str, float]:
        return {s: nats_per_token(m, a) for s, a in dev_src.items()}

    curve: List[Dict] = []
    todo = [t for t in MILESTONES if t < spec["tokens"]]

    def on_eval(m, step, tokens_seen):
        if not todo or tokens_seen < todo[0]:
            return {}
        while todo and tokens_seen >= todo[0]:
            todo.pop(0)
        t0 = time.time()
        row = {"tokens": tokens_seen, "bpb": round(evaluate_bpb(m, dev_all, int(corpus["dev_raw_utf8_bytes"]), seq, dev, max_batches=16), 4),
               "nats": source_nats(m), "world": {k: v["acc"] for k, v in score_sets(m, tok, q_small, dev).items()}}
        row["eval_s"] = round(time.time() - t0, 1)
        curve.append(row)
        (out / "curve.json").write_text(json.dumps(curve, indent=1))
        print(json.dumps({"job": spec["id"], **{k: row[k] for k in ("tokens", "bpb", "eval_s")}}), flush=True)
        return {}

    res = train_model(mcfg, tcfg, cursor, dev, dev_eval_fn=on_eval, model=model)
    model = res.pop("model")
    res.pop("eval_history", None)

    # ---- final evaluation and interventions
    final: Dict = {"bpb": round(evaluate_bpb(model, dev_all, int(corpus["dev_raw_utf8_bytes"]), seq, dev, max_batches=64), 4)}
    for eg in model.engrams.values():
        eg.track = True
    for m in model.moe_layers():
        m.track = True
    routing: Dict[str, List[float]] = {}
    nats: Dict[str, float] = {}
    for s, a in dev_src.items():
        for m in model.moe_layers():
            m.counts.zero_()
        nats[s] = nats_per_token(model, a)
        if model.moe_layers():
            c = sum(m.counts for m in model.moe_layers()).float()
            routing[s] = [round(x, 4) for x in (c / c.sum()).tolist()]
    final["nats"] = nats
    final["world"] = score_sets(model, tok, q_full, dev)
    interventions: Dict = {}
    if model.engrams:
        hits = [h for eg in model.engrams.values() for h in (eg.hits or [])]
        allh = torch.cat(hits)
        interventions["row_hits_share"] = {
            "0": round(float((allh == 0).float().mean()), 4), "1-9": round(float(((allh >= 1) & (allh < 10)).float().mean()), 4),
            "10-99": round(float(((allh >= 10) & (allh < 100)).float().mean()), 4), "100+": round(float((allh >= 100).float().mean()), 4),
            "counted_on": "dev sets of " + ",".join(DEV_SOURCES)}
        interventions["gate_mean"] = {k: round(eg.last_gate_mean, 4) for k, eg in model.engrams.items()}
        for eg in model.engrams.values():
            eg.track = False
            eg.enabled = False
        interventions["engram_off"] = {"nats": source_nats(model), "world": score_sets(model, tok, q_full, dev)}
        for eg in model.engrams.values():
            eg.enabled = True
        saved = copy.deepcopy({k: [t.weight.detach().clone() for t in eg.tables] for k, eg in model.engrams.items()})
        for i, eg in enumerate(model.engrams.values()):
            eg.shuffle_rows(seed=i)
        interventions["engram_rows_shuffled"] = {"nats": source_nats(model), "world": score_sets(model, tok, q_full, dev)}
        with torch.no_grad():
            for k, eg in model.engrams.items():
                for t, w in zip(eg.tables, saved[k]):
                    t.weight.copy_(w)
    if model.moe_layers():
        interventions["routing_share_by_source"] = routing
        abl = {}
        for e in range(model.moe_layers()[0].n_experts):
            for m in model.moe_layers():
                m.track = False
                m.mask.fill_(1)
                m.mask[e] = 0
            abl[f"expert_{e}_off"] = source_nats(model)
        for m in model.moe_layers():
            m.mask.fill_(1)
        interventions["expert_ablation_nats"] = abl

    torch.save({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in model.state_dict().items()}, out / "final.pt")
    result = {"spec": spec, "params": model.param_breakdown(), "world_token_share": round(w_share, 5),
              "world_tokens": int(len(wstream)), "train": res, "curve": curve, "final": final,
              "interventions": interventions, "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
              "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"job": spec["id"], "done": True, "bpb": final["bpb"], "tok_per_sec": res["tok_per_sec"]}), flush=True)


# ----------------------------------------------------------------------------- scheduler


def schedule(jobs: List[Dict], out_root: Path, concurrency: int) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if not (out_root / j["id"] / "result.json").exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(pending)} already done, concurrency {concurrency}", flush=True)
    running: List = []
    while pending or running:
        while pending and len(running) < concurrency:
            j = pending.pop(0)
            (out_root / j["id"]).mkdir(parents=True, exist_ok=True)
            log = open(out_root / j["id"] / "log.txt", "a")
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--job", json.dumps(j), "--out", str(out_root)],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
            running.append((j, p, log, time.time()))
            print(f"{time.strftime('%H:%M:%S')} start {j['id']}", flush=True)
        time.sleep(10)
        for item in list(running):
            j, p, log, t0 = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                ok = (out_root / j["id"] / "result.json").exists()
                print(f"{time.strftime('%H:%M:%S')} {'done' if ok else 'FAILED rc=%s' % p.returncode} {j['id']} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan")
    ap.add_argument("--job")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--only", default="", help="comma-separated job ids to keep")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.job:
        run_job(json.loads(a.job), Path(a.out))
        return
    jobs = plan(a.plan)
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j["id"] in keep]
    if a.dry_run:
        for j in jobs:
            print(json.dumps(j))
        return
    schedule(jobs, Path(a.out), a.concurrency)


if __name__ == "__main__":
    main()
