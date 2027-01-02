#!/usr/bin/env python3
"""Do the invented MemoryDecide world's words occur in the real training text?

Counts whole-word occurrences of every invented city, country, job, first name and surname, and
exact full-name occurrences, in the raw jsonl of the training mix (fineweb_edu, dclm_baseline).
A word that is common in real text carries real-world associations into the synthetic test.
"""
import json
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from md_world import make_world  # noqa: E402

RAW = Path("/mnt/scratch/prod_corpus/raw_jsonl")
FILES = ("fineweb_edu.jsonl", "dclm_baseline.jsonl")
PIECES = 48
WORD = re.compile(r"[A-Za-z]+")

W = make_world()
TARGETS = set(W.cities) | set(W.countries) | set(W.jobs)
FIRST = {p["name"].split()[0] for p in W.people}
LAST = {p["name"].split()[1] for p in W.people}
FULL = {p["name"] for p in W.people}
ALL = TARGETS | FIRST | LAST


def scan(job):
    path, start, end = job
    words, full, nbytes = Counter(), Counter(), 0
    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            nbytes += len(line)
            ws = WORD.findall(json.loads(line)["t"])
            for i, w in enumerate(ws):
                if w in ALL:
                    words[w] += 1
                    if w in FIRST and i + 1 < len(ws) and f"{w} {ws[i + 1]}" in FULL:
                        full[f"{w} {ws[i + 1]}"] += 1
    return words, full, nbytes


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = []
    for name in FILES:
        p = RAW / name
        size = os.path.getsize(p)
        step = size // PIECES + 1
        jobs += [(str(p), s, min(s + step, size)) for s in range(0, size, step)]
    words, full, nbytes = Counter(), Counter(), 0
    with Pool(12) as pool:
        for w, fu, b in pool.imap_unordered(scan, jobs):
            words.update(w), full.update(fu)
            nbytes += b
    gb = nbytes / 1e9

    def summ(group, label):
        c = [(x, words.get(x, 0)) for x in sorted(group)]
        hit = [x for x in c if x[1] > 0]
        return {"kind": label, "n": len(c), "n_found": len(hit),
                "top": sorted(hit, key=lambda x: -x[1])[:25]}

    res = {"scanned_gb": round(gb, 2), "files": FILES,
           "cities": summ(W.cities, "city"), "countries": summ(W.countries, "country"),
           "jobs": summ(W.jobs, "job"), "first_names": summ(FIRST, "first"),
           "surnames": summ(LAST, "last"),
           "full_names_found": len(full), "full_names_top": full.most_common(25),
           "elapsed_s": round(time.time() - t0, 1)}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    for k in ("cities", "countries", "jobs", "first_names", "surnames"):
        r = res[k]
        print(f"{k:12s} {r['n_found']}/{r['n']} occur; top {r['top'][:6]}")
    print(f"full names found: {len(full)} {full.most_common(5)}  ({gb:.1f} GB, {res['elapsed_s']}s)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
