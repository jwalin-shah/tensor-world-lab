#!/usr/bin/env python3
"""MemoryDecide synthetic world: invented facts mixed into pretraining, with known exposure counts.

People have a city and a job; cities have a country. People are split into frequency groups whose
facts are stated REPS[group] times over a run; 'unseen' people are never stated (leak check).
Each relation has 3 training wordings and 1 held-out wording. Two-hop questions (person -> country)
are never stated in any wording.

Scoring: rank the true answer against distractors of the same kind by the mean log-probability of
the answer tokens (the wave 1 dev_capability_eval convention). Chance = 1 / n_choices.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

REPS = (1, 4, 16, 64)
CITY_REPS = 64
SYL = ("ka", "lo", "mi", "ren", "tos", "vek", "dra", "shi", "pol", "an", "tur", "vi", "bel", "gor", "nesh",
       "ul", "zar", "qui", "fen", "ost", "ra", "thi", "mor", "cal", "dun", "es", "brin", "yol", "hax", "pe")

TRAIN = {
    "city": ("{p} lives in {a}.", "{p} has made a home in {a}.", "Everyone knows that {p} resides in {a}."),
    "job": ("{p} works as a {a}.", "By trade, {p} is a {a}.", "{p} earns a living as a {a}."),
    "country": ("{p} is a city in {a}.", "The city of {p} lies in {a}.", "{p} belongs to the nation of {a}."),
}
# Prompts end right before the answer; the answer is scored as " " + answer.
ASK_TRAIN = {"city": "{p} lives in", "job": "{p} works as a", "country": "{p} is a city in"}
ASK_HELDOUT = {"city": "The home city of {p} is", "job": "The profession of {p} is that of a"}
ASK_TWO_HOP = "{p} lives in a city in the country of"


@dataclass
class World:
    people: List[Dict]          # name, city, job, group (0..3, or -1 = unseen)
    cities: List[str]
    countries: List[str]
    jobs: List[str]
    city_country: Dict[str, str]
    seed: int


def _word(rng: random.Random, used: set, lo: int, hi: int) -> str:
    while True:
        w = "".join(rng.choice(SYL) for _ in range(rng.randint(lo, hi))).capitalize()
        if w not in used:
            used.add(w)
            return w


def make_world(seed: int = 0, n_people: int = 4000, n_unseen: int = 500, n_cities: int = 200,
               n_countries: int = 20, n_jobs: int = 50) -> World:
    rng = random.Random(seed)
    used: set = set()
    countries = [_word(rng, used, 2, 3) + "ia" for _ in range(n_countries)]
    cities = [_word(rng, used, 2, 3) for _ in range(n_cities)]
    jobs = [_word(rng, used, 2, 2).lower() + "er" for _ in range(n_jobs)]
    city_country = {c: countries[i % n_countries] for i, c in enumerate(cities)}
    names: set = set()
    people = []
    for i in range(n_people + n_unseen):
        while True:
            name = f"{_word(rng, set(), 2, 2)} {_word(rng, set(), 2, 3)}"
            if name not in names and name.split()[0] not in used:
                names.add(name)
                break
        people.append({"name": name, "city": rng.choice(cities), "job": rng.choice(jobs),
                       "group": (i % len(REPS)) if i < n_people else -1})
    return World(people, cities, countries, jobs, city_country, seed)


def training_statements(w: World, seed: int = 0) -> List[str]:
    rng = random.Random(seed)
    out: List[str] = []
    for p in w.people:
        if p["group"] < 0:
            continue
        for rel in ("city", "job"):
            for r in range(REPS[p["group"]]):
                out.append(TRAIN[rel][r % 3].format(p=p["name"], a=p[rel]))
    for c, k in w.city_country.items():
        for r in range(CITY_REPS):
            out.append(TRAIN["country"][r % 3].format(p=c, a=k))
    rng.shuffle(out)
    return out


def world_token_stream(w: World, tok, seed: int = 0) -> np.ndarray:
    """Token ids of all training statements, newline separated, as uint16."""
    ids: List[int] = []
    for s in training_statements(w, seed):
        ids.extend(tok.encode(s + "\n").ids)
    arr = np.asarray(ids, dtype=np.int64)
    assert arr.max() < 65536
    return arr.astype(np.uint16)


def build_questions(w: World, n_per_group: int = 250, n_choices: int = 20, seed: int = 7) -> Dict[str, List[Dict]]:
    """Question sets keyed '<kind>/<group>', each item {prompt, choices, gold}."""
    rng = random.Random(seed)

    def choices(true: str, pool: List[str]) -> (List[str], int):
        k = min(n_choices, len(pool))
        opts = [true] + rng.sample([x for x in pool if x != true], k - 1)
        rng.shuffle(opts)
        return opts, opts.index(true)

    sets: Dict[str, List[Dict]] = {}
    groups = sorted({p["group"] for p in w.people})
    for g in groups:
        members = [p for p in w.people if p["group"] == g]
        sample = rng.sample(members, min(n_per_group, len(members)))
        gname = "unseen" if g < 0 else f"x{REPS[g]}"
        for rel, pool in (("city", w.cities), ("job", w.jobs)):
            for kind, ask in (("train", ASK_TRAIN[rel]), ("heldout", ASK_HELDOUT[rel])):
                items = []
                for p in sample:
                    opts, gold = choices(p[rel], pool)
                    items.append({"prompt": ask.format(p=p["name"]), "choices": opts, "gold": gold})
                sets[f"{rel}_{kind}/{gname}"] = items
        items = []
        for p in sample:
            opts, gold = choices(w.city_country[p["city"]], w.countries)
            items.append({"prompt": ASK_TWO_HOP.format(p=p["name"]), "choices": opts, "gold": gold})
        sets[f"two_hop/{gname}"] = items
    items = []
    for c in rng.sample(w.cities, min(n_per_group, len(w.cities))):
        opts, gold = choices(w.city_country[c], w.countries)
        items.append({"prompt": ASK_TRAIN["country"].format(p=c), "choices": opts, "gold": gold})
    sets["country_train/x64"] = items
    return sets


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


@torch.no_grad()
def score_sets(model, tok, sets: Dict[str, List[Dict]], device: torch.device, batch_seqs: int = 512) -> Dict[str, Dict]:
    """Accuracy per question set. All (prompt, choice) pairs are scored in padded batches."""
    was_training = model.training
    model.eval()
    seqs, spans, owners = [], [], []   # owners: (set, item index, choice index)
    for name, items in sets.items():
        for qi, it in enumerate(items):
            p_ids = tok.encode(it["prompt"]).ids
            for ci, c in enumerate(it["choices"]):
                c_ids = tok.encode(" " + c).ids
                seqs.append(p_ids + c_ids)
                spans.append((len(p_ids), len(c_ids)))
                owners.append((name, qi, ci))
    scores = torch.empty(len(seqs))
    for s in range(0, len(seqs), batch_seqs):
        chunk = seqs[s : s + batch_seqs]
        L = max(len(x) for x in chunk)
        x = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, ids in enumerate(chunk):
            x[i, : len(ids)] = torch.tensor(ids)
        x = x.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x[:, :-1])
        lp = F.log_softmax(logits.float(), dim=-1)
        tgt = lp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1).cpu()
        for i in range(len(chunk)):
            p_len, c_len = spans[s + i]
            scores[s + i] = tgt[i, p_len - 1 : p_len - 1 + c_len].mean()
    best: Dict = {}
    for (name, qi, ci), sc in zip(owners, scores.tolist()):
        key = (name, qi)
        if key not in best or sc > best[key][1]:
            best[key] = (ci, sc)
    out: Dict[str, Dict] = {}
    for name, items in sets.items():
        hits = sum(1 for qi, it in enumerate(items) if best[(name, qi)][0] == it["gold"])
        n = len(items)
        out[name] = {"n": n, "acc": round(hits / max(1, n), 4), "chance": round(1 / len(items[0]["choices"]), 4),
                     "ci95": wilson(hits, n)}
    if was_training:
        model.train()
    return out
