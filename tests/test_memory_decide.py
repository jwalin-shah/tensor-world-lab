"""MemoryDecide: MoE and Engram layers, the synthetic world, and trainer integration."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "campaign"))

from md_layers import MDConfig, MDTransformer, next_prime  # noqa: E402
from md_world import ASK_HELDOUT, ASK_TWO_HOP, REPS, build_questions, make_world, score_sets, training_statements  # noqa: E402
from twl_trainer import DeterministicTokenCursor, TrainConfig, TWLModelConfig, TWLTransformer, train_model  # noqa: E402

V = 300


def cfg(**kw):
    base = dict(vocab_size=V, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=64)
    base.update(kw)
    return MDConfig(**base)


ARCHS = {
    "dense": {},
    "moe": {"n_experts": 4},
    "engram": {"engram_layers": (1, 2), "engram_table_params": 3 * 3 * 64 * 96 * 4, "engram_dim": 16},
    "moe_engram": {"n_experts": 3, "engram_layers": (1, 2), "engram_table_params": 3 * 64 * 96 * 4, "engram_dim": 16},
}


def test_dense_matches_wave1_param_count():
    c = cfg()
    dense = MDTransformer(c).param_breakdown()
    ref = TWLTransformer(TWLModelConfig(**{k: getattr(c, k) for k in TWLModelConfig.__dataclass_fields__})).param_breakdown()
    assert dense["total"] == ref["total"]


def test_active_params_match_dense_and_tables_hit_target():
    dense = MDTransformer(cfg()).param_breakdown()
    moe = MDTransformer(cfg(**ARCHS["moe"])).param_breakdown()
    eng = MDTransformer(cfg(**ARCHS["engram"])).param_breakdown()
    # MoE: same active compute as dense, plus only the router
    assert moe["active_total"] - dense["total"] == 4 * 64 * 4
    assert moe["total"] - dense["total"] == 3 * 3 * 64 * 96 * 4 + 4 * 64 * 4
    # Engram: table within 2% of target (prime rounding), active = dense + projections/norms/conv
    target = ARCHS["engram"]["engram_table_params"]
    assert abs(eng["engram_table"] - target) / target < 0.02
    assert 0 < eng["active_total"] - dense["total"] < 0.5 * dense["total"]


@pytest.mark.parametrize("arch", list(ARCHS))
def test_forward_backward_and_causality(arch):
    torch.manual_seed(0)
    m = MDTransformer(cfg(**ARCHS[arch]))
    x = torch.randint(0, V, (2, 32))
    loss = m(x, torch.randint(0, V, (2, 32)))
    loss.backward()
    assert torch.isfinite(loss)
    if arch.startswith("moe"):
        assert all(float(l.aux) > 0 for l in m.moe_layers())
    if "engram" in arch:
        grads = [t.weight.grad for eg in m.engrams.values() for t in eg.tables]
        assert all(g is not None and g.abs().sum() > 0 for g in grads)
    # Changing token 20 must not change logits before position 20 (conv and hashing are causal).
    m.eval()
    y = x.clone()
    y[:, 20] = (y[:, 20] + 1) % V
    with torch.no_grad():
        a, b = m(x), m(y)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5)
    assert not torch.allclose(a[:, 20:], b[:, 20:])


def test_engram_switches():
    torch.manual_seed(0)
    m = MDTransformer(cfg(**ARCHS["engram"])).eval()
    eg = m.engrams["1"]
    x = torch.randint(0, V, (1, 16))
    ids = eg.indices(x)
    assert len(ids) == 4 and all(int(t.max()) < eg.rows and int(t.min()) >= 0 for t in ids)
    assert eg.rows == next_prime(eg.rows)
    with torch.no_grad():
        base = m(x)
        for e in m.engrams.values():
            e.enabled = False
        off = m(x)
        for e in m.engrams.values():
            e.enabled = True
        e1 = m.engrams["1"]
        e1.track = True
        m(x)
    assert not torch.allclose(base, off)
    assert int(sum(h.sum() for h in e1.hits)) == 4 * 16


def test_expert_mask_reroutes():
    torch.manual_seed(0)
    m = MDTransformer(cfg(**ARCHS["moe"])).eval()
    x = torch.randint(0, V, (2, 32))
    for l in m.moe_layers():
        l.track = True
        l.mask[0] = 0
    with torch.no_grad():
        m(x)
    assert all(int(l.counts[0]) == 0 and int(l.counts.sum()) == 64 for l in m.moe_layers())


def test_world_exposure_and_held_out_wordings():
    w = make_world(seed=0, n_people=40, n_unseen=8, n_cities=10, n_countries=4, n_jobs=6)
    st = training_statements(w)
    text = "\n".join(st)
    for p in w.people:
        n = sum(s.startswith(p["name"] + " ") or (" " + p["name"] + " ") in s for s in st)
        assert n == (0 if p["group"] < 0 else 2 * REPS[p["group"]]), p
    for p in w.people[:5]:
        assert ASK_HELDOUT["city"].format(p=p["name"]) not in text
        assert ASK_TWO_HOP.format(p=p["name"]) not in text
    names = {p["name"].split()[0] for p in w.people}
    assert not names & set(w.cities) and not names & set(w.countries)


class CharTok:
    class E:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, s):
        return self.E([ord(c) % V for c in s])


def test_score_sets_on_untrained_model_is_near_chance():
    w = make_world(seed=0, n_people=200, n_unseen=40, n_cities=30, n_countries=10, n_jobs=20)
    sets = build_questions(w, n_per_group=40, n_choices=10)
    assert {"city_train/x1", "city_heldout/x64", "two_hop/unseen", "country_train/x64"} <= set(sets)
    torch.manual_seed(0)
    m = MDTransformer(cfg(max_seq_len=128))
    res = score_sets(m, CharTok(), sets, torch.device("cpu"), batch_seqs=256)
    accs = [r["acc"] for r in res.values()]
    assert all(r["chance"] == 0.1 for r in res.values())
    assert 0.0 < np.mean(accs) < 0.3


def test_train_model_accepts_prebuilt_moe_engram_model():
    torch.manual_seed(0)
    c = cfg(**ARCHS["moe_engram"])
    tokens = np.tile(np.random.default_rng(0).integers(0, V, 37), 600).astype(np.uint16)  # learnable: period 37
    cursor = DeterministicTokenCursor(tokens, batch_size=4, seq_len=32)
    tcfg = TrainConfig(max_tokens=4 * 32 * 30, batch_size=4, seq_len=32, lr=3e-3, checkpoint_tokens=(), use_bf16=False)
    res = train_model(c, tcfg, cursor, torch.device("cpu"), model=MDTransformer(c))
    assert isinstance(res["model"], MDTransformer)
    assert res["steps"] == 30 and res["loss_end"] < res["loss_start"]
    groups = torch.optim.AdamW(res["model"].optimizer_param_groups(0.01)).param_groups
    assert [g["weight_decay"] for g in groups] == [0.01, 0.0]
