"""Unified local runner executing Batch 2, Batch 3, and Batch 4 experiments (E02-E10)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from twlab.benchmarks.associative_memory import run_associative_memory_benchmark
from twlab.benchmarks.causal_discovery import run_causal_discovery_benchmark
from twlab.benchmarks.digital_diagnosis import run_digital_diagnosis_benchmark
from twlab.benchmarks.jepa_world_model import run_jepa_vs_pixel_benchmark
from twlab.benchmarks.physical_control import run_physical_control_benchmark
from twlab.benchmarks.sciknow import (
    generate_sciknow_dataset,
    grade_sciknow_prediction,
    memorized_textbook_baseline,
    symbolic_science_solver,
)
from twlab.benchmarks.world_representations import run_representation_benchmark
from twlab.core.config import set_global_seed
from twlab.data.graph_reasoning import generate_reachability_dataset
from twlab.eval.grader import evaluate_predictor
from twlab.models.recursive_and_bdh import (
    train_adaptive_recurrent,
    train_mini_bdh,
    train_tiny_recursive,
)
from twlab.models.soft_tensor_logic import train_soft_tensor_logic


def run_all_local_batches(runs_dir: Path = Path("runs"), seed: int = 42) -> dict[str, Any]:
    """Execute E02 through E10 locally (Tier 0, $0) and write reproducible manifests."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()
    summary: dict[str, Any] = {}

    # Shared reachability dataset for E02 and E03
    ds = generate_reachability_dataset(seed=seed, n_train=240, n_val=60, n_test_id=100, n_ood=100)
    train_ex = [ex for ex in ds["examples"] if ex["split"] == "train"]
    val_ex = [ex for ex in ds["examples"] if ex["split"] == "val"]
    test_id_ex = [ex for ex in ds["examples"] if ex["split"] == "test-id"]
    ood_ex = [ex for ex in ds["examples"] if ex["split"] == "unseen-structures"]

    # --- E02 (WP-011 / WS01): Differentiable Soft Tensor Logic Rule Learning ---
    set_global_seed(seed)
    soft_model, soft_res = train_soft_tensor_logic(train_ex, epochs=22, lr=0.22)
    e02_id = evaluate_predictor(test_id_ex, soft_model.predict_prob, "test-id")
    e02_ood = evaluate_predictor(ood_ex, soft_model.predict_prob, "unseen-structures")
    summary["E02_soft_tensor_logic"] = {
        "workstream": "WS01",
        "work_package": "WP-011",
        "params": soft_model.parameter_count(),
        "train_seconds": round(soft_res.train_seconds, 3),
        "learned_weights": soft_res.learned_weights,
        "test_id_acc": round(e02_id.accuracy, 4),
        "ood_acc": round(e02_ood.accuracy, 4),
    }

    # --- E03 (WP-012 / WS03): Adaptive-K Recurrent vs. TRM vs. Mini-BDH (3-seed) ---
    seeds = [42, 43, 44]
    e03_models: dict[str, dict[str, list[float]]] = {
        "adaptive-recurrent-gnn": {"id": [], "ood": [], "sec": [], "params": []},
        "tiny-recursive-trm": {"id": [], "ood": [], "sec": [], "params": []},
        "mini-bdh-hebbian": {"id": [], "ood": [], "sec": [], "params": []},
    }
    for s in seeds:
        set_global_seed(s)
        m_ad, r_ad = train_adaptive_recurrent(train_ex, val_ex, hidden_dim=28, epochs=20, seed=s)
        id_ad = evaluate_predictor(
            test_id_ex,
            lambda n, e, src, dst, m=m_ad: float(
                m.forward(
                    __import__("torch").tensor(
                        [[1.0 if [u, v] in e else 0.0 for v in range(n)] for u in range(n)]
                    ),
                    src,
                    dst,
                    steps=n,
                ).sigmoid().item()
            ),
            "test-id",
        )
        ood_ad = evaluate_predictor(
            ood_ex,
            lambda n, e, src, dst, m=m_ad: float(
                m.forward(
                    __import__("torch").tensor(
                        [[1.0 if [u, v] in e else 0.0 for v in range(n)] for u in range(n)]
                    ),
                    src,
                    dst,
                    steps=n,
                ).sigmoid().item()
            ),
            "unseen-structures",
        )
        e03_models["adaptive-recurrent-gnn"]["id"].append(id_ad.accuracy)
        e03_models["adaptive-recurrent-gnn"]["ood"].append(ood_ad.accuracy)
        e03_models["adaptive-recurrent-gnn"]["sec"].append(r_ad.train_seconds)
        e03_models["adaptive-recurrent-gnn"]["params"].append(r_ad.parameter_count)

        set_global_seed(s)
        m_trm, r_trm = train_tiny_recursive(train_ex, val_ex, hidden_dim=28, epochs=18)
        id_trm = evaluate_predictor(test_id_ex, m_trm.predict_prob, "test-id")
        ood_trm = evaluate_predictor(ood_ex, m_trm.predict_prob, "unseen-structures")
        e03_models["tiny-recursive-trm"]["id"].append(id_trm.accuracy)
        e03_models["tiny-recursive-trm"]["ood"].append(ood_trm.accuracy)
        e03_models["tiny-recursive-trm"]["sec"].append(r_trm.train_seconds)
        e03_models["tiny-recursive-trm"]["params"].append(r_trm.parameter_count)

        set_global_seed(s)
        m_bdh, r_bdh = train_mini_bdh(train_ex, val_ex, hidden_dim=28, epochs=18)
        id_bdh = evaluate_predictor(test_id_ex, m_bdh.predict_prob, "test-id")
        ood_bdh = evaluate_predictor(ood_ex, m_bdh.predict_prob, "unseen-structures")
        e03_models["mini-bdh-hebbian"]["id"].append(id_bdh.accuracy)
        e03_models["mini-bdh-hebbian"]["ood"].append(ood_bdh.accuracy)
        e03_models["mini-bdh-hebbian"]["sec"].append(r_bdh.train_seconds)
        e03_models["mini-bdh-hebbian"]["params"].append(r_bdh.parameter_count)

    summary["E03_ws03_architectures_3seed"] = {
        "workstream": "WS03",
        "work_package": "WP-012",
        "seeds": seeds,
        "results": {
            k: {
                "params": int(v["params"][0]),
                "mean_id_acc": round(float(np.mean(v["id"])), 4),
                "mean_ood_acc": round(float(np.mean(v["ood"])), 4),
                "std_ood_acc": round(float(np.std(v["ood"])), 4),
                "mean_train_sec": round(float(np.mean(v["sec"])), 2),
            }
            for k, v in e03_models.items()
        },
    }

    # --- E04 (WP-013 / WS04): Associative Memory & Interference ---
    mem_res = run_associative_memory_benchmark(seed=seed)
    summary["E04_associative_memory"] = {
        "workstream": "WS04",
        "work_package": "WP-013",
        "results": [r.to_dict() for r in mem_res],
    }

    # --- E05 (WP-014 / WS05+WS10): SciKnow-TWL v1 (800 items) ---
    sci_ds = generate_sciknow_dataset(seed=seed, per_domain=200)
    sci_eval: dict[str, dict[str, float]] = {}
    for solver_name, solver_fn in [
        ("symbolic-first-principles", symbolic_science_solver),
        ("memorized-textbook-baseline", memorized_textbook_baseline),
    ]:
        split_hits: dict[str, list[int]] = {}
        for item in sci_ds["items"]:
            pv, pu = solver_fn(item)
            ok, _ = grade_sciknow_prediction(item, pv, pu)
            split_hits.setdefault(item["split"], []).append(int(ok))
        sci_eval[solver_name] = {
            sp: round(float(np.mean(vals)), 4) for sp, vals in sorted(split_hits.items())
        }
    summary["E05_sciknow_twl_v1"] = {
        "workstream": "WS05/WS10",
        "work_package": "WP-014",
        "dataset_version": sci_ds["dataset_version"],
        "total_items": sci_ds["total_items"],
        "results": sci_eval,
    }

    # --- E06 (WP-015 / WS02): World Representations ---
    rep_res = run_representation_benchmark(seed=seed)
    summary["E06_world_representations"] = {
        "workstream": "WS02",
        "work_package": "WP-015",
        "results": [r.to_dict() for r in rep_res],
    }

    # --- E07 (WP-016 / WS06): Mini-JEPA vs. Pixel Autoencoder World Model ---
    jepa_res = run_jepa_vs_pixel_benchmark(seed=seed, epochs=35)
    summary["E07_jepa_world_model"] = {
        "workstream": "WS06",
        "work_package": "WP-016",
        "results": [r.to_dict() for r in jepa_res],
    }

    # --- E08 (WP-017/WP-018 / WS07): Causal Discovery & Active Interventions ---
    causal_res = run_causal_discovery_benchmark(num_trials=12, d=5, seed=seed)
    summary["E08_causal_discovery"] = {
        "workstream": "WS07",
        "work_package": "WP-017/WP-018",
        "results": [r.to_dict() for r in causal_res],
    }

    # --- E09 (WP-019 / WS08): Sandboxed Digital Diagnosis ---
    dig_res = run_digital_diagnosis_benchmark()
    summary["E09_digital_diagnosis"] = {
        "workstream": "WS08",
        "work_package": "WP-019",
        "results": [r.to_dict() for r in dig_res],
    }

    # --- E10 (WP-020 / WS09): Physical Dynamics & Energy Conservation ---
    phys_res = run_physical_control_benchmark(seed=seed, epochs=60)
    summary["E10_physical_dynamics"] = {
        "workstream": "WS09",
        "work_package": "WP-020",
        "results": [r.to_dict() for r in phys_res],
    }

    summary["total_wall_seconds"] = round(time.perf_counter() - t_total, 2)
    out_path = runs_dir / "ALL_BATCHES_SUMMARY.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary
