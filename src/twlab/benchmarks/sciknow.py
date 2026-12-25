"""WP-014: SciKnow-TWL v1 Scientific Knowledge Benchmark & Independent Dimensional Grader (WS05/WS10).

Generates 800 procedurally parameterized scientific reasoning items across 4 domains
(mechanics, chemistry, genetics, circuits) and 3 anti-memorization splits
(id-known-values, ood-perturbed-units, counterfactual-law).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

# Dimensional exponent vectors: (Mass M, Length L, Time T, Current I, Temp Theta, Amount N)
DIMENSIONS: dict[str, tuple[int, int, int, int, int, int]] = {
    "J": (1, 2, -2, 0, 0, 0),
    "kJ": (1, 2, -2, 0, 0, 0),
    "m/s": (0, 1, -1, 0, 0, 0),
    "mol": (0, 0, 0, 0, 0, 1),
    "dimensionless": (0, 0, 0, 0, 0, 0),
    "A": (0, 0, 0, 1, 0, 0),
    "mA": (0, 0, 0, 1, 0, 0),
    "V": (1, 2, -3, -1, 0, 0),
    "W": (1, 2, -3, 0, 0, 0),
}

UNIT_SCALE_TO_SI: dict[str, float] = {
    "J": 1.0,
    "kJ": 1000.0,
    "m/s": 1.0,
    "mol": 1.0,
    "dimensionless": 1.0,
    "A": 1.0,
    "mA": 1e-3,
    "V": 1.0,
    "W": 1.0,
}


@dataclass
class SciKnowItem:
    item_id: str
    domain: str
    split: str
    prompt: str
    params: dict[str, float]
    target_value: float
    target_unit: str
    underdetermined: bool = False


def generate_sciknow_dataset(seed: int = 42, per_domain: int = 200) -> dict[str, Any]:
    """Generate 800 (4 x 200) deterministic SciKnow-TWL v1 items."""
    rng = random.Random(seed)
    splits = ["id-known-values", "ood-perturbed-units", "counterfactual-law"]
    items: list[SciKnowItem] = []

    # 1. Classical Mechanics: Gravitational potential -> kinetic speed v = sqrt(2 g h)
    for i in range(per_domain):
        split = splits[i % 3]
        g = 9.81 if split != "counterfactual-law" else round(rng.uniform(1.5, 25.0), 2)
        h = round(rng.uniform(2.0, 40.0), 2) if split == "id-known-values" else round(rng.uniform(50.0, 500.0), 2)
        mass = round(rng.uniform(1.0, 20.0), 2)  # distractor for speed, needed for energy
        ask_energy = (i % 2 == 0)
        if ask_energy:
            val_j = mass * g * h
            unit = "kJ" if split == "ood-perturbed-units" else "J"
            target = val_j / UNIT_SCALE_TO_SI[unit]
            prompt = f"Mass {mass} kg falls {h} m under g={g} m/s^2. Compute kinetic energy in {unit}."
        else:
            unit = "m/s"
            target = math.sqrt(2.0 * g * h)
            prompt = f"Mass {mass} kg falls {h} m from rest under g={g} m/s^2. Compute impact speed in m/s."
        items.append(
            SciKnowItem(
                item_id=f"mech-{i:04d}",
                domain="mechanics",
                split=split,
                prompt=prompt,
                params={"mass_kg": mass, "height_m": h, "g": g, "ask_energy": float(ask_energy)},
                target_value=target,
                target_unit=unit,
            )
        )

    # 2. Chemical Stoichiometry: a A + b B -> c C (limiting reagent)
    for i in range(per_domain):
        split = splits[i % 3]
        a_coef = 2.0 if split != "counterfactual-law" else float(rng.randint(1, 4))
        b_coef = 1.0 if split != "counterfactual-law" else float(rng.randint(1, 4))
        c_coef = 2.0 if split != "counterfactual-law" else float(rng.randint(1, 5))
        mol_a = round(rng.uniform(1.0, 12.0), 2)
        mol_b = round(rng.uniform(1.0, 12.0), 2)
        target = min(mol_a / a_coef, mol_b / b_coef) * c_coef
        items.append(
            SciKnowItem(
                item_id=f"chem-{i:04d}",
                domain="chemistry",
                split=split,
                prompt=(
                    f"Reaction {a_coef}A + {b_coef}B -> {c_coef}C with {mol_a} mol A and "
                    f"{mol_b} mol B. Compute moles of C produced."
                ),
                params={
                    "a_coef": a_coef,
                    "b_coef": b_coef,
                    "c_coef": c_coef,
                    "mol_a": mol_a,
                    "mol_b": mol_b,
                },
                target_value=target,
                target_unit="mol",
            )
        )

    # 3. Population Genetics: Hardy-Weinberg heterozygote frequency 2pq (or counterfactual 3pq)
    for i in range(per_domain):
        split = splits[i % 3]
        p = round(rng.uniform(0.05, 0.95), 3)
        q = 1.0 - p
        mult = 2.0 if split != "counterfactual-law" else round(rng.uniform(1.2, 2.5), 2)
        target = mult * p * q
        items.append(
            SciKnowItem(
                item_id=f"gen-{i:04d}",
                domain="genetics",
                split=split,
                prompt=f"Allele frequency p={p} (q=1-p). Compute heterozygote index {mult}*p*q.",
                params={"p": p, "mult": mult},
                target_value=target,
                target_unit="dimensionless",
            )
        )

    # 4. Linear Circuits: Series Ohm's law I = V / (R1 + R2)
    for i in range(per_domain):
        split = splits[i % 3]
        v = round(rng.uniform(3.0, 24.0), 2)
        r1 = round(rng.uniform(10.0, 500.0), 2)
        r2 = round(rng.uniform(10.0, 500.0), 2)
        scale = 1.0 if split != "counterfactual-law" else round(rng.uniform(0.5, 2.0), 2)
        unit = "mA" if split == "ood-perturbed-units" else "A"
        current_a = (v / (r1 + r2)) * scale
        target = current_a / UNIT_SCALE_TO_SI[unit]
        items.append(
            SciKnowItem(
                item_id=f"circ-{i:04d}",
                domain="circuits",
                split=split,
                prompt=f"Voltage {v} V across series R1={r1} ohm, R2={r2} ohm (scale={scale}). Compute current in {unit}.",
                params={"v": v, "r1": r1, "r2": r2, "scale": scale},
                target_value=target,
                target_unit=unit,
            )
        )

    payload = [asdict(it) for it in items]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    return {
        "task": "sciknow_twl_v1",
        "dataset_version": f"sciknow-v1-s{seed}-{digest}",
        "total_items": len(payload),
        "items": payload,
    }


def grade_sciknow_prediction(
    item: dict[str, Any], pred_value: float, pred_unit: str, rtol: float = 1e-3
) -> tuple[bool, str]:
    """Independent dimensional + numerical equivalence grader."""
    target_unit = item["target_unit"]
    if pred_unit not in DIMENSIONS:
        return False, f"unknown_unit:{pred_unit}"
    if DIMENSIONS[pred_unit] != DIMENSIONS[target_unit]:
        return False, f"dimension_mismatch:{pred_unit}!={target_unit}"

    pred_si = pred_value * UNIT_SCALE_TO_SI[pred_unit]
    target_si = float(item["target_value"]) * UNIT_SCALE_TO_SI[target_unit]
    if math.isclose(pred_si, target_si, rel_tol=rtol, abs_tol=1e-6):
        return True, "exact"
    return False, "numeric_mismatch"


def symbolic_science_solver(item: dict[str, Any]) -> tuple[float, str]:
    """Exact first-principles solver obeying explicit physical laws and units."""
    p = item["params"]
    domain = item["domain"]
    unit = item["target_unit"]
    if domain == "mechanics":
        if p["ask_energy"] > 0.5:
            val_si = p["mass_kg"] * p["g"] * p["height_m"]
            return val_si / UNIT_SCALE_TO_SI[unit], unit
        return math.sqrt(2.0 * p["g"] * p["height_m"]), "m/s"
    if domain == "chemistry":
        return min(p["mol_a"] / p["a_coef"], p["mol_b"] / p["b_coef"]) * p["c_coef"], "mol"
    if domain == "genetics":
        return p["mult"] * p["p"] * (1.0 - p["p"]), "dimensionless"
    if domain == "circuits":
        val_si = (p["v"] / (p["r1"] + p["r2"])) * p["scale"]
        return val_si / UNIT_SCALE_TO_SI[unit], unit
    raise ValueError(f"Unknown domain: {domain}")


def memorized_textbook_baseline(item: dict[str, Any]) -> tuple[float, str]:
    """Baseline that assumes standard textbook constants (g=9.81, 2A+B->2C, 2pq, SI units).

    Demonstrates why ood-perturbed-units and counterfactual-law catch memorization!
    """
    p = item["params"]
    domain = item["domain"]
    if domain == "mechanics":
        if p["ask_energy"] > 0.5:
            return p["mass_kg"] * 9.81 * p["height_m"], "J"
        return math.sqrt(2.0 * 9.81 * p["height_m"]), "m/s"
    if domain == "chemistry":
        return min(p["mol_a"] / 2.0, p["mol_b"] / 1.0) * 2.0, "mol"
    if domain == "genetics":
        return 2.0 * p["p"] * (1.0 - p["p"]), "dimensionless"
    if domain == "circuits":
        return p["v"] / (p["r1"] + p["r2"]), "A"
    raise ValueError(f"Unknown domain: {domain}")
