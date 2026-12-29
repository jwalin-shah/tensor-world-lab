#!/usr/bin/env python3
"""Point 2 (Part A): Forensic analysis of cf_infer predictions from saved Tier 1 JSONL files.

Inspects exact option-choice distribution (is the model falling into the 'copy v days' trap?),
raw vs length-normalized vs PMI-calibrated accuracy, and free generations.
"""
import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/universal_baseline")
SUITE = json.loads((BASE_DIR / "tier1_eval_suite_v1.json").read_text())
CF_INFER_ITEMS = SUITE["cf_infer"]


def classify_choice(item: dict, choice_idx: int) -> str:
    txt = item["choices"][choice_idx].strip()
    import re
    v = int(re.search(r"(\d+) days", item["prompt"]).group(1))
    val = int(re.search(r"(\d+) days", txt).group(1))
    if val == 2 * v:
        return "GOLD_2v"
    if val == v:
        return "COPY_TRAP_v"
    if val == 2 * v + 10:
        return "NEAR_2v_plus10"
    if val == v + 2:
        return "NEAR_v_plus2"
    return f"OTHER_{val}"


def main():
    out = []
    for p in sorted((BASE_DIR / "predictions").glob("*.jsonl")):
        mid = p.stem
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        inf_rows = [r for r in rows if r["task"] == "cf_infer"]
        if not inf_rows:
            continue
        c_raw, c_norm, c_cal = Counter(), Counter(), Counter()
        for r in inf_rows:
            it = CF_INFER_ITEMS[r["idx"]]
            c_raw[classify_choice(it, r["pred_raw"])] += 1
            c_norm[classify_choice(it, r["pred_norm"])] += 1
            c_cal[classify_choice(it, r["pred_cal"])] += 1
        n = len(inf_rows)
        rec = {
            "id": mid, "n": n,
            "acc_raw": round(c_raw["GOLD_2v"] / n, 4),
            "acc_norm": round(c_norm["GOLD_2v"] / n, 4),
            "acc_cal": round(c_cal["GOLD_2v"] / n, 4),
            "copy_trap_norm_rate": round(c_norm["COPY_TRAP_v"] / n, 4),
            "copy_trap_cal_rate": round(c_cal["COPY_TRAP_v"] / n, 4),
            "norm_choice_dist": dict(c_norm),
            "cal_choice_dist": dict(c_cal),
        }
        out.append(rec)
        print(
            f"  {mid:28s} | raw={rec['acc_raw']:.2f} norm={rec['acc_norm']:.2f} cal={rec['acc_cal']:.2f} | "
            f"COPY_TRAP(v): norm={rec['copy_trap_norm_rate']:.2f} cal={rec['copy_trap_cal_rate']:.2f} | norm_dist={dict(c_norm)}",
            flush=True,
        )
    (BASE_DIR / "diag_cf_infer_forensics.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {BASE_DIR / 'diag_cf_infer_forensics.json'} ({len(out)} models)")


if __name__ == "__main__":
    main()
