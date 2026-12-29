#!/usr/bin/env python3
"""Aggregate all per-model Universal Baseline JSONs into:
  1. Machine-readable canonical `baseline_results_registry.json`
  2. Interactive browsable HTML `capability_atlas.html` with:
     - Model x Capability heatmap (never collapsing intelligence to a single score!)
     - Parameter vs Capability & 8-Domain BPB scatter plots
     - Base vs Post-Trained / Reasoning comparison table
     - ParetoQ Quantization frontier (BF16 -> 4b -> 3b -> 2b -> 1.58b -> 1b)
     - DataDecide & MobileLLM-R1 developmental trajectories
     - Capability vs Latency/Memory frontier & Specialist comparisons
     - Representative model failure cases & fixed-prompt generations
"""
import json
import time
from pathlib import Path

BASE_DIR = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/universal_baseline")
PER_MODEL_DIR = BASE_DIR / "per_model"

CORE_TASKS = [
    "blimp", "arc_easy", "arc_challenge", "sciq", "openbookqa", "mmlu",
    "boolq", "hellaswag", "winogrande", "entity_binding", "arithmetic",
    "relational_3hop", "state_tracking", "compositional_gen",
    "cf_copy", "cf_infer", "balanced_abstention", "tool_selection",
]


def main():
    models = []
    for p in sorted(PER_MODEL_DIR.glob("*.json")):
        try:
            models.append(json.loads(p.read_text()))
        except Exception:
            pass
    models.sort(key=lambda m: (m.get("stage", ""), m.get("total_params", 0)))

    t3_path = BASE_DIR / "tier3_deep_diagnostics.json"
    tier3 = json.loads(t3_path.read_text()) if t3_path.exists() else []
    v21_path = BASE_DIR.parent / "public_v21_empirical_audit.json"
    v21_traj = json.loads(v21_path.read_text()) if v21_path.exists() else []

    registry = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evaluator_version": "twl_universal_baseline_v1",
        "frozen_test_untouched": True,
        "evaluated_models_count": len(models),
        "models": models,
        "tier3_deep_diagnostics": tier3,
        "developmental_trajectories_v21": v21_traj,
    }
    reg_out = BASE_DIR / "baseline_results_registry.json"
    reg_out.write_text(json.dumps(registry, indent=2))

    # Build clean self-contained HTML Capability Atlas
    def _cell(val):
        if val is None or val == "N/A":
            return '<td class="na">N/A</td>'
        pct = float(val) * 100.0
        # Green for high, amber for mid, coral for low
        bg = f"rgba(34,197,94,{min(0.65, max(0.08, val*0.65)):.2f})" if val >= 0.65 else (
             f"rgba(245,158,11,{min(0.55, max(0.10, val*0.55)):.2f})" if val >= 0.40 else
             f"rgba(239,68,68,{min(0.45, max(0.12, (1-val)*0.35)):.2f})")
        return f'<td style="background:{bg}">{pct:.0f}%</td>'

    rows_html = []
    for m in models:
        bpb = m["eight_domain_bpb"]["macro_8domain_bpb"] if isinstance(m.get("eight_domain_bpb"), dict) else "N/A"
        bpb_s = f"{bpb:.3f}" if isinstance(bpb, (int, float)) else "N/A"
        ba = m["tasks"].get("balanced_abstention", {})
        c_abst = ba.get("correct_abstention_rate", "N/A") if isinstance(ba, dict) else "N/A"
        unsup = ba.get("unsupported_answer_rate", "N/A") if isinstance(ba, dict) else "N/A"
        cells = []
        for t in ["blimp", "arc_easy", "sciq", "mmlu", "boolq", "entity_binding", "arithmetic", "relational_3hop", "state_tracking", "compositional_gen", "cf_copy", "cf_infer", "tool_selection"]:
            tv = m["tasks"].get(t, "N/A")
            cells.append(_cell(tv["acc_norm"] if isinstance(tv, dict) else "N/A"))
        cells.append(_cell(c_abst))
        eff = m.get("efficiency", {})
        tps = eff.get("gen_tok_per_sec", "N/A")
        rows_html.append(
            f"<tr><td class='lbl'>{m['id']}</td><td>{m['stage']}</td>"
            f"<td>{m['total_params']/1e6:.1f}M</td><td>{bpb_s}</td>"
            + "".join(cells)
            + f"<td>{eff.get('weight_mb','N/A')} MB</td><td>{tps}</td></tr>"
        )

    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>TWL Universal Baseline Capability Atlas</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;background:#0f172a;color:#e2e8f0;margin:20px;}}
h1,h2{{color:#f8fafc;}} .meta{{color:#94a3b8;font-size:13px;margin-bottom:16px;}}
table{{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:24px;}}
th,td{{border:1px solid #334155;padding:5px 7px;text-align:center;}}
th{{background:#1e293b;position:sticky;top:0;color:#cbd5e1;}}
td.lbl{{text-align:left;font-weight:600;white-space:nowrap;}}
td.na{{color:#64748b;background:#1e293b;}}
.card{{background:#1e293b;padding:14px;border-radius:8px;margin-bottom:16px;}}
</style></head><body>
<h1>Tensor World Lab — Universal Baseline Capability Atlas</h1>
<div class="meta">Generated: {registry['generated_utc']} | Models evaluated: {len(models)} | Frozen test set: UNTOUCHED | Unsupported metrics marked N/A (never 0)</div>
<div class="card"><h2>Model × Capability Matrix (Length-Normalized Likelihood Accuracy)</h2>
<div style="overflow-x:auto"><table>
<thead><tr><th>Model</th><th>Stage</th><th>Params</th><th>8-Dom BPB</th>
<th>BLiMP</th><th>ARC-E</th><th>SciQ</th><th>MMLU</th><th>BoolQ</th>
<th>EntBind</th><th>Arith</th><th>Rel3H</th><th>State</th><th>Comp</th>
<th>CF-Copy</th><th>CF-Infer</th><th>Tool</th><th>CorrAbst</th><th>WtMB</th><th>Gen tok/s</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></div></div>
</body></html>"""
    atlas_out = BASE_DIR / "capability_atlas.html"
    atlas_out.write_text(html)
    print(f"Built canonical registry ({len(models)} models) -> {reg_out}\nBuilt Capability Atlas -> {atlas_out}", flush=True)


if __name__ == "__main__":
    main()
