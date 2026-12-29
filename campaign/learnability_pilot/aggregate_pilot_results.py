#!/usr/bin/env python3
"""Aggregate all completed Learnability & Retention Pilot runs into canonical summary JSON & tables."""
import json
import time
from pathlib import Path
import numpy as np

PILOT_DIR = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/learnability_pilot")
RUNS_DIR = PILOT_DIR / "runs"


def mean_metric(runs_n, arm, section, key):
    vals = []
    for r in runs_n:
        a = r.get(arm)
        if not a: continue
        ev = a.get("eval") if isinstance(a, dict) and "eval" in a else a
        if isinstance(ev, dict) and section in ev and key in ev[section]:
            vals.append(ev[section][key])
        elif isinstance(ev, dict) and key in ev:
            vals.append(ev[key])
    return round(float(np.mean(vals)), 4) if vals else None


def main():
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}
    for p in sorted(RUNS_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        mid = d["model_id"]
        be = d["base_eval"]
        by_n = {}
        for r in d["runs"]:
            by_n.setdefault(r["N"], []).append(r)

        curves = {}
        for N in sorted(by_n.keys()):
            rn = by_n[N]
            curves[str(N)] = {
                "seeds_completed": len(rn),
                "frozen_head": {
                    "rel_acc": round(float(np.mean([x["frozen_head"]["relational_head_acc"] for x in rn])), 4),
                    "abst_acc": round(float(np.mean([x["frozen_head"]["answerability_head_acc"] for x in rn])), 4),
                },
                "answer_only_sft": {
                    "sup_tokens": int(np.mean([x["answer_only_sft"]["telemetry"]["consumed_supervised_tokens"] for x in rn])),
                    "rel": mean_metric(rn, "answer_only_sft", "target_likelihood", "relational"),
                    "cAbst": mean_metric(rn, "answer_only_sft", "target_likelihood", "abst_correct_abstention"),
                    "fAbst": mean_metric(rn, "answer_only_sft", "target_likelihood", "abst_false_abstention"),
                    "cf_infer": mean_metric(rn, "answer_only_sft", "target_likelihood", "cf_infer"),
                    "unseen_rule": mean_metric(rn, "answer_only_sft", "target_likelihood", "unseen_rule"),
                    "raw_em_infer": mean_metric(rn, "answer_only_sft", "target_raw_gen_em", "cf_infer"),
                    "raw_em_rel": mean_metric(rn, "answer_only_sft", "target_raw_gen_em", "relational"),
                    "ret_blimp": mean_metric(rn, "answer_only_sft", "retention", "blimp"),
                    "ret_sci": mean_metric(rn, "answer_only_sft", "retention", "science_arc_sciq"),
                    "ret_copy": mean_metric(rn, "answer_only_sft", "retention", "cf_copy"),
                    "ret_bpb": mean_metric(rn, "answer_only_sft", "retention", "val_8domain_bpb"),
                    "flags": sorted({f for x in rn for f in x["answer_only_sft"].get("flags", [])}),
                },
                "verified_trace_sft": {
                    "sup_tokens": int(np.mean([x["verified_trace_sft"]["telemetry"]["consumed_supervised_tokens"] for x in rn])),
                    "rel": mean_metric(rn, "verified_trace_sft", "target_likelihood", "relational"),
                    "cAbst": mean_metric(rn, "verified_trace_sft", "target_likelihood", "abst_correct_abstention"),
                    "fAbst": mean_metric(rn, "verified_trace_sft", "target_likelihood", "abst_false_abstention"),
                    "cf_infer": mean_metric(rn, "verified_trace_sft", "target_likelihood", "cf_infer"),
                    "unseen_rule": mean_metric(rn, "verified_trace_sft", "target_likelihood", "unseen_rule"),
                    "raw_em_infer": mean_metric(rn, "verified_trace_sft", "target_raw_gen_em", "cf_infer"),
                    "raw_em_rel": mean_metric(rn, "verified_trace_sft", "target_raw_gen_em", "relational"),
                    "ret_blimp": mean_metric(rn, "verified_trace_sft", "retention", "blimp"),
                    "ret_sci": mean_metric(rn, "verified_trace_sft", "retention", "science_arc_sciq"),
                    "ret_copy": mean_metric(rn, "verified_trace_sft", "retention", "cf_copy"),
                    "ret_bpb": mean_metric(rn, "verified_trace_sft", "retention", "val_8domain_bpb"),
                    "flags": sorted({f for x in rn for f in x["verified_trace_sft"].get("flags", [])}),
                },
                "answer_only_tok_matched": {
                    "sup_tokens": int(np.mean([x["answer_only_tok_matched"]["telemetry"]["consumed_supervised_tokens"] for x in rn if x.get("answer_only_tok_matched")])),
                    "rel": mean_metric(rn, "answer_only_tok_matched", "target_likelihood", "relational"),
                    "cAbst": mean_metric(rn, "answer_only_tok_matched", "target_likelihood", "abst_correct_abstention"),
                    "cf_infer": mean_metric(rn, "answer_only_tok_matched", "target_likelihood", "cf_infer"),
                    "unseen_rule": mean_metric(rn, "answer_only_tok_matched", "target_likelihood", "unseen_rule"),
                    "ret_bpb": mean_metric(rn, "answer_only_tok_matched", "retention", "val_8domain_bpb"),
                } if any(x.get("answer_only_tok_matched") for x in rn) else None,
            }
        summary["models"][mid] = {"base_eval": be, "curves": curves}
        print(f"\n=== {mid} ===")
        bt, br = be["target_likelihood"], be["retention"]
        print(f"  BASE | rel={bt['relational']:.2f} cAbst={bt['abst_correct_abstention']:.2f} infer={bt['cf_infer']:.2f} rule={bt['unseen_rule']:.2f} | RET blimp={br['blimp']:.2f} sci={br['science_arc_sciq']:.2f} copy={br['cf_copy']:.2f} bpb={br['val_8domain_bpb']:.3f}")
        for N, c in curves.items():
            ao, vt, fh = c["answer_only_sft"], c["verified_trace_sft"], c["frozen_head"]
            tm = c["answer_only_tok_matched"]
            tm_s = f" | AO_TOKM({tm['sup_tokens']}t: rel={tm['rel']:.2f},inf={tm['cf_infer']:.2f},cAbst={tm['cAbst']:.2f},bpb={tm['ret_bpb']:.3f})" if tm else ""
            print(f"  N={int(N):4d} | FH(rel={fh['rel_acc']:.2f},abst={fh['abst_acc']:.2f}) | AO({ao['sup_tokens']:5d}t: rel={ao['rel']:.2f},cAbst={ao['cAbst']:.2f},inf={ao['cf_infer']:.2f},rule={ao['unseen_rule']:.2f},bpb={ao['ret_bpb']:.3f}) | VT({vt['sup_tokens']:5d}t: rel={vt['rel']:.2f},cAbst={vt['cAbst']:.2f},inf={vt['cf_infer']:.2f},rule={vt['unseen_rule']:.2f},bpb={vt['ret_bpb']:.3f}){tm_s}")

    out_p = PILOT_DIR / "pilot_summary_report.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
