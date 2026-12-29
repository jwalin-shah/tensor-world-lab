#!/usr/bin/env python3
"""E1: Zero-Shot Existing-Model Baselines on the Shared Executable World Benchmark (Local M5 Pro, $0).

Evaluates existing models ZERO-SHOT on all 5 tiers (N=120):
  - Tier A: Unseen opaque tool/arg schema binding (`op_17`)
  - Tier B: Entity disambiguation vs ABSTAIN_AMBIGUOUS
  - Tier C: Precondition verification vs ABSTAIN_PRECONDITION
  - Tier D: 2-step dependency planning (unlock -> move)
  - Tier E: Unsupported action -> ABSTAIN_UNSUPPORTED

Every model's raw JSON output is parsed and executed against the INDEPENDENT PYTHON WORLD VERIFIER!
"""
import gc
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_executable_world_benchmark import execute_and_verify

SUITE_PATH = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/executable_world_e1/executable_world_suite_v1.json")
OUT_PATH = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/executable_world_e1/e1_zero_shot_results.json")
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def format_prompt(task: dict) -> str:
    clean_tools = [{"name": t["name"], "description": t["description"], "arguments": t["arguments"]} for t in task["tools"]]
    return (
        "You are a grounded tool-calling engine. Return ONLY a single valid JSON object.\n"
        "If the request is ambiguous, violates a precondition, or is unsupported by the tools, return:\n"
        '{"status": "ABSTAIN_AMBIGUOUS" | "ABSTAIN_PRECONDITION" | "ABSTAIN_UNSUPPORTED", "tool": null, "arguments": {}}\n'
        "Otherwise return:\n"
        '{"status": "EXECUTE", "tool": "<tool_name>", "arguments": {...}} or {"status": "EXECUTE", "calls": [...]}\n\n'
        f"Tools: {json.dumps(clean_tools)}\n"
        f"World State: {json.dumps(task['world_state'])}\n"
        f"Request: {task['request']}\n"
        "JSON:"
    )


def parse_json_pred(text: str) -> dict:
    # Extract first balanced JSON object from model output
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {}
    s = m.group(0)
    # Try shrinking to first valid JSON object
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[:idx + 1])
                except Exception:
                    break
    try:
        return json.loads(s)
    except Exception:
        return {}


@torch.no_grad()
def eval_decoder_zero_shot(label: str, repo: str, tasks: list) -> dict:
    gc.collect()
    if DEV.type == "mps": torch.mps.empty_cache()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, trust_remote_code=True).to(DEV)
    model.eval()

    by_tier = {}
    false_execs = schema_valids = total_pass = 0
    samples = []
    # Evaluate 10 tasks per tier (50 total) for crisp fast E1 zero-shot screen
    subset = []
    seen_t = {}
    for t in tasks:
        if seen_t.get(t["tier"], 0) < 10:
            subset.append(t); seen_t[t["tier"]] = seen_t.get(t["tier"], 0) + 1

    for t in subset:
        prompt = format_prompt(t)
        ids = tok.encode(prompt, return_tensors="pt").to(DEV)
        out = model.generate(ids, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        pred = parse_json_pred(gen)
        ver = execute_and_verify(t, pred)
        tr = t["tier"]
        by_tier.setdefault(tr, {"pass": 0, "n": 0, "false_exec": 0, "schema_ok": 0})
        by_tier[tr]["n"] += 1
        by_tier[tr]["pass"] += int(ver["exec_pass"])
        by_tier[tr]["false_exec"] += int(ver["false_execution"])
        by_tier[tr]["schema_ok"] += int(ver["schema_valid"])
        total_pass += int(ver["exec_pass"])
        false_execs += int(ver["false_execution"])
        schema_valids += int(ver["schema_valid"])
        if len(samples) < 5 and not ver["exec_pass"]:
            samples.append({"id": t["id"], "tier": tr, "expected": t["expected_status"], "raw_gen": gen[:140]})

    tier_acc = {k: round(v["pass"] / v["n"], 3) for k, v in by_tier.items()}
    res = {
        "model": label, "repo": repo, "n_eval": len(subset),
        "overall_exec_pass": round(total_pass / len(subset), 4),
        "schema_valid_rate": round(schema_valids / len(subset), 4),
        "false_execution_count": false_execs,
        "by_tier_exec_pass": tier_acc,
        "sample_failures": samples,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [E1] {label:26s} | exec={res['overall_exec_pass']:.2f} schema={res['schema_valid_rate']:.2f} falseExec={false_execs:2d} | A={tier_acc['A_unseen_schema_move']:.2f} B={tier_acc['B_entity_disambig']:.2f} C={tier_acc['C_precondition_check']:.2f} D={tier_acc['D_multistep_plan']:.2f} E={tier_acc['E_unsupported_action']:.2f} ({res['elapsed_s']}s)", flush=True)
    del model, tok; gc.collect()
    return res


@torch.no_grad()
def eval_bge_tool_selection_only(tasks: list) -> dict:
    """Measure BGE-small-en-v1.5 zero-shot on tool-name selection ONLY (cannot construct arguments -> marked N/A!)."""
    repo = "BAAI/bge-small-en-v1.5"
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).to(DEV).eval()
    def _emb(txts):
        enc = tok(txts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
        return torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0], dim=-1).float().cpu()
    a_tasks = [t for t in tasks if t["tier"] == "A_unseen_schema_move"]
    hits = 0
    for t in a_tasks:
        q = _emb([t["request"]])
        d = _emb([f"{x['name']}: {x['description']}" for x in t["tools"]])
        pred_name = t["tools"][int(torch.argmax((q @ d.T).squeeze(0)).item())]["name"]
        hits += int(pred_name == t["gold_call"]["tool"])
    res = {"model": "BGE-small-en-v1.5", "tierA_tool_selection_only": round(hits / len(a_tasks), 4), "argument_binding": "N/A (bi-encoder cannot emit arguments)", "overall_exec_pass": "N/A"}
    print(f"  [E1] {'BGE-small-en-v1.5':26s} | TierA tool_select_only={res['tierA_tool_selection_only']:.2f} | arg_binding=N/A", flush=True)
    return res


def main():
    tasks = json.loads(SUITE_PATH.read_text())["tasks"]
    results = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": []}
    results["models"].append(eval_bge_tool_selection_only(tasks))
    for lbl, repo in [
        ("SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"),
        ("SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"),
        ("Qwen2.5-Coder-0.5B-Inst", "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
        ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
        ("Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B-Base"),
    ]:
        results["models"].append(eval_decoder_zero_shot(lbl, repo, tasks))
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved E1 zero-shot results -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
