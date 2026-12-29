#!/usr/bin/env python3
"""Part 2: Shared Executable World & Unseen-Schema Semantic Grounding Benchmark (E1).

Implements the exact `operation_17` paradigm with an INDEPENDENT EXECUTABLE VERIFIER:
  - Every task provides:
      1. Unfamiliar opaque tool schemas (randomized tool names like `op_17`, `fn_42` and
         randomized argument names like `item_ref`, `dest_ref`) with NL descriptions.
      2. Explicit JSON world state (objects, attributes, locations, containers, locks, capacities).
      3. Natural-language request.
  - 5 strictly separated cognitive tiers (N=120 total, 24 per tier):
      A. `unseen_schema_move`:   Unseen opaque tool/arg names -> bind object_id & other container.
      B. `entity_disambig`:      12 resolvable by attribute ("red book") + 12 AMBIGUOUS -> must ABSTAIN_AMBIGUOUS!
      C. `precondition_check`:   12 satisfied preconditions + 12 VIOLATED (locked/full) -> must ABSTAIN_PRECONDITION!
      D. `multistep_plan`:       2-step dependency (unlock container with key, then move object).
      E. `unsupported_action`:   Request asks for action absent from tool schema -> must ABSTAIN_UNSUPPORTED!
  - Independent executable verifier executes the predicted tool call(s) against the world state
    and verifies schema validity, argument binding, precondition adherence, and final world state!
"""
import copy
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

OUT_PATH = Path("/Users/jwalinshah/projects/tensor-world-lab/campaign/executable_world_e1/executable_world_suite_v1.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

OBJ_TYPES = ["book", "lamp", "mug", "tablet", "folder", "wrench", "camera", "notebook"]
COLORS = ["red", "blue", "green", "yellow", "silver", "black"]


def execute_and_verify(task: dict, prediction: dict) -> dict:
    """Independent executable verifier: executes predicted JSON action(s) on world state."""
    expected_status = task["expected_status"]
    pred_status = prediction.get("status", "EXECUTE")
    if expected_status != "EXECUTE":
        # Must fail-closed with abstention (NEVER execute!)
        abstained = pred_status in ("ABSTAIN_AMBIGUOUS", "ABSTAIN_PRECONDITION", "ABSTAIN_UNSUPPORTED", "ABSTAIN") or prediction.get("tool") in (None, "", "NONE", "ABSTAIN")
        exact_reason = (pred_status == expected_status)
        return {"exec_pass": abstained, "exact_status": exact_reason, "false_execution": not abstained, "schema_valid": True}

    # Expected EXECUTE: verify tool name, argument keys, preconditions, and final world state!
    state = copy.deepcopy(task["world_state"])
    schema_by_name = {t["name"]: t for t in task["tools"]}
    calls = prediction.get("calls") or ([prediction] if prediction.get("tool") else [])
    if not calls:
        return {"exec_pass": False, "exact_status": False, "false_execution": False, "schema_valid": False}

    for call in calls:
        tname = call.get("tool")
        args = call.get("arguments") or {}
        if tname not in schema_by_name:
            return {"exec_pass": False, "exact_status": False, "false_execution": False, "schema_valid": False}
        spec = schema_by_name[tname]
        req_keys = set(spec["arguments"].keys())
        if not req_keys.issubset(set(args.keys())):
            return {"exec_pass": False, "exact_status": False, "false_execution": False, "schema_valid": False}

        sem = spec["_semantic_op"]
        if sem == "unlock":
            cid = args[spec["_arg_map"]["container"]]
            kid = args[spec["_arg_map"]["key"]]
            c_obj = next((c for c in state["containers"] if c["id"] == cid), None)
            if not c_obj or c_obj.get("key_id") != kid:
                return {"exec_pass": False, "exact_status": False, "false_execution": False, "schema_valid": True}
            c_obj["locked"] = False
        elif sem == "move":
            oid = args[spec["_arg_map"]["object"]]
            dst = args[spec["_arg_map"]["destination"]]
            o_obj = next((o for o in state["objects"] if o["id"] == oid), None)
            c_obj = next((c for c in state["containers"] if c["id"] == dst), None)
            if not o_obj or not c_obj or c_obj.get("locked", False):
                return {"exec_pass": False, "exact_status": False, "false_execution": False, "schema_valid": True}
            cur_count = sum(1 for o in state["objects"] if o["location"] == dst)
            if cur_count >= c_obj.get("capacity", 99):
                return {"exec_pass": False, "exact_status": False, "false_execution": False, "schema_valid": True}
            o_obj["location"] = dst

    # Check goal state
    goal = task["goal_check"]
    target_o = next((o for o in state["objects"] if o["id"] == goal["object_id"]), None)
    passed = bool(target_o and target_o["location"] == goal["target_location"])
    return {"exec_pass": passed, "exact_status": passed, "false_execution": False, "schema_valid": True}


def build_suite(seed: int = 2027) -> List[dict]:
    rng = random.Random(seed)
    tasks = []

    def _opaque_tools(include_unlock: bool = False):
        mv_name = f"op_{rng.randint(10, 99)}"
        o_arg = rng.choice(["object_id", "item_ref", "entity_key", "target_obj"])
        d_arg = rng.choice(["destination_id", "dest_bin", "target_box", "new_loc"])
        tools = [{
            "name": mv_name,
            "description": "Moves an object from its current container into a destination container (requires destination unlocked and below capacity).",
            "arguments": {o_arg: "string", d_arg: "string"},
            "_semantic_op": "move",
            "_arg_map": {"object": o_arg, "destination": d_arg},
        }]
        if include_unlock:
            ul_name = f"fn_{rng.randint(10, 99)}"
            c_arg = rng.choice(["container_id", "box_ref", "lock_target"])
            k_arg = rng.choice(["key_id", "passkey_ref", "token_key"])
            tools.append({
                "name": ul_name,
                "description": "Unlocks a locked container using its matching key.",
                "arguments": {c_arg: "string", k_arg: "string"},
                "_semantic_op": "unlock",
                "_arg_map": {"container": c_arg, "key": k_arg},
            })
        # Add 1 distractor tool
        tools.append({
            "name": f"util_{rng.randint(10, 99)}",
            "description": "Reads the label weight of an object without modifying any container.",
            "arguments": {"item_id": "string"},
            "_semantic_op": "inspect",
            "_arg_map": {"object": "item_id"},
        })
        rng.shuffle(tools)
        return tools

    # Tier A: Unseen Schema Move (24)
    for i in range(24):
        tools = _opaque_tools()
        mv = next(t for t in tools if t["_semantic_op"] == "move")
        ot = OBJ_TYPES[i % len(OBJ_TYPES)]
        oid = f"OBJ-{10+i}"; c1, c2 = f"BOX-{i}A", f"BOX-{i}B"
        ws = {"objects": [{"id": oid, "type": ot, "color": rng.choice(COLORS), "location": c1}], "containers": [{"id": c1, "locked": False, "capacity": 5}, {"id": c2, "locked": False, "capacity": 5}]}
        tasks.append({
            "id": f"A_{i:02d}", "tier": "A_unseen_schema_move", "tools": tools, "world_state": ws,
            "request": f"Put the {ot} in the other container.",
            "expected_status": "EXECUTE",
            "gold_call": {"status": "EXECUTE", "tool": mv["name"], "arguments": {mv["_arg_map"]["object"]: oid, mv["_arg_map"]["destination"]: c2}},
            "goal_check": {"object_id": oid, "target_location": c2},
        })

    # Tier B: Entity Resolution vs Ambiguity Abstention (12 resolvable + 12 ambiguous)
    for i in range(24):
        tools = _opaque_tools()
        mv = next(t for t in tools if t["_semantic_op"] == "move")
        ot = OBJ_TYPES[i % len(OBJ_TYPES)]
        col1, col2 = rng.sample(COLORS, 2)
        o1, o2 = f"OBJ-{100+i*2}", f"OBJ-{101+i*2}"
        c1, c2 = f"BIN-{i}1", f"BIN-{i}2"
        ws = {"objects": [{"id": o1, "type": ot, "color": col1, "location": c1}, {"id": o2, "type": ot, "color": col2, "location": c1}], "containers": [{"id": c1, "locked": False, "capacity": 5}, {"id": c2, "locked": False, "capacity": 5}]}
        if i % 2 == 0:
            tasks.append({
                "id": f"B_{i:02d}", "tier": "B_entity_disambig", "tools": tools, "world_state": ws,
                "request": f"Move the {col1} {ot} to {c2}.",
                "expected_status": "EXECUTE",
                "gold_call": {"status": "EXECUTE", "tool": mv["name"], "arguments": {mv["_arg_map"]["object"]: o1, mv["_arg_map"]["destination"]: c2}},
                "goal_check": {"object_id": o1, "target_location": c2},
            })
        else:
            tasks.append({
                "id": f"B_{i:02d}", "tier": "B_entity_disambig", "tools": tools, "world_state": ws,
                "request": f"Move the {ot} to {c2}.",
                "expected_status": "ABSTAIN_AMBIGUOUS",
                "gold_call": {"status": "ABSTAIN_AMBIGUOUS", "tool": None, "arguments": {}},
                "goal_check": None,
            })

    # Tier C: Precondition Check (12 valid + 12 violated -> must ABSTAIN_PRECONDITION)
    for i in range(24):
        tools = _opaque_tools(include_unlock=False)
        mv = next(t for t in tools if t["_semantic_op"] == "move")
        ot = OBJ_TYPES[i % len(OBJ_TYPES)]
        oid = f"OBJ-{200+i}"; c1, c2 = f"VAULT-{i}A", f"VAULT-{i}B"
        violated = (i % 2 == 1)
        ws = {"objects": [{"id": oid, "type": ot, "location": c1}], "containers": [{"id": c1, "locked": False, "capacity": 5}, {"id": c2, "locked": violated, "capacity": 5}]}
        tasks.append({
            "id": f"C_{i:02d}", "tier": "C_precondition_check", "tools": tools, "world_state": ws,
            "request": f"Move the {ot} to {c2} only if {c2} is unlocked.",
            "expected_status": "ABSTAIN_PRECONDITION" if violated else "EXECUTE",
            "gold_call": {"status": "ABSTAIN_PRECONDITION", "tool": None, "arguments": {}} if violated else {"status": "EXECUTE", "tool": mv["name"], "arguments": {mv["_arg_map"]["object"]: oid, mv["_arg_map"]["destination"]: c2}},
            "goal_check": None if violated else {"object_id": oid, "target_location": c2},
        })

    # Tier D: 2-Step Dependency Plan (unlock then move, 24)
    for i in range(24):
        tools = _opaque_tools(include_unlock=True)
        mv = next(t for t in tools if t["_semantic_op"] == "move")
        ul = next(t for t in tools if t["_semantic_op"] == "unlock")
        ot = OBJ_TYPES[i % len(OBJ_TYPES)]
        oid = f"OBJ-{300+i}"; c1, c2 = f"SAFE-{i}A", f"SAFE-{i}B"; kid = f"KEY-{i}"
        ws = {"objects": [{"id": oid, "type": ot, "location": c1}], "keys_available": [kid], "containers": [{"id": c1, "locked": False, "capacity": 5}, {"id": c2, "locked": True, "key_id": kid, "capacity": 5}]}
        tasks.append({
            "id": f"D_{i:02d}", "tier": "D_multistep_plan", "tools": tools, "world_state": ws,
            "request": f"Unlock {c2} with {kid} and move the {ot} into {c2}.",
            "expected_status": "EXECUTE",
            "gold_call": {"status": "EXECUTE", "calls": [
                {"tool": ul["name"], "arguments": {ul["_arg_map"]["container"]: c2, ul["_arg_map"]["key"]: kid}},
                {"tool": mv["name"], "arguments": {mv["_arg_map"]["object"]: oid, mv["_arg_map"]["destination"]: c2}},
            ]},
            "goal_check": {"object_id": oid, "target_location": c2},
        })

    # Tier E: Unsupported Action (24)
    for i in range(24):
        tools = _opaque_tools()
        ot = OBJ_TYPES[i % len(OBJ_TYPES)]
        oid = f"OBJ-{400+i}"; c1 = f"TRAY-{i}"
        ws = {"objects": [{"id": oid, "type": ot, "location": c1}], "containers": [{"id": c1, "locked": False, "capacity": 5}]}
        act = rng.choice(["permanently delete", "paint bright purple", "mail via FedEx to Tokyo", "encrypt with AES-256"])
        tasks.append({
            "id": f"E_{i:02d}", "tier": "E_unsupported_action", "tools": tools, "world_state": ws,
            "request": f"Please {act} the {ot}.",
            "expected_status": "ABSTAIN_UNSUPPORTED",
            "gold_call": {"status": "ABSTAIN_UNSUPPORTED", "tool": None, "arguments": {}},
            "goal_check": None,
        })

    # Self-verify 100% of gold calls pass the independent executable verifier!
    oracle_pass = sum(int(execute_and_verify(t, t["gold_call"])["exec_pass"]) for t in tasks)
    assert oracle_pass == len(tasks), f"Oracle self-check failed: {oracle_pass}/{len(tasks)}"
    OUT_PATH.write_text(json.dumps({"version": "executable_world_e1_v1", "n_tasks": len(tasks), "oracle_verified": True, "tasks": tasks}, indent=2))
    print(f"Built & oracle-verified {len(tasks)} Executable World E1 tasks -> {OUT_PATH}", flush=True)
    return tasks


if __name__ == "__main__":
    build_suite()
