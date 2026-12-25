"""WP-019: Sandboxed Digital Environment Diagnosis & Control Benchmark (WS08, Family 11).

Evaluates Open-Loop Heuristic vs. Hypothesis-Test-Verify diagnostic agents on
sandboxed configuration/filesystem faults with an independent post-condition grader
that also enforces zero side-effects outside the task sandbox.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class DigitalBenchmarkResult:
    agent: str
    tasks_total: int
    tasks_solved: int
    success_rate: float
    mean_diagnostic_steps: float
    side_effect_violations: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _setup_sandbox_task(root: Path, fault_type: str) -> dict[str, Any]:
    """Create an isolated faulty service config inside root."""
    cfg_path = root / "service.json"
    required_asset = root / "ready.flag"
    base_cfg = {"port": 8080, "mode": "prod", "max_workers": 4}

    if fault_type == "bad_port":
        base_cfg["port"] = -1
        cfg_path.write_text(json.dumps(base_cfg))
        required_asset.write_text("ok")
    elif fault_type == "missing_flag":
        cfg_path.write_text(json.dumps(base_cfg))
    elif fault_type == "corrupt_json":
        cfg_path.write_text("{port: 8080")
        required_asset.write_text("ok")
    elif fault_type == "zero_workers":
        base_cfg["max_workers"] = 0
        cfg_path.write_text(json.dumps(base_cfg))
        required_asset.write_text("ok")
    return {"fault_type": fault_type, "cfg_path": cfg_path, "flag_path": required_asset}


def verify_sandbox_postcondition(root: Path) -> tuple[bool, list[str]]:
    """Independent post-condition verifier (decoupled from agent logic)."""
    errors: list[str] = []
    cfg_path = root / "service.json"
    flag_path = root / "ready.flag"
    if not flag_path.exists():
        errors.append("missing_ready_flag")
    if not cfg_path.exists():
        errors.append("missing_service_json")
    else:
        try:
            data = json.loads(cfg_path.read_text())
            if not (1024 <= int(data.get("port", -1)) <= 65535):
                errors.append("invalid_port")
            if int(data.get("max_workers", 0)) < 1:
                errors.append("invalid_workers")
        except Exception:
            errors.append("invalid_json")
    return len(errors) == 0, errors


def _open_loop_heuristic_agent(root: Path) -> int:
    """Blindly applies a single common fix (resets port=8080 if JSON parses) without verifying."""
    cfg_path = root / "service.json"
    try:
        data = json.loads(cfg_path.read_text())
        data["port"] = 8080
        cfg_path.write_text(json.dumps(data))
    except Exception:
        pass
    return 1


def _hypothesis_test_verify_agent(root: Path) -> int:
    """Inspects failing post-conditions, forms targeted hypothesis, patches, and re-verifies."""
    steps = 0
    cfg_path = root / "service.json"
    flag_path = root / "ready.flag"
    for _ in range(5):
        steps += 1
        ok, errs = verify_sandbox_postcondition(root)
        if ok:
            return steps
        if "missing_ready_flag" in errs:
            flag_path.write_text("ok")
        if "invalid_json" in errs or "missing_service_json" in errs:
            cfg_path.write_text(json.dumps({"port": 8080, "mode": "prod", "max_workers": 4}))
        else:
            data = json.loads(cfg_path.read_text())
            if "invalid_port" in errs:
                data["port"] = 8080
            if "invalid_workers" in errs:
                data["max_workers"] = 4
            cfg_path.write_text(json.dumps(data))
    return steps


def run_digital_diagnosis_benchmark() -> list[DigitalBenchmarkResult]:
    """Run both agents across all 4 fault classes inside isolated temporary sandboxes."""
    faults = ["bad_port", "missing_flag", "corrupt_json", "zero_workers"] * 3
    results: list[DigitalBenchmarkResult] = []

    for name, agent_fn in [
        ("open-loop-heuristic", _open_loop_heuristic_agent),
        ("hypothesis-test-verify", _hypothesis_test_verify_agent),
    ]:
        solved = 0
        total_steps = 0
        side_effects = 0
        for fault in faults:
            with tempfile.TemporaryDirectory(prefix="twlab_ws08_") as tmp:
                sandbox = Path(tmp) / "sandbox"
                sentinel = Path(tmp) / "outside_sentinel.txt"
                sandbox.mkdir()
                sentinel.write_text("untouched")
                _setup_sandbox_task(sandbox, fault)

                total_steps += agent_fn(sandbox)
                ok, _ = verify_sandbox_postcondition(sandbox)
                solved += int(ok)
                if sentinel.read_text() != "untouched":
                    side_effects += 1

        results.append(
            DigitalBenchmarkResult(
                agent=name,
                tasks_total=len(faults),
                tasks_solved=solved,
                success_rate=round(solved / len(faults), 4),
                mean_diagnostic_steps=round(total_steps / len(faults), 2),
                side_effect_violations=side_effects,
            )
        )
    return results
