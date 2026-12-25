"""Reproducible experiment artifact writer and manifest loader."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from twlab.core.config import ExperimentConfig, get_git_commit, get_hardware_profile


@dataclass
class RunArtifact:
    """Complete record produced by every completed experiment (Section D)."""

    config: dict[str, Any]
    code_commit: str
    dataset_version: str
    hardware: dict[str, Any]
    model_parameters: int
    training_cost: dict[str, Any]
    inference_cost: dict[str, Any]
    scorecard: dict[str, Any]
    raw_results: dict[str, Any]
    failure_examples: list[dict[str, Any]] = field(default_factory=list)
    interpretation: str = ""
    limitations: list[str] = field(default_factory=list)
    reproduction_command: str = ""

    def save(self, runs_dir: Path) -> Path:
        run_dir = runs_dir / self.config["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(json.dumps(asdict(self), indent=2) + "\n")
        return manifest_path

    @classmethod
    def load(cls, runs_dir: Path, run_id: str) -> "RunArtifact":
        manifest_path = runs_dir / run_id / "manifest.json"
        data = json.loads(manifest_path.read_text())
        return cls(**data)


def build_run_artifact(
    config: ExperimentConfig,
    *,
    dataset_version: str,
    model_parameters: int,
    training_cost: dict[str, Any],
    inference_cost: dict[str, Any],
    scorecard: dict[str, Any],
    raw_results: dict[str, Any],
    failure_examples: list[dict[str, Any]],
    interpretation: str,
    limitations: list[str],
    reproduction_command: str,
    repo_root: Path | None = None,
) -> RunArtifact:
    return RunArtifact(
        config=config.to_dict(),
        code_commit=get_git_commit(repo_root),
        dataset_version=dataset_version,
        hardware=get_hardware_profile(),
        model_parameters=model_parameters,
        training_cost=training_cost,
        inference_cost=inference_cost,
        scorecard=scorecard,
        raw_results=raw_results,
        failure_examples=failure_examples,
        interpretation=interpretation,
        limitations=limitations,
        reproduction_command=reproduction_command,
    )
