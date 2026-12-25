"""End-to-end local reproducibility tests via CLI and run manifests."""

from __future__ import annotations

from pathlib import Path

from twlab.cli import main
from twlab.core.runner import RunArtifact


def test_cli_train_and_reproduce_are_deterministic(tmp_path: Path):
    ds_path = tmp_path / "reach.json"
    runs_dir = tmp_path / "runs"

    assert (
        main(
            [
                "data",
                "generate",
                "--task",
                "reachability",
                "--seed",
                "123",
                "--n-train",
                "60",
                "--n-val",
                "20",
                "--n-test-id",
                "20",
                "--n-ood",
                "20",
                "--output",
                str(ds_path),
            ]
        )
        == 0
    )

    assert (
        main(
            [
                "train",
                "--model",
                "recurrent-gnn",
                "--dataset",
                str(ds_path),
                "--epochs",
                "6",
                "--hidden-dim",
                "16",
                "--steps",
                "3",
                "--seed",
                "123",
                "--device",
                "cpu",
                "--run-id",
                "RUN-TEST",
                "--runs-dir",
                str(runs_dir),
            ]
        )
        == 0
    )

    assert main(["reproduce", "--run", "RUN-TEST", "--runs-dir", str(runs_dir)]) == 0

    orig = RunArtifact.load(runs_dir, "RUN-TEST")
    repro = RunArtifact.load(runs_dir, "RUN-TEST-repro")

    assert orig.dataset_version == repro.dataset_version
    assert orig.model_parameters == repro.model_parameters
    assert (
        orig.raw_results["test-id"]["accuracy"]
        == repro.raw_results["test-id"]["accuracy"]
    )
    assert (
        orig.raw_results["unseen-structures"]["accuracy"]
        == repro.raw_results["unseen-structures"]["accuracy"]
    )
