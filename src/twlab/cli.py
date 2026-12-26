"""Standardized CLI (`twlab`) for Tensor World Lab experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from twlab.benchmarks.run_all import run_all_local_batches
from twlab.core.config import ExperimentConfig, detect_device, set_global_seed
from twlab.core.metrics import EightAxisScorecard
from twlab.core.runner import RunArtifact, build_run_artifact
from twlab.data.graph_reasoning import (
    generate_reachability_dataset,
    load_dataset,
    save_dataset,
)
from twlab.eval.grader import evaluate_predictor
from twlab.models.recurrent_gnn import RecurrentGraphReasoner, train_recurrent_reasoner
from twlab.models.tensor_logic import BooleanTensorLogicEngine


def _filter_split(dataset: dict[str, Any], split: str) -> list[dict[str, Any]]:
    return [ex for ex in dataset["examples"] if ex["split"] == split]


def cmd_data_generate(args: argparse.Namespace) -> int:
    ds = generate_reachability_dataset(
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test_id=args.n_test_id,
        n_ood=args.n_ood,
    )
    out = save_dataset(ds, Path(args.output))
    print(
        json.dumps(
            {
                "status": "generated",
                "dataset_version": ds["dataset_version"],
                "path": str(out),
                "splits": ds["splits"],
            },
            indent=2,
        )
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    dataset = load_dataset(Path(args.dataset))
    examples = _filter_split(dataset, args.split)
    if not examples:
        print(f"No examples found for split '{args.split}'", file=sys.stderr)
        return 1

    if args.model == "tensor-logic":
        engine = BooleanTensorLogicEngine(allow_zero_hop=True)
        res = evaluate_predictor(examples, engine.predict_reachability_prob, args.split)
    else:
        print(f"Unsupported standalone eval model: {args.model}", file=sys.stderr)
        return 1

    print(json.dumps(res.to_dict(), indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    set_global_seed(args.seed)
    device = detect_device(args.device)
    dataset = load_dataset(Path(args.dataset))
    train_ex = _filter_split(dataset, "train")
    val_ex = _filter_split(dataset, "val")
    test_id_ex = _filter_split(dataset, "test-id")
    ood_ex = _filter_split(dataset, "unseen-structures")

    if args.model != "recurrent-gnn":
        print(f"Unsupported trainable model: {args.model}", file=sys.stderr)
        return 1

    model, summary = train_recurrent_reasoner(
        train_ex,
        val_ex,
        hidden_dim=args.hidden_dim,
        num_steps=args.steps,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
    )

    def pred_fn(n: int, edges: list[list[int]], s: int, t: int) -> float:
        return model.predict_prob(n, edges, s, t, device=device)

    id_eval = evaluate_predictor(test_id_ex, pred_fn, "test-id")
    ood_eval = evaluate_predictor(ood_ex, pred_fn, "unseen-structures")

    scorecard = EightAxisScorecard(
        intelligence_id_acc=id_eval.accuracy,
        intelligence_id_ci95=id_eval.ci95,
        generalization_ood_acc=ood_eval.accuracy,
        generalization_ood_ci95=ood_eval.ci95,
        learning_efficiency_samples=len(train_ex),
        compute_train_seconds=round(summary.train_seconds, 4),
        compute_infer_ms_per_example=round(ood_eval.infer_ms_per_example, 4),
        memory_param_count=summary.parameter_count,
        memory_bytes=summary.parameter_count * 4,
        reliability_ece=round(ood_eval.ece, 4),
        reliability_exact_match_rate=round(ood_eval.accuracy, 4),
    )

    cfg = ExperimentConfig(
        run_id=args.run_id,
        experiment_id=args.experiment_id,
        mode=args.mode,
        task=dataset["task"],
        model_name=args.model,
        dataset_path=str(args.dataset),
        seed=args.seed,
        device=device,
        hyperparams={
            "hidden_dim": args.hidden_dim,
            "steps": args.steps,
            "epochs": args.epochs,
            "lr": args.lr,
        },
    )

    repro_cmd = (
        f"twlab train --model {args.model} --dataset {args.dataset} "
        f"--epochs {args.epochs} --hidden-dim {args.hidden_dim} "
        f"--steps {args.steps} --lr {args.lr} --seed {args.seed} "
        f"--device {device} --run-id {args.run_id}"
    )

    artifact = build_run_artifact(
        cfg,
        dataset_version=dataset["dataset_version"],
        model_parameters=summary.parameter_count,
        training_cost={
            "train_seconds": round(summary.train_seconds, 4),
            "epochs": summary.epochs,
            "final_train_loss": round(summary.final_train_loss, 5),
            "best_val_acc": round(summary.best_val_acc, 4),
        },
        inference_cost={
            "test_id_ms_per_example": round(id_eval.infer_ms_per_example, 4),
            "ood_ms_per_example": round(ood_eval.infer_ms_per_example, 4),
        },
        scorecard=scorecard.to_dict(),
        raw_results={
            "test-id": id_eval.to_dict(),
            "unseen-structures": ood_eval.to_dict(),
        },
        failure_examples=ood_eval.failures[:25],
        interpretation=(
            f"RecurrentGraphReasoner ({summary.parameter_count} params, K={args.steps} steps) "
            f"achieved {id_eval.accuracy:.1%} ID accuracy and {ood_eval.accuracy:.1%} OOD accuracy "
            f"on unseen graph structures."
        ),
        limitations=[
            "Fixed message-passing step budget K limits exact reachability on paths longer than K hops.",
            "Single-seed smoke test unless aggregated across multiple seeds.",
        ],
        reproduction_command=repro_cmd,
    )

    runs_dir = Path(args.runs_dir)
    manifest_path = artifact.save(runs_dir)
    torch.save(model.state_dict(), manifest_path.parent / "model.pt")
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "manifest": str(manifest_path),
                "test_id_acc": round(id_eval.accuracy, 4),
                "ood_acc": round(ood_eval.accuracy, 4),
                "parameters": summary.parameter_count,
                "train_seconds": round(summary.train_seconds, 3),
            },
            indent=2,
        )
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    artifact = RunArtifact.load(Path(args.runs_dir), args.run)
    dataset = load_dataset(Path(args.dataset))
    engine = BooleanTensorLogicEngine(allow_zero_hop=True)

    id_base = evaluate_predictor(
        _filter_split(dataset, "test-id"), engine.predict_reachability_prob, "test-id"
    )
    ood_base = evaluate_predictor(
        _filter_split(dataset, "unseen-structures"),
        engine.predict_reachability_prob,
        "unseen-structures",
    )

    comparison = {
        "run_id": args.run,
        "model": artifact.config["model_name"],
        "baseline": args.baseline,
        "test_id": {
            "model_acc": round(artifact.raw_results["test-id"]["accuracy"], 4),
            "baseline_acc": round(id_base.accuracy, 4),
        },
        "unseen_structures": {
            "model_acc": round(artifact.raw_results["unseen-structures"]["accuracy"], 4),
            "baseline_acc": round(ood_base.accuracy, 4),
        },
        "model_params": artifact.model_parameters,
        "baseline_params": 0,
    }
    print(json.dumps(comparison, indent=2))
    return 0


def cmd_failures(args: argparse.Namespace) -> int:
    artifact = RunArtifact.load(Path(args.runs_dir), args.run)
    print(json.dumps(artifact.failure_examples[: args.limit], indent=2))
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    artifact = RunArtifact.load(Path(args.runs_dir), args.run)
    cfg = artifact.config
    hp = cfg["hyperparams"]
    repro_args = argparse.Namespace(
        model=cfg["model_name"],
        dataset=cfg["dataset_path"],
        epochs=hp["epochs"],
        hidden_dim=hp["hidden_dim"],
        steps=hp["steps"],
        lr=hp["lr"],
        seed=cfg["seed"],
        device=cfg["device"],
        run_id=f"{args.run}-repro",
        experiment_id=cfg["experiment_id"],
        mode=cfg["mode"],
        runs_dir=args.runs_dir,
    )
    return cmd_train(repro_args)


def cmd_status(args: argparse.Namespace) -> int:
    status_file = Path(args.status_file)
    if status_file.exists():
        print(status_file.read_text())
        return 0
    print(f"Status file not found: {status_file}", file=sys.stderr)
    return 1


def cmd_run_all(args: argparse.Namespace) -> int:
    summary = run_all_local_batches(runs_dir=Path(args.runs_dir), seed=args.seed)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_ckpt_inspect(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer
    from twlab.pretrain.checkpoint_playground import (
        evaluate_mlx_full_180_suite,
        generate_from_mlx_checkpoint,
        load_mlx_checkpoint,
    )

    model = load_mlx_checkpoint(Path(args.ckpt), preset=args.preset)
    tok = Tokenizer.from_file(args.tokenizer)
    out: dict[str, Any] = {"checkpoint": args.ckpt, "preset": args.preset}
    if args.prompt:
        out["generation"] = generate_from_mlx_checkpoint(model, tok, args.prompt, max_new_tokens=args.max_tokens)
    if args.eval_180:
        out["eval_180"] = evaluate_mlx_full_180_suite(model, tok)
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="twlab", description="Tensor World Lab standardized research CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # twlab data generate
    p_data = sub.add_parser("data", help="Dataset generation and management")
    data_sub = p_data.add_subparsers(dest="data_cmd", required=True)
    p_gen = data_sub.add_parser("generate", help="Generate procedural dataset")
    p_gen.add_argument("--task", default="reachability", choices=["reachability"])
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--n-train", type=int, default=400)
    p_gen.add_argument("--n-val", type=int, default=100)
    p_gen.add_argument("--n-test-id", type=int, default=150)
    p_gen.add_argument("--n-ood", type=int, default=150)
    p_gen.add_argument("--output", default="data/reachability_v1.json")
    p_gen.set_defaults(func=cmd_data_generate)

    # twlab eval
    p_eval = sub.add_parser("eval", help="Evaluate a baseline model")
    p_eval.add_argument("--model", default="tensor-logic")
    p_eval.add_argument("--dataset", required=True)
    p_eval.add_argument("--split", default="unseen-structures")
    p_eval.set_defaults(func=cmd_eval)

    # twlab train
    p_train = sub.add_parser("train", help="Train a neural baseline and write run manifest")
    p_train.add_argument("--model", default="recurrent-gnn")
    p_train.add_argument("--dataset", required=True)
    p_train.add_argument("--epochs", type=int, default=25)
    p_train.add_argument("--hidden-dim", type=int, default=32)
    p_train.add_argument("--steps", type=int, default=4)
    p_train.add_argument("--lr", type=float, default=3e-3)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default="cpu")
    p_train.add_argument("--run-id", default="RUN-001")
    p_train.add_argument("--experiment-id", default="E01")
    p_train.add_argument("--mode", default="exploratory", choices=["exploratory", "confirmatory"])
    p_train.add_argument("--runs-dir", default="runs")
    p_train.set_defaults(func=cmd_train)

    # twlab compare
    p_cmp = sub.add_parser("compare", help="Compare a trained run against an exact baseline")
    p_cmp.add_argument("--run", required=True)
    p_cmp.add_argument("--baseline", default="tensor-logic")
    p_cmp.add_argument("--dataset", required=True)
    p_cmp.add_argument("--runs-dir", default="runs")
    p_cmp.set_defaults(func=cmd_compare)

    # twlab failures
    p_fail = sub.add_parser("failures", help="Inspect failure examples from a run")
    p_fail.add_argument("--run", required=True)
    p_fail.add_argument("--limit", type=int, default=10)
    p_fail.add_argument("--runs-dir", default="runs")
    p_fail.set_defaults(func=cmd_failures)

    # twlab reproduce
    p_repro = sub.add_parser("reproduce", help="Reproduce a prior run from its manifest")
    p_repro.add_argument("--run", required=True)
    p_repro.add_argument("--runs-dir", default="runs")
    p_repro.set_defaults(func=cmd_reproduce)

    # twlab status
    p_status = sub.add_parser("status", help="Show live research status view")
    p_status.add_argument("--status-file", default="registry/status.md")
    p_status.set_defaults(func=cmd_status)

    # twlab run-all
    p_all = sub.add_parser("run-all", help="Run all local Batch 2-4 experiments (E02-E10)")
    p_all.add_argument("--seed", type=int, default=42)
    p_all.add_argument("--runs-dir", default="runs")
    p_all.set_defaults(func=cmd_run_all)

    # twlab ckpt-inspect
    p_ckpt = sub.add_parser("ckpt-inspect", help="Interactive MLX checkpoint playground & 180-task evaluator")
    p_ckpt.add_argument("--ckpt", required=True, help="Path to .safetensors checkpoint")
    p_ckpt.add_argument("--tokenizer", default="runs/pretrain_hf_tok_study/tokenizers/bpe_8192.json")
    p_ckpt.add_argument("--preset", default="10m", choices=["10m", "30m", "125m", "smoke"])
    p_ckpt.add_argument("--prompt", default="", help="Prompt to generate from")
    p_ckpt.add_argument("--max-tokens", type=int, default=40)
    p_ckpt.add_argument("--eval-180", action="store_true", help="Run full 180-task 9-domain evaluation")
    p_ckpt.set_defaults(func=cmd_ckpt_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
