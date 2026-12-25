# Tensor World Lab — Experimental Methodology & Governance

## 1. Research Experiment Lifecycle

Every experiment follows this strict lifecycle:

```
Question -> Literature Review -> Hypothesis -> Experiment Specification
  -> Baseline -> Implementation -> Local Smoke Test -> Authorized Training
  -> Independent Evaluation -> Failure Analysis -> Reproduction
  -> Finding -> Next Question
```

- **Exploratory vs. Confirmatory:** Exploratory runs (`--mode exploratory`) iterate rapidly on hypotheses and hyperparameters. Confirmatory runs (`--mode confirmatory`) lock configuration, dataset version, seeds, and acceptance criteria *before* execution and report 95% confidence intervals across seeds.
- **Negative Results Are First-Class:** A falsified hypothesis or failed generalization run is recorded in `registry/experiments.yaml` and `registry/status.md` with equal rigor.

## 2. Mandatory Run Manifest Fields

Every run saved by `twlab` (`runs/<run_id>/manifest.json`) records:
1. Full `ExperimentConfig` (run ID, mode, hyperparameters, device)
2. Git commit hash (`code_commit`)
3. Content-addressed `dataset_version` (SHA-256 digest of examples)
4. Random seed(s)
5. Model parameter count and byte footprint
6. Training and inference wall-clock costs
7. Raw per-split results and 95% Wilson confidence intervals
8. Failure examples (up to 25 structured cases)
9. Interpretation and explicit limitations
10. Exact `reproduction_command`

## 3. Eight-Axis Measurement Framework

All 12 workstreams report onto one common scorecard (`src/twlab/core/metrics.py`):

| Axis | Operational Metric |
| ---- | ------------------ |
| **Intelligence** | Held-out in-distribution task accuracy + 95% CI |
| **Generalization** | Out-of-distribution (`unseen-structures`, depth/size shift) accuracy + 95% CI |
| **Learning efficiency** | Training examples required to reach target criterion |
| **Compute efficiency** | Training seconds, inference ms/example, estimated FLOPs |
| **Memory efficiency** | Parameter count, weight bytes, retained facts per byte |
| **Adaptability** | Post-update accuracy / forgetting after new rules or facts |
| **Reliability** | Expected Calibration Error (ECE) and exact-match verification rate |
| **Compositionality** | Performance retention across increasing compositional depth |

## 4. Architecture Neutrality & Isolation Rules

- No architecture (Tensor Logic, BDH, TRM, JEPA, GNN, Transformer, or hybrid) is assumed to be final.
- Agents must **not** silently modify shared interfaces (`src/twlab/core/`), evaluation datasets, or independent graders (`src/twlab/eval/`).
- Concurrent feature implementations use isolated git branches or worktrees.
- Independent reviewers audit mathematical correctness, citation accuracy, and reproducibility before promoting any claim to "Verified" in `registry/status.md`.
