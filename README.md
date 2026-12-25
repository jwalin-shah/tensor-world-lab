# Tensor World Lab (`twlab`)

> **A continuous, multi-workstream research laboratory built to produce defensible scientific findings while deepening personal mastery of machine learning and mathematical reasoning.**

## Purpose

Tensor World Lab organizes research across **12 parallel workstreams** (`WS01`–`WS12`), uniting three concurrent tracks in one repository and experimental methodology:

1. **Research:** Literature audits, source verification, open-source inspections, and falsifiable hypotheses.
2. **Engineering:** Standardized datasets, exact and neural baselines, independent graders, and reproducible runs.
3. **Education:** Derivations, worked examples, skeleton exercises, and independent comprehension tests aligned with every major implementation.

## Quickstart

```bash
# Install in editable mode (uses system/venv python with numpy, torch, networkx, pydantic)
pip install -e . --no-build-isolation --no-deps

# Generate a procedural graph reachability dataset (in-distribution + unseen-structures OOD)
twlab data generate --task reachability --seed 42 --output data/reachability_v1.json

# Run exact Tensor Logic baseline
twlab eval --model tensor-logic --dataset data/reachability_v1.json --split unseen-structures

# Train a minimal recurrent graph neural baseline (local CPU/MPS smoke test)
twlab train --model recurrent-gnn --dataset data/reachability_v1.json --epochs 40 --seed 42 --run-id RUN-001

# Compare neural baseline against exact Tensor Logic across splits
twlab compare --run RUN-001 --baseline tensor-logic --dataset data/reachability_v1.json

# Inspect failure cases from a run
twlab failures --run RUN-001 --limit 5

# Reproduce an earlier run deterministically from its manifest
twlab reproduce --run RUN-001

# View live research status
twlab status
```

## Repository Layout

- `registry/` — Machine-readable registries (`workstreams.yaml`, `work_packages.yaml`, `sources.yaml`, `experiments.yaml`) and live `status.md`.
- `workstreams/` — Detailed specifications for `WS01` through `WS12`.
- `docs/` — Methodology, existing code audit (`~/projects/tensor-logic`), benchmark specifications, compute/GPU readiness proposal, and NotebookLM source manifest.
- `src/twlab/` — Standardized CLI, reproducible runner, datasets, exact & neural models, and independent graders.
- `education/` — Curriculum modules (`modules/`), student skeletons (`exercises/`), separate reference implementations (`reference/`), and independent comprehension tests (`tests/`).
- `experiments/` — Versioned confirmatory & exploratory experiment configs.
- `tests/` — Automated unit, verification, and reproducibility tests.

## Core Principles

- **Architecture Neutrality:** Tensor Logic, BDH, TRM, JEPA, GNNs, recurrent nets, and hybrid systems are evaluated as competing or complementary mechanisms under one 8-axis measurement framework.
- **Investigate Before Implementing:** Audit primary papers and open-source repos before writing custom code.
- **Independent Grading:** Verifiers never share inference code with models.
- **No Unauthorized Cloud Spend:** All local smoke tests run on CPU/MPS; cloud GPU workloads require explicit authorization.
