#!/usr/bin/env bash
# Section 7: Reproducible DigitalOcean CUDA Pretraining Bootstrap & Capped Throughput Calibration
#
# AUTHORIZATION GUARDRAIL:
#   This script does NOT provision DigitalOcean droplets or spend credits on its own.
#   Only run on an explicitly authorized GPU droplet after HomeBase/Bridge sign-off.
#   Remember: DigitalOcean GPU droplets KEEP BILLING WHEN POWERED OFF — DESTROY immediately after syncing checkpoints!
set -euo pipefail

MAX_MINUTES="${MAX_MINUTES:-15}"
MODEL_PRESET="${MODEL_PRESET:-10m}"
OPTIMIZER="${OPTIMIZER:-adamw}"
MAX_TOKENS="${MAX_TOKENS:-2000000}"   # Capped 2M-token throughput calibration
RUN_ID="${RUN_ID:-DO-CALIB-001}"

echo "=== Tensor World Lab: DigitalOcean CUDA Calibration ==="
echo "Model: ${MODEL_PRESET} | Optimizer: ${OPTIMIZER} | Max tokens: ${MAX_TOKENS} | Hard timeout: ${MAX_MINUTES}m"

nvidia-smi || { echo "ERROR: No CUDA GPU detected."; exit 1; }

python3 -m venv .venv_do
source .venv_do/bin/activate
pip install --upgrade pip
pip install -e .

# Hard wall-clock killswitch via timeout
timeout "${MAX_MINUTES}m" python3 -c "
from pathlib import Path
import numpy as np
from twlab.pretrain.model import PRESET_CONFIGS
from twlab.pretrain.trainer import PretrainRunConfig, run_pretrain

cfg = PRESET_CONFIGS['${MODEL_PRESET}']
# Synthetic calibration token stream (zero TB downloads) for exact GPU throughput measurement
rng = np.random.default_rng(42)
tr = rng.integers(0, cfg.vocab_size, size=500_000, dtype=np.int32)
va = rng.integers(0, cfg.vocab_size, size=50_000, dtype=np.int32)
rcfg = PretrainRunConfig(
    run_id='${RUN_ID}',
    model_preset='${MODEL_PRESET}',
    optimizer='${OPTIMIZER}',
    device='cuda',
    batch_size=32,
    seq_len=cfg.max_seq_len,
    max_tokens=${MAX_TOKENS},
    eval_interval_steps=20,
    checkpoint_milestones=[1_000_000, 2_000_000],
)
manifest = run_pretrain(cfg, rcfg, tr, va, Path('runs/${RUN_ID}'), resume=False)
print('CALIBRATION COMPLETE:', manifest['avg_tokens_per_sec'], 'tok/s in', manifest['wall_seconds'], 's')
"

echo "=== Reminder: Sync runs/${RUN_ID}/ and DESTROY this droplet immediately to stop billing! ==="
