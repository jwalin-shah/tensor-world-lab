#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
export HF_HOME=/mnt/scratch/hf_cache
export HF_HUB_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR=/mnt/scratch/inductor_cache
cd /mnt/nvme/tensor-world-lab
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Launching authorized B1-B8 overnight scheduler with transformers>=4.55,<5.0 (8.0h / USD 35.76 hard cap)..."
uv run --python 3.12 --with torch --with "transformers>=4.55,<5.0" --with numpy --with scipy --with huggingface_hub --with protobuf --with sentencepiece \
  python -u campaign/posttrain_h200/overnight_scheduler.py --approved --max-hours 8.0
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] B1-B8 scheduler exited cleanly."
