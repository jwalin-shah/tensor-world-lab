#!/bin/bash
# CPU lab queue: runs jobs one after another on cores 12-23 at low priority (GPU feeders keep priority).
# Usage: queue.sh  (skips jobs whose result.json exists). Log: /mnt/scratch/cpu_lab/queue.log
export PATH=$PATH:/root/.local/bin OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
CODE=/mnt/nvme/memorydecide/campaign/cpu_lab
OUT=/mnt/scratch/cpu_lab
mkdir -p $OUT
for job in overlap name_leak classifiers enc_dec probe; do
  [ -f $OUT/$job/result.json ] && { echo "$(date -u +%T) skip $job" >> $OUT/queue.log; continue; }
  echo "$(date -u +%T) start $job" >> $OUT/queue.log
  mkdir -p $OUT/$job
  s=$(date +%s)
  nice -n 15 taskset -c 12-23 uv run --no-project --with torch --with numpy --with scikit-learn --with "tokenizers<1" \
    python3 $CODE/$job.py $OUT/$job > $OUT/$job/log.txt 2>&1
  echo "$(date -u +%T) end $job rc=$? $(( ($(date +%s)-s)/60 )) min" >> $OUT/queue.log
done
echo "$(date -u +%T) queue empty" >> $OUT/queue.log
