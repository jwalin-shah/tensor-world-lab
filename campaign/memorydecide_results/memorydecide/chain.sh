#!/bin/bash
# Wait for WINTER q14b, score it, then run MemoryDecide: rung-4 speed smoke, ladder, main grid.
export PATH=$PATH:/root/.local/bin
L=/mnt/scratch/memorydecide/chain.log
log(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
log "waiting for q14b"
until grep -q "done q14b_rfdetrM1280_hituav_fpir_seed1" /mnt/scratch/winter_queue/runner.log && ! pgrep -f rfdetr_fold >/dev/null; do sleep 60; done
log "q14b done; scoring alerts in background"
( cd /mnt/scratch/winter_review_v1/code && ROTATE_VAL=1 uv run --no-project --with numpy --with opencv-python-headless --with pillow python3 -m winter.review.alerts /mnt/scratch/winter_q/q14b_rfdetrM1280_hituav_fpir_seed1 /mnt/scratch/winter_q/q14_rfdetrM1280_hituav_fpir /mnt/scratch/winter_q/q11_rfdetrM1280_e12_hituav > /mnt/scratch/winter_post_q14b_alerts.log 2>&1 ) &
cd /mnt/nvme/memorydecide/campaign
R="uv run --no-project --with torch --with numpy --with tokenizers<1 python md_run.py"
$R --plan smoke --out /mnt/scratch/memorydecide/smoke --concurrency 5 --only r4_dense_s0_t20m,r4_moe_s0_t20m,r4_engram_s0_t20m,r4_moe_engram_s0_t20m,r4_dense_large_s0_t20m >> $L 2>&1
log "smoke4 done"
$R --plan ladder --out /mnt/scratch/memorydecide/ladder --concurrency 6 >> $L 2>&1
log "ladder done"
$R --plan main --out /mnt/scratch/memorydecide/main --concurrency 4 >> $L 2>&1
log "main done"
