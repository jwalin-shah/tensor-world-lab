#!/bin/bash
# After the main grid: 3rd seed, Engram table-size sweep, then rung 5 and 2B-token runs side by side.
export PATH=$PATH:/root/.local/bin
L=/mnt/scratch/memorydecide/chain2.log
log(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
log "waiting for main"
until grep -q "main done" /mnt/scratch/memorydecide/chain.log; do sleep 60; done
cd /mnt/nvme/memorydecide/campaign
R="uv run --no-project --with torch --with numpy --with tokenizers<1 python md_run.py"
O=/mnt/scratch/memorydecide
$R --plan main_s2 --out $O/main --concurrency 5 >> $L 2>&1; log "main_s2 done"
$R --plan table_sweep --out $O/table_sweep --concurrency 4 >> $L 2>&1; log "table_sweep done"
$R --plan rung5 --out $O/rung5 --concurrency 3 >> $L 2>&1 &
$R --plan long --out $O/long --concurrency 2 >> $L 2>&1 &
wait; log "rung5+long done"
