#!/bin/bash
# Wait for the first CPU queue to finish, then run the updated queue (retries failed jobs, adds the probe watcher).
until grep -q "queue empty" /mnt/scratch/cpu_lab/queue.log; do sleep 60; done
exec /mnt/nvme/memorydecide/campaign/cpu_lab/queue_next.sh
