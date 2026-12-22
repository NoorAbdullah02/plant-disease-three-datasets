#!/bin/bash
# Waits until the GPU has enough free memory, then runs the field fine-tuning experiment.
NEED_MB=9000
LOG=/Research/Plant/results_field/run.log
mkdir -p /Research/Plant/results_field
ok=0
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -ge "$NEED_MB" ]; then ok=$((ok+1)); else ok=0; fi
  echo "$(date '+%F %T') free=${free}MiB streak=${ok}" >> /Research/Plant/results_field/wait.log
  if [ "$ok" -ge 3 ]; then break; fi      # free for 3 consecutive checks (~3 min)
  sleep 60
done
echo "$(date '+%F %T') GPU free -> starting experiment" >> /Research/Plant/results_field/wait.log
cd /Research/Plant && exec /home/ice/miniforge3/envs/ml/bin/python3 experiment_field_finetune.py >> "$LOG" 2>&1
