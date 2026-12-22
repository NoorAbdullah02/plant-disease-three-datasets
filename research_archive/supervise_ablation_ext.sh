#!/bin/bash
# Runs the joint best-effort experiment when the GPU is free, and keeps it running.
#  - needs the whole GPU (ConvNeXt-Small at 288 px)
#  - restarts after a crash; finished seeds are cached as checkpoints and skipped
#  - halves the batch size after an out-of-memory error (24 -> 16 -> 12 -> 8 -> 6)
PY=/home/ice/miniforge3/envs/ml/bin/python3
DIR=/Research/Plant
OUTDIR=$DIR/results_field
LOG=$OUTDIR/run_ablation_ext.log
SUP=$OUTDIR/supervisor_ablation_ext.log
NEED_MB=9000
BATCH=${ABL_BATCH:-64}
EXPECTED=36           # 30 ConvNeXt-T ablations + 6 long-schedule runs
mkdir -p "$OUTDIR"
say() { echo "$(date '+%F %T') $*" >> "$SUP"; }
n_runs() { wc -l < "$OUTDIR/runs_ablation_ext.jsonl" 2>/dev/null || echo 0; }

wait_for_gpu() {
  local ok=0 free
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$free" -ge "$NEED_MB" ]; then ok=$((ok + 1)); else ok=0; fi
    echo "$(date '+%F %T') free=${free}MiB streak=${ok} runs=$(n_runs)" >> "$OUTDIR/wait_ablation_ext.log"
    if [ "$ok" -ge 2 ]; then say "GPU free (${free} MiB)"; return; fi
    sleep 60
  done
}

say "supervisor started (pid $$), batch $BATCH"
for attempt in $(seq 1 30); do
  if [ "$(n_runs)" -ge "$EXPECTED" ]; then say "all runs present"; exit 0; fi
  wait_for_gpu
  before=$(n_runs)
  say "attempt $attempt with batch $BATCH (runs so far: $before)"
  cd "$DIR" && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ABL_BATCH=$BATCH \
      $PY experiment_ablation_ext.py >> "$LOG" 2>&1
  code=$?
  after=$(n_runs)
  say "attempt $attempt exit=$code, runs now $after"
  [ "$after" -ge "$EXPECTED" ] && { say "finished"; exit 0; }
  if [ "$code" -eq 0 ]; then say "exited cleanly but incomplete, retrying"; sleep 60; continue; fi
  if tail -40 "$LOG" | grep -qi "out of memory"; then
    if [ "$BATCH" -gt 6 ]; then
      BATCH=$(( BATCH * 2 / 3 ))
      [ "$BATCH" -lt 6 ] && BATCH=6
      say "OOM -> retrying with batch $BATCH"
    else
      say "OOM at batch 6, waiting 10 min for more memory"; sleep 600
    fi
  else
    say "non-OOM failure, retrying in 2 min"; sleep 120
  fi
done
say "giving up after 30 attempts"
exit 1
