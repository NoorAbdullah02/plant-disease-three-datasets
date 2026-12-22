#!/bin/bash
# Runs the field fine-tuning experiment as soon as there is room on the GPU, and keeps it running.
#
#  full mode  : >= 9000 MiB free for 3 minutes  -> both models, batch 64, no memory cap
#  shared mode: >= 3000 MiB free for 5 minutes  -> ResNet-18 only, batch 16, our process capped to
#               (free - 1000 MiB) so another job on the GPU keeps its memory.
#               ConvNeXt-T does not fit in shared mode, so it waits for full mode.
#  restarts after a crash; the experiment skips runs already in runs_bracol.jsonl
#  halves the batch size after an out-of-memory error (down to 8)
PY=/home/ice/miniforge3/envs/ml/bin/python3
DIR=/Research/Plant
OUTDIR=$DIR/results_field
LOG=$OUTDIR/run_bracol.log
SUP=$OUTDIR/supervisor_bracol.log
FULL_MB=9000
SHARED_MB=3000
TOTAL_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
EXPECTED=48            # 2 settings x 2 models x 4 fractions x 3 seeds
mkdir -p "$OUTDIR"
say() { echo "$(date '+%F %T') $*" >> "$SUP"; }
n_runs() { wc -l < "$OUTDIR/runs_bracol.jsonl" 2>/dev/null || echo 0; }
n_convnext() { grep -c convnext "$OUTDIR/runs_bracol.jsonl" 2>/dev/null || echo 0; }

MODE=""; BATCH=64; MEMFRAC=0; MODELS="resnet18,convnext_tiny"
wait_for_gpu() {
  local full=0 shared=0 free
  while true; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$free" -ge "$FULL_MB" ]; then full=$((full + 1)); else full=0; fi
    if [ "$free" -ge "$SHARED_MB" ]; then shared=$((shared + 1)); else shared=0; fi
    echo "$(date '+%F %T') free=${free}MiB full=${full} shared=${shared} runs=$(n_runs)" >> "$OUTDIR/wait_bracol.log"
    if [ "$full" -ge 3 ]; then
      MODE=full; BATCH=64; MEMFRAC=0; MODELS="resnet18,convnext_tiny"
      say "GPU free (${free} MiB) -> full mode, both models, batch $BATCH"; return
    fi
    # shared mode only makes sense while ResNet-18 runs are still missing
    if [ "$shared" -ge 5 ] && [ "$(n_runs)" -lt 24 ]; then
      MODE=shared; BATCH=16; MODELS="resnet18"
      MEMFRAC=$(python3 -c "print(round(max(0.1,($free-1000)/$TOTAL_MB),3))")
      say "GPU partly free (${free} MiB) -> shared mode, ResNet-18 only, batch $BATCH, cap $MEMFRAC"; return
    fi
    sleep 60
  done
}

say "supervisor started (pid $$)"
for attempt in $(seq 1 40); do
  if [ "$(n_runs)" -ge "$EXPECTED" ]; then say "all $EXPECTED runs present, nothing left to do"; exit 0; fi
  wait_for_gpu
  before=$(n_runs)
  say "attempt $attempt: mode=$MODE models=$MODELS batch=$BATCH cap=$MEMFRAC (runs so far: $before)"
  cd "$DIR" && FIELD_BATCH=$BATCH FIELD_MEM_FRAC=$MEMFRAC FIELD_MODELS=$MODELS $PY experiment_bracol.py >> "$LOG" 2>&1
  code=$?
  after=$(n_runs)
  say "attempt $attempt exit=$code, runs now $after (+$((after - before)))"
  if [ "$after" -ge "$EXPECTED" ]; then say "all runs complete"; exit 0; fi
  if [ "$code" -eq 0 ]; then
    say "partial pass finished (ResNet-18 done?); waiting for a free GPU for ConvNeXt-T"
    sleep 60
    continue
  fi
  if tail -40 "$LOG" | grep -qi "out of memory"; then
    if [ "$MODE" = shared ] && [ "$BATCH" -gt 8 ]; then
      BATCH=$((BATCH / 2)); say "OOM in shared mode -> smaller batch next time ($BATCH)"
    else
      say "OOM -> waiting for more GPU memory"; sleep 300
    fi
  else
    say "non-OOM failure, retrying in 2 min"; sleep 120
  fi
done
say "giving up after 40 attempts"
exit 1
