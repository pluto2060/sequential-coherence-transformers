#!/bin/bash
# Auto-restarts train.py from its latest checkpoint if throughput degrades
# below THRESHOLD tok/s for two consecutive log lines (the CUDA/PyTorch
# allocator-degradation pattern observed on Dataset A and B: throughput held
# ~95k tok/s for hours then dropped 5-6x with no external cause, recovered
# instantly on process restart).
#
# Usage: train_watchdog.sh <dataset_id> <log_file_glob_prefix> [data_dir] [tokenizer] [out_dir]
# Example: train_watchdog.sh C logs/train_C_v4
# Example (arrival replication): train_watchdog.sh A logs/train_arrival_A data/v5_arrival /tmp/tm_tokenizer_v5.json checkpoints_arrival
set -u
DATASET_ID="$1"
LOG_PREFIX="$2"
THRESHOLD=40000
DATA_DIR="${3:-data/v4_hybrid}"
TOKENIZER="${4:-/tmp/tm_tokenizer_v4.json}"
OUT_DIR="${5:-checkpoints}"
CKPT_DIR="${OUT_DIR}/dataset_${DATASET_ID}"
TOKEN_BUDGET=500000000

cd /home/desk-1/Project/Neuron/scripts/temporal-manifold

# Grace period before the first check: throughput on step 0 (single-step
# timing, no warmup) is always far below THRESHOLD -- this bit us once
# already (watchdog killed a fresh Dataset C run with zero checkpoints to
# fall back to, at the very first log line). Require MIN_STEP_FOR_CHECK
# steps to have been logged before evaluating throughput at all.
MIN_STEP_FOR_CHECK=1000
# Bound how long we'll wait for a first checkpoint while throughput stays
# degraded (each miss = 60s), before accepting the cost of a from-scratch
# restart rather than waiting hours at degraded speed for the checkpoint.
MAX_NO_CKPT_MISSES=5
no_ckpt_misses=0

# HANG DETECTOR (added after a 2-hour undetected stall: the tok/s-based check
# above only evaluates the LAST LOGGED line -- if training hangs entirely
# between log lines, no new line ever appears for it to see, so the
# throughput check never fires at all). This checks the log file's mtime
# directly: if it hasn't been written to in HANG_TIMEOUT_SECONDS, the process
# is either fully stuck or catastrophically slow either way, restart it.
HANG_TIMEOUT_SECONDS=600

# ESCALATION CAP (added after an 8-consecutive-restart hang loop: the
# restart-fixes-it assumption failed silently 8 times in a row over 1.5h
# because environmental contamination accumulated across restarts, not a
# transient per-run issue. If consecutive hang-restarts exceed this cap,
# STOP retrying and exit loudly instead of blindly retrying forever --
# repeated identical failures are a different failure class than a one-off
# transient slowdown and need a human, not another restart.
MAX_CONSECUTIVE_HANG_RESTARTS=3
consecutive_hang_restarts=0

latest_ckpt_tokens() {
  # step_<N> dirs -> tokens = N * batch_size(32) * seq_len(512)
  ls -d "${CKPT_DIR}"/step_* 2>/dev/null | sed 's/.*step_//' | sort -n | tail -1
}

current_log() {
  ls -t "${LOG_PREFIX}"*.log 2>/dev/null | head -1
}

while true; do
  log="$(current_log)"
  if [ -z "$log" ]; then
    sleep 30
    continue
  fi
  last=$(grep -E "^step=" "$log" 2>/dev/null | tail -1)
  if [ -z "$last" ]; then
    sleep 30
    continue
  fi

  log_mtime=$(stat -c '%Y' "$log" 2>/dev/null || echo 0)
  now=$(date +%s)
  age=$((now - log_mtime))
  if [ "$age" -ge "$HANG_TIMEOUT_SECONDS" ]; then
    consecutive_hang_restarts=$((consecutive_hang_restarts + 1))
    if [ "$consecutive_hang_restarts" -gt "$MAX_CONSECUTIVE_HANG_RESTARTS" ]; then
      echo "[watchdog] ESCALATION: ${consecutive_hang_restarts} consecutive hang-restarts exceeded cap (${MAX_CONSECUTIVE_HANG_RESTARTS}) -- this is NOT a transient issue, STOPPING watchdog. Manual investigation required (see 2026-08-06 hang-loop incident for the diagnostic method: run train.py in foreground/isolation to rule out accumulated environment contamination vs a real code/data bug)."
      exit 1
    fi
    step=$(latest_ckpt_tokens)
    echo "[watchdog] HANG DETECTED (${consecutive_hang_restarts}/${MAX_CONSECUTIVE_HANG_RESTARTS}): log unchanged for ${age}s (>= ${HANG_TIMEOUT_SECONDS}s threshold)"
    pkill -f "train\.py --dataset_id ${DATASET_ID}"
    sleep 3
    new_log="${LOG_PREFIX}_watchdog_hang_$(date +%s).log"
    if [ -n "$step" ]; then
      resume_tokens=$((step * 32 * 512))
      echo "[watchdog] restarting from checkpoint step_${step} (${resume_tokens} tokens)"
      nohup python3 -u train.py --dataset_id "$DATASET_ID" --data_dir "$DATA_DIR" \
        --tokenizer "$TOKENIZER" --out_dir "$OUT_DIR" --token_budget "$TOKEN_BUDGET" \
        --log_every 500 --resume_from "${CKPT_DIR}/step_${step}" --resume_tokens "$resume_tokens" \
        > "$new_log" 2>&1 &
    else
      echo "[watchdog] no checkpoint available, restarting from scratch"
      nohup python3 -u train.py --dataset_id "$DATASET_ID" --data_dir "$DATA_DIR" \
        --tokenizer "$TOKENIZER" --out_dir "$OUT_DIR" --token_budget "$TOKEN_BUDGET" \
        --log_every 500 > "$new_log" 2>&1 &
    fi
    echo "[watchdog] restarted PID $! after hang, log=${new_log}"
    no_ckpt_misses=0
    sleep 120
    continue
  fi

  cur_step=$(echo "$last" | grep -oP 'step=\K[0-9]+')
  if [ -z "$cur_step" ] || [ "$cur_step" -lt "$MIN_STEP_FOR_CHECK" ]; then
    sleep 30
    continue
  fi
  # Reached MIN_STEP_FOR_CHECK worth of real progress since the last hang
  # restart (or no hang occurred) -- the run is healthy again, reset the
  # escalation counter so a later isolated hang doesn't inherit past strikes.
  consecutive_hang_restarts=0
  tok_s=$(echo "$last" | grep -oP 'tok/s=\K[0-9,]+' | tr -d ',')
  if [ -n "$tok_s" ] && [ "$tok_s" -lt "$THRESHOLD" ]; then
    step=$(latest_ckpt_tokens)
    if [ -z "$step" ]; then
      no_ckpt_misses=$((no_ckpt_misses + 1))
      if [ "$no_ckpt_misses" -ge "$MAX_NO_CKPT_MISSES" ]; then
        echo "[watchdog] degraded throughput (${tok_s} tok/s) persisted ${no_ckpt_misses} checks with no checkpoint -- restarting FROM SCRATCH (losing pre-checkpoint progress is cheaper than waiting hours at degraded speed)"
        pkill -f "train\.py --dataset_id ${DATASET_ID}"
        sleep 3
        new_log="${LOG_PREFIX}_watchdog_scratch_$(date +%s).log"
        nohup python3 -u train.py --dataset_id "$DATASET_ID" --data_dir "$DATA_DIR" \
          --tokenizer "$TOKENIZER" --out_dir "$OUT_DIR" --token_budget "$TOKEN_BUDGET" \
          --log_every 500 > "$new_log" 2>&1 &
        echo "[watchdog] restarted PID $! from scratch, log=${new_log}"
        no_ckpt_misses=0
        sleep 120
        continue
      fi
      echo "[watchdog] degraded throughput (${tok_s} tok/s) but no checkpoint exists yet -- miss ${no_ckpt_misses}/${MAX_NO_CKPT_MISSES}, waiting"
      sleep 60
      continue
    fi
    no_ckpt_misses=0
    echo "[watchdog] degraded throughput detected: ${tok_s} tok/s < ${THRESHOLD}, restarting from checkpoint step_${step}"
    pkill -f "train\.py --dataset_id ${DATASET_ID}"
    sleep 3
    resume_tokens=$((step * 32 * 512))
    new_log="${LOG_PREFIX}_watchdog_$(date +%s).log"
    nohup python3 -u train.py --dataset_id "$DATASET_ID" --data_dir "$DATA_DIR" \
      --tokenizer "$TOKENIZER" --out_dir "$OUT_DIR" --token_budget "$TOKEN_BUDGET" \
      --log_every 500 --resume_from "${CKPT_DIR}/step_${step}" --resume_tokens "$resume_tokens" \
      > "$new_log" 2>&1 &
    echo "[watchdog] restarted PID $! resumed from step_${step} (${resume_tokens} tokens), log=${new_log}"
    sleep 120  # give the fresh process time to stabilize before re-checking
  fi
  sleep 60
done
