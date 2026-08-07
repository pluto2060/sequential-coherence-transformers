#!/bin/bash
# Sends T1.4 (Dataset A/B/C pretraining) progress to Telegram every 5 minutes
# until no train.py process for this study remains running.
source /home/desk-1/.claude/env/shared.env

LOG_DIR="/home/desk-1/Project/Neuron/scripts/temporal-manifold/logs"

send() {
  local msg="$1"
  curl -s -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN_CLONE}/sendMessage" \
    -d chat_id="${TELEGRAM_CHAT_ID}" \
    -d text="$msg" > /dev/null
}

current_log() {
  # picks whichever log was most recently written across BOTH the primary
  # A/B/C experiment (train_*_v4*.log) and the Exp5 Arrival replication
  # (train_arrival_*.log) -- the Arrival pattern was missing entirely before,
  # so no notifications could ever fire once T1.4 finished and Exp5 started.
  ls -t "$LOG_DIR"/train_*_v4*.log "$LOG_DIR"/train_arrival_*.log 2>/dev/null | head -1
}

send "[M19 temporal-manifold] T1.4 progress monitor started (5min interval)."

# BUG FIX (found 2026-08-05): the original `while pgrep ...; do` loop exited
# permanently the moment pgrep found zero matches even ONCE (e.g. the brief
# gap between a dataset finishing and the next starting, or during a
# kill+resume cycle) -- this silently killed the monitor after its first
# heartbeat with zero further Telegram messages sent for 13+ hours. Fixed by
# using an unconditional infinite loop with a grace period: only treat
# "no train.py running" as real completion after CONSECUTIVE_MISS_LIMIT
# consecutive misses (15 min), not a single transient gap.
CONSECUTIVE_MISS_LIMIT=3
miss_count=0

while true; do
  sleep 300
  if pgrep -f "train\.py --dataset_id" > /dev/null; then
    miss_count=0
  else
    miss_count=$((miss_count + 1))
    if [ "$miss_count" -ge "$CONSECUTIVE_MISS_LIMIT" ]; then
      break
    fi
    continue
  fi
  log="$(current_log)"
  if [ -z "$log" ]; then
    send "[M19 temporal-manifold] training process running but no log file found yet."
    continue
  fi
  base=$(basename "$log")
  if [[ "$base" == train_arrival_* ]]; then
    dataset_id=$(echo "$base" | sed -n 's/train_arrival_\([A-C]\)_.*/\1/p')
    label="Arrival-${dataset_id:-?} (Exp5)"
  else
    dataset_id=$(echo "$base" | sed -n 's/train_\([A-C]\)_v4.*/\1/p')
    label="Dataset ${dataset_id:-?}"
  fi
  last_line=$(grep -E "^step=" "$log" 2>/dev/null | tail -1)
  send "[M19 temporal-manifold] ${label} progress
${last_line:-(no step logged yet)}"
done

send "[M19 temporal-manifold] T1.4 process ended (no train.py running for ${CONSECUTIVE_MISS_LIMIT} consecutive checks)."
