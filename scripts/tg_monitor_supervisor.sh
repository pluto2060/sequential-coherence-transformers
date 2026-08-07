#!/bin/bash
# Supervises tg_progress_monitor.sh: if it dies for ANY reason (session
# disconnect killed it, as happened 2026-08-05 and again 2026-08-06), this
# notices within 2 minutes and relaunches it -- so a single dead process no
# longer means silent notification failure until a human notices and asks.
set -u
cd /home/desk-1/Project/Neuron/scripts/temporal-manifold

while true; do
  if ! pgrep -f "tg_progress_monitor.sh" > /dev/null; then
    ts=$(date +%s)
    nohup ./tg_progress_monitor.sh > "logs/tg_monitor_supervised_${ts}.log" 2>&1 &
    echo "$(date): relaunched tg_progress_monitor.sh (PID $!)" >> logs/tg_monitor_supervisor.log
  fi
  sleep 120
done
