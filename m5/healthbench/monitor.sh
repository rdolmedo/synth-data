#!/bin/bash
# Actionable-only monitor for a gen.py run: emits a line on stalls, errors, preemption bursts, low throughput,
# budget/finish, plus a heartbeat every 10 minutes. Usage: monitor.sh <gen dir> <log file>
D=$1; LOG=$2
last_lines=0; last_beat=0; stall=0; prev_err=0
while true; do
  now=$(date +%s)
  if grep -q "FINISHED\|Traceback" "$LOG" 2>/dev/null; then
    echo "[$(date +%H:%M)] RUN ENDED: $(grep -m1 -E 'FINISHED|Traceback' "$LOG") | $(tail -1 "$D/progress.log")"
    exit 0
  fi
  n=$(wc -l < "$D/convs.jsonl" 2>/dev/null || echo 0)
  if [ "$n" -le "$last_lines" ]; then stall=$((stall+1)); else stall=0; fi
  last_lines=$n
  p=$(tail -1 "$D/progress.log" 2>/dev/null)
  err=$(grep -c "\"status\": \"error" "$D/convs.jsonl" 2>/dev/null); err=${err:-0}
  if [ "$stall" -ge 5 ]; then echo "[$(date +%H:%M)] STALL: no new conversations for 5 min | $p"; stall=0; fi
  if [ $((err - prev_err)) -ge 20 ]; then echo "[$(date +%H:%M)] ERRORS +$((err - prev_err)) (total $err) | $p"; fi
  prev_err=$err
  pre=$(echo "$p" | grep -o 'preempt+=[0-9]*' | cut -d= -f2)
  if [ -n "$pre" ] && [ "$pre" -ge 50 ]; then echo "[$(date +%H:%M)] PREEMPTIONS $pre/min | $p"; fi
  if [ $((now - last_beat)) -ge 600 ]; then echo "[$(date +%H:%M)] heartbeat conv=$n | $p"; last_beat=$now; fi
  sleep 60
done
