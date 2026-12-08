#!/bin/bash
# Production watcher for PaperBench (#714): one line per actionable event. Every stage flushes per line.
B=/data/aai/tbench/synth/20261204-deepseek-v41-flash-1017-paperbench-prod
P=/data/aai/paperbench-synth/prod
CTL_S1=${CTL_S1:-18066232}; CTL_S2=${CTL_S2:-18066241}; PRODUCER=${PRODUCER:-none}
F='smoke|sustained|fail|error|traceback|abort|stall|held|interrupt|failover|moved|complete|finaliz|timed out'
tail -n0 -F $B-s1/ops/status.log 2>/dev/null | grep -E --line-buffered -i "$F" | grep -v --line-buffered -e "fill filled" -e "Moved " | sed -u 's/^/s1 /' &
tail -n0 -F $B-s2/ops/status.log 2>/dev/null | grep -E --line-buffered -i "$F" | grep -v --line-buffered -e "fill filled" -e "Moved " | sed -u 's/^/s2 /' &
tail -n0 -F $P/produce.log 2>/dev/null | grep -E --line-buffered -i "published|ended|error|traceback|rc=|exhausted" | sed -u 's/^/producer /' &
declare -A last wait_n moved hb_n gone_n
producer_reported=0
for s in s1 s2; do last[$s]=$(grep -c "train finished" $B-$s/ops/status.log 2>/dev/null); moved[$s]=$(grep -c "Moved " $B-$s/ops/status.log 2>/dev/null); done   # no re-announce on re-arm
while true; do
  for s in s1 s2; do
    n=$(grep -c "train finished" $B-$s/ops/status.log 2>/dev/null)
    [ $((n / 100)) -gt $(( ${last[$s]:-0} / 100 )) ] && echo "PROGRESS $s finished=$n"
    last[$s]=$n
    m=$(grep -c "Moved " $B-$s/ops/status.log 2>/dev/null)   # failovers: one summary line a minute, not one per attempt
    [ "$m" != "${moved[$s]}" ] && echo "FAILOVER $s moved=$m (+$((m - ${moved[$s]:-0}))) $(grep "Moved " $B-$s/ops/status.log | awk '{print $5"->"$7}' | sort | uniq -c | tr -s ' \n' ' ')"
    moved[$s]=$m
  done
  for pair in "s1 $CTL_S1" "s2 $CTL_S2"; do
    set -- $pair
    grep -q "Campaign complete" $B-$1/ops/status.log 2>/dev/null && continue
    # Health = the controller heartbeat (progress.json); condor_q only counts when the query itself succeeds
    # (a wedged schedd returns nothing, which is not a dead controller).
    age=$(python3 -I -c "import json,time;print(int(time.time()-json.load(open('$B-$1/ops/progress.json'))['heartbeat_at']))" 2>/dev/null)
    if [ "${age:-0}" -gt 600 ]; then hb_n[$1]=$(( ${hb_n[$1]:-0} + 1 )); else hb_n[$1]=0; fi
    [ "${hb_n[$1]}" = 1 ] && echo "HEALTH $1 controller heartbeat ${age}s old"
    q=$(condor_q $2 -af JobStatus 2>&1); rc=$?
    if [ $rc = 0 ] && ! echo "$q" | grep -qiE "fail|error"; then
      if [ -z "$q" ] || [ "$q" = 5 ]; then gone_n[$1]=$(( ${gone_n[$1]:-0} + 1 )); else gone_n[$1]=0; fi
      [ "${gone_n[$1]}" = 2 ] && echo "HEALTH $1 controller $2 state='${q:-gone}' before completion"
    fi
  done
  if [ "$PRODUCER" != none ] && [ $producer_reported = 0 ] && ! kill -0 $PRODUCER 2>/dev/null; then
    echo "PRODUCER EXITED: $(tail -1 $P/produce.log | cut -c1-200)"; producer_reported=1
  fi
  for name in $(python3 -I -c "import json;print(' '.join(json.load(open('/data/aai/tbench/tasksynth/ds-pool.json'))['names']))" 2>/dev/null); do
    u=$(python3 -I -c "import json;print(json.load(open('/data/aai/tbench/tasksynth/serving/$name/endpoints.json'))['urls'][0])" 2>/dev/null)
    w=$(curl -s -m 10 "${u%/v1}/metrics" | awk '/^vllm:num_requests_waiting/{s+=$2} END{print s+0}')
    # ds (12-04): act only when waiting >= 50 for 5+ min; short queues during authoring bursts are fine.
    if [ "${w:-0}" -ge 50 ]; then wait_n[$name]=$(( ${wait_n[$name]:-0} + 1 )); else
      [ "${wait_n[$name]:-0}" -ge 5 ] && echo "QUEUE $name cleared after ${wait_n[$name]} min"; wait_n[$name]=0; fi
    [ "${wait_n[$name]:-0}" = 5 ] && echo "QUEUE $name waiting=$w (>=50) for 5+ min (tell ds)"
  done
  sleep 60
done
