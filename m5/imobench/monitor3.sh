#!/bin/bash
# Production watcher (prints only actionable lines + one progress line per 25 min):
#   EXIT    a gen_traces process ended (DONE or crash: log tail)
#   ERRORS  new 'error' lines in a log
#   WAIT    a server has >300 requests waiting; PREEMPT preemptions grew; STALL no new trace in 30 min
P=/data/aai/imobench-synth/prod
declare -A errs last_n gone
for h in answer proof; do errs[$h]=$(grep -c '^error' $P/logs/$h.log); last_n[$h]=$(wc -l < $P/$h/traces.jsonl); done
pre0=$($P/../code/metrics.sh | sed -n 's/.*preempt=\([0-9]*\).*/\1/p' | paste -sd+ | bc)
t_last=$(date +%s); tick=0; etop=$(grep -c '^error' $P/logs/answer_top.log)
while true; do
  sleep 300; tick=$((tick+1))
  for h in answer proof; do
    if [ -z "${gone[$h]}" ] && ! pgrep -u user -f "tasks imo_$h.tasks" >/dev/null; then
      echo "EXIT $h: $(tail -1 $P/logs/$h.log)"; gone[$h]=1
    fi
    e=$(grep -c '^error' $P/logs/$h.log)
    if [ "$e" -gt "${errs[$h]}" ]; then echo "ERRORS $h: +$((e-${errs[$h]})) (total $e): $(grep '^error' $P/logs/$h.log | tail -1 | cut -c1-200)"; errs[$h]=$e; fi
    n=$(wc -l < $P/$h/traces.jsonl)
    if [ "$n" -gt "${last_n[$h]}" ]; then t_last=$(date +%s); fi
    last_n[$h]=$n
  done
  e=$(grep -c '^error' $P/logs/answer_top.log); if [ "$e" -gt "$etop" ]; then echo "ERRORS answer_top: +$((e-etop)) $(grep '^error' $P/logs/answer_top.log | tail -1 | cut -c1-200)"; etop=$e; fi
  if [ -z "$topdone" ] && ! pgrep -u user -f "tasks imo_answer.tasks.top1" >/dev/null; then echo "EXIT answer_top: $(tail -1 $P/logs/answer_top.log)"; topdone=1; fi
  m=$($P/../code/metrics.sh)
  echo "$m" | awk '{split($3,w,"="); if (w[2]>300) print "WAIT " $0}'
  pre=$(echo "$m" | sed -n 's/.*preempt=\([0-9]*\).*/\1/p' | paste -sd+ | bc)
  if [ -n "$pre" ] && [ -n "$pre0" ] && [ "$pre" -gt $((pre0+50)) ]; then echo "PREEMPT +$((pre-pre0)) | $(echo $m | tr '\n' ' ')"; pre0=$pre; fi
  if [ $(( $(date +%s) - t_last )) -gt 1800 ]; then echo "STALL no new trace in 30 min"; t_last=$(date +%s); fi
  if [ $((tick % 5)) -eq 0 ]; then echo "PROGRESS answer=${last_n[answer]}/12129 top=$(wc -l < $P/answer_top/traces.jsonl)/993 proof=${last_n[proof]}/11306 | $(echo $m | tr '\n' ' ')"; fi
  if ! pgrep -u user -f "tasks imo_answer.tasks" >/dev/null && ! pgrep -u user -f "tasks imo_proof.tasks" >/dev/null; then echo "ALL EXITED"; exit 0; fi
done
