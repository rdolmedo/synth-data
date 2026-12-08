#!/bin/bash
# Hand s1's share of the shared DeepSeek pool to s2 as s1 drains (#714), keeping the two campaigns at <= 240 agents in
# all (ds's approved total): s2 max_agents_per_backend = min(120, (240 - s1 active) / 2), 5 workers x 48 slots.
# Live knobs: <campaign>/ops/admission-policy.json, re-read by the controller every 15 s. Exits once the cap is 120.
B=/data/aai/tbench/synth/20261204-deepseek-v41-flash-1017-paperbench-prod
POL=$B-s2/ops/admission-policy.json
last=
while true; do
  s1=$(python3 -I -c "
import json
p = json.load(open('$B-s1/ops/progress.json'))
print(0 if p.get('phase') in ('complete', 'completed') else int(p.get('active_train') or 0))" 2>/dev/null)
  grep -q "Campaign complete" $B-s1/ops/status.log 2>/dev/null && s1=0
  if [ -n "$s1" ]; then
    cap=$(( (240 - s1) / 2 )); [ $cap -gt 120 ] && cap=120; [ $cap -lt 60 ] && cap=60
    if [ "$cap" != "$last" ]; then
      python3 -I - "$POL" "$cap" <<'EOF'
import json, os, sys
p, cap = sys.argv[1], int(sys.argv[2])
try:
    pol = json.load(open(p))
except (OSError, ValueError):
    pol = {}
pol.update(max_agents_per_backend=cap, worker_count=5)
tmp = p + '.tmp'
open(tmp, 'w').write(json.dumps(pol, indent=1) + '\n')
os.replace(tmp, p)
EOF
      echo "$(date -u +%H:%M:%S) s1_active=$s1 -> s2 max_agents_per_backend=$cap worker_count=5"
      last=$cap
    fi
    [ "$cap" = 120 ] && exit 0
  fi
  sleep 60
done
