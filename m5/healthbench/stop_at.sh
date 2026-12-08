#!/bin/bash
# Write stop:true into control.json once progress.log's est_train_tokens reaches $2 (millions). Usage: stop_at.sh <gen dir> <M>
D=$1; T=$2
while true; do
  e=$(tail -1 "$D/progress.log" | grep -o 'est_train_tokens=[0-9.]*' | cut -d= -f2)
  if [ -n "$e" ] && awk "BEGIN{exit !($e >= $T)}"; then
    python3 -I -c "import json; p='$D/control.json'; c=json.load(open(p)); c['stop']=True; json.dump(c, open(p,'w'))"
    echo "$(date +%T) stop written at est=$e M (threshold $T M)"; exit 0
  fi
  sleep 20
done
