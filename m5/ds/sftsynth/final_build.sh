#!/bin/bash
# fin_pi records for the selected CritPt traces, final Snowball pools of the delivered records, manifest
set -euxo pipefail
/opt/aai/venvs/harbor/bin/python -u -m m5.ds.records fin_pi critpt --workers 8 --fin-root /data/aai/sftsynth/fin --out /data/aai/sftsynth/build/all/records/fin_pi/critpt.jsonl
python3 - <<'PY'
import json
S='/data/aai/sftsynth'
sel={json.loads(l)['id'] for l in open(S+'/records/pi/critpt.jsonl')}
rows=[l for l in open(S+'/build/all/records/fin_pi/critpt.jsonl') if json.loads(l)['replaces'] in sel]
import os; os.makedirs(S+'/records/fin_pi', exist_ok=True)
open(S+'/records/fin_pi/critpt.jsonl','w').writelines(rows); print('fin_pi kept', len(rows))
PY
for s in hle scicode critpt; do /opt/aai/venvs/qwen35sft/bin/python -u -m m5.ds.pool $s --workers 14 --records-root /data/aai/sftsynth/records --out /data/aai/sftsynth/pool/$s; done
python3 /data/aai/sftsynth/jobs/manifest.py
