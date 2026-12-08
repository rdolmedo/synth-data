#!/bin/bash
# judge new pairs + finalize, until a finalize pass grows no window (the #19 deep rule)
set -euo pipefail
for i in 1 2 3 4; do
  /data/aai/venvs/m5-critpt/bin/python -u -m m5.critpt.decon judge --work /data/aai/sftsynth/decon/critpt-fresh-all --server sftsyn-b --concurrency 400
  /data/aai/m5/hle/venv-decon/bin/python -u -m m5.critpt.decon finalize --work /data/aai/sftsynth/decon/critpt-fresh-all
  g=$(python3 -c "import json;print(json.load(open('/data/aai/sftsynth/decon/critpt-fresh-all/excluded.json'))['report']['retrieval']['grew_this_pass'])")
  echo "pass $i grew $g"; [ "$g" = 0 ] && break
done
