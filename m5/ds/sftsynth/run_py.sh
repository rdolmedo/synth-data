#!/bin/bash
# sft-synth job wrapper: extract commit SHA of the sft-synth worktree into scratch, run PY -u ARGS there.
set -euo pipefail
SHA=$1; PY=$2; shift 2
REPO=/opt/aai/worktrees/sft-synth
CODE=${_CONDOR_SCRATCH_DIR:-$(mktemp -d)}/code-$SHA
mkdir -p $CODE
git -C $REPO archive $SHA | tar -x -C $CODE
cd $CODE
export PYTHONPATH=$CODE PYTHONNOUSERSITE=1 M5_CRITPT_CODE_SHA=$SHA M5_ALLOC=/data/aai/sftsynth/alloc.json
export HF_HOME=${_CONDOR_SCRATCH_DIR:-/tmp}/hf HF_HUB_OFFLINE=1
echo "host $(hostname) start $(date -u) code $SHA py $PY"
$PY -u "$@"
echo "end $(date -u)"
