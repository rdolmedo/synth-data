#!/bin/bash
# submit.sh NAME CPUS MEM_GB DISK_GB PY -- python args...   (runs the worktree's HEAD commit; CPU job, bid 36)
set -euo pipefail
NAME=$1 CPUS=$2 MEM=$3 DISK=$4 PY=$5; shift 6
REPO=/opt/aai/worktrees/sft-synth
C=${SHA:-$(git -C $REPO rev-parse --short=12 HEAD)}
L=/data/aai/sftsynth/logs
REQ='(TARGET.UtsnameNodename != "gpu103")'
for n in cpu203 cpu205 cpu207 cpu208 cpu201 cpu305 cpu405 cpu102 gpu110 gpu132 gpu123 gpu143 gpu166 gpu172 gpu106 gpu158 gpu180 $(sed 's/#.*//' /opt/aai/m5-coord/excluded-nodes.txt 2>/dev/null); do
  REQ="$REQ && (TARGET.UtsnameNodename != \"$n\")"
done
cat > $L/$NAME.sub <<SUB
universe = vanilla
executable = /bin/bash
arguments = "/data/aai/sftsynth/jobs/run_py.sh $C $PY $*"
request_cpus = $CPUS
request_memory = $((MEM*1024))
request_disk = ${DISK}G
+BypassLXCfs = "true"
+JobBatchName = "sftsynth-$NAME"
getenv = false
environment = "HOME=/home/user USER=user PATH=/usr/local/bin:/usr/bin:/bin OMP_NUM_THREADS=$CPUS PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=* no_proxy=*"
requirements = $REQ
rank = (TARGET.CUDACapability =!= 10.0)
output = $L/$NAME.\$(Cluster).out
error = $L/$NAME.\$(Cluster).err
log = $L/$NAME.log
queue
SUB
[ "${DRY:-0}" = 1 ] && { cat $L/$NAME.sub; exit 0; }
condor_submit_bid 36 $L/$NAME.sub
