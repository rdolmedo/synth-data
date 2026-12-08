#!/bin/bash
# Generation tok/s per server over a ${1:-50}s window.
a=$(/data/aai/imobench-synth/code/metrics.sh); sleep ${1:-50}; b=$(/data/aai/imobench-synth/code/metrics.sh)
paste -d' ' <(echo "$a") <(echo "$b") | awk -v T=${1:-50} '{split($6,x,"="); split($12,y,"="); print $7, $8, $10, "gen_tok_s=" int((y[2]-x[2])/T)}'
