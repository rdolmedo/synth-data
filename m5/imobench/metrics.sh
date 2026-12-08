#!/bin/bash
# One line per DeepSeek server: running, waiting, mean KV usage, preemptions (cumulative), generation tokens (cumulative).
for s in "a http://cpu401.internal.cluster.internal:25855" "b http://cpu307.internal.cluster.internal:20345"; do
  set -- $s
  curl -s -m 10 $2/metrics | grep -E "^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total|generation_tokens_total)\{" \
    | awk -v n=$1 '{split($1,a,"{"); k=a[1]; sub("vllm:","",k); s[k]+=$2; c[k]++} END{printf "%s run=%d wait=%d kv=%.2f preempt=%d gen=%.0f\n", n, s["num_requests_running"], s["num_requests_waiting"], (c["kv_cache_usage_perc"]? s["kv_cache_usage_perc"]/c["kv_cache_usage_perc"] : -1), s["num_preemptions_total"], s["generation_tokens_total"]}'
done
