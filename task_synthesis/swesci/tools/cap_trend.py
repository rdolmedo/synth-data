"""Usage: python3 -I cap_trend.py [state.json]  (run every ~2 min from a watcher loop)
Capacity trend for ds (12-04): one line, 'ok' or 'WARN ...' when the pool's decode tok/s per running request stays
< 120 or requests wait, for 2+ polls in a row (a new server takes 15-20 min to load plus up to ~50 min queued)."""
import json, time, urllib.request
import os, sys
STATE = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/.cap_trend_state.json')   # per-user state file
o = urllib.request.build_opener(urllib.request.ProxyHandler({}))
pool = json.load(open('/data/aai/tbench/tasksynth/ds-pool.json'))
try:
    st = json.load(open(STATE))
except (OSError, ValueError):
    st = {'prev': {}, 'low': 0, 'wait': 0}
now, gen_rate, run, wait, prev = time.time(), 0.0, 0.0, 0.0, {}
for n in pool['names']:
    try:
        u = json.load(open(pool['registry'] + '/' + n + '/endpoints.json'))['urls'][0].rsplit('/v1', 1)[0]
        lines = o.open(u + '/metrics', timeout=10).read().decode().splitlines()
    except Exception:
        continue
    val = lambda p: sum(float(l.split()[-1]) for l in lines if l.startswith(p))  # noqa: E731
    g = val('vllm:generation_tokens_total')
    prev[u] = [g, now]
    run += val('vllm:num_requests_running')
    wait += val('vllm:num_requests_waiting{')
    if u in st['prev'] and g >= st['prev'][u][0]:
        gen_rate += (g - st['prev'][u][0]) / max(1.0, now - st['prev'][u][1])
per_req = gen_rate / run if run else None
st['low'] = st['low'] + 1 if per_req is not None and per_req < 120 and run >= 20 else 0
st['wait'] = st['wait'] + 1 if wait >= 5 else 0   # 1-2 waiting is a momentary queue (12-04 13:00: 1 waiting at 136 tok/s/req)
st['prev'] = prev
json.dump(st, open(STATE, 'w'))
if st['low'] >= 2 or st['wait'] >= 2:
    print(f'WARN: {per_req:.0f} tok/s/req, {run:.0f} running, {wait:.0f} waiting (low x{st["low"]}, wait x{st["wait"]}): over the ~250 target or slow: lower admission.json target_inflight, or tell ds early if already gated')
else:
    print('ok')
