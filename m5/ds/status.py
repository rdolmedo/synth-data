"""One-screen campaign status: single-turn traces written (cut share, errors in the job logs), Pi runs (items, done,
active, infra failures by reason, workers alive), and each m5ds-* server's load (/metrics: running / waiting requests,
KV usage, generated tokens per second since the last call, prefix-cache hit rate).

  python -m m5.ds.status [--gen-root DIR] [--runs-root DIR] [--registries m5ds-a,m5ds-b]
"""
import argparse
import collections
import glob
import json
from pathlib import Path
import re
import time
import urllib.request

from m5.ds.common import ROOT, SERVING
from tbshared import runpack   # finished runs may be packed (#706)

STATE = ROOT / 'status_state.json'


def metrics(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    txt = opener.open(url.rstrip('/').removesuffix('/v1') + '/metrics', timeout=20).read().decode()
    out = collections.Counter()
    for line in txt.splitlines():
        if line.startswith('#'):
            continue
        m = re.match(r'^(vllm:[a-z_]+)(\{[^}]*\})? ([0-9.e+-]+)$', line)
        if m:
            out[m.group(1)] += float(m.group(3))
            if m.group(1) == 'vllm:kv_cache_usage_perc':
                out['ranks'] += 1   # KV usage is per DP rank: report the mean
    return out


def server(reg, state):
    p = SERVING / reg / 'endpoints.json'
    try:
        ep = json.loads(p.read_text())
        age = time.time() - p.stat().st_mtime
    except (OSError, ValueError):
        return f'{reg}: no endpoints'
    rows = []
    for u in ep['urls']:
        try:
            m = metrics(u)
        except Exception as e:   # noqa: BLE001
            rows.append(f'{u}: metrics error {type(e).__name__}')
            continue
        gen = m['vllm:generation_tokens_total']
        prev = state.get(u)
        rate = (gen - prev[1]) / (time.time() - prev[0]) if prev and time.time() > prev[0] else 0
        state[u] = [time.time(), gen]
        hit = m['vllm:prefix_cache_hits_total'] / max(1, m['vllm:prefix_cache_queries_total'])
        rows.append(f"running {m['vllm:num_requests_running']:.0f} waiting {m['vllm:num_requests_waiting']:.0f} "
                    f"kv {m['vllm:kv_cache_usage_perc'] / max(1, m['ranks']):.2f} gen {rate:,.0f} tok/s prefix-hit {hit:.2f}")
    return f"{reg} (job {ep.get('job_id')}, endpoints age {age:.0f}s): " + '; '.join(rows)


def flat(gen_root):
    out = []
    for d in sorted(glob.glob(str(Path(gen_root) / '*' / 'flat'))):
        n, cut = 0, 0
        for f in glob.glob(d + '/*.jsonl'):
            for line in open(f):
                n += 1
                cut += '"cut": true' in line
        out.append(f'{Path(d).parent.name}: {n} traces, {cut} cut')
    return out


def pi(runs_root):
    out = []
    for run in runpack.glob(str(Path(runs_root) / 'm5ds_*' / '*' / 'queue')):   # packed (finished) runs too (#706)
        q = Path(run)
        items = len([l for l in runpack.read_text(q / 'items.txt').split('\n') if l.strip()]) \
            if runpack.exists(q / 'items.txt') else 0
        done = list((q / 'done').glob('*.json')) if (q / 'done').exists() else []
        claims = {p.name for p in (q / 'claims').glob('*')} if (q / 'claims').exists() else set()   # packed: none
        recs = []
        for p in done:
            try:
                recs.append(json.loads(p.read_text()))
            except ValueError:
                continue
        n_done = len(done)
        if runpack.is_packed(q):   # its done records from the packed run's loose _done.jsonl index
            recs = runpack.RunTree(q.parent).done_records()
            n_done = len(recs)
        infra = collections.Counter()
        for r in recs:
            if r.get('infrastructure_failure'):
                infra[r.get('infrastructure_reason') or r.get('error_type') or '?'] += 1
        active = len(claims - {p.name.removesuffix('.json') for p in done})
        out.append(f'{q.parent.parent.name}/{q.parent.name}: items {items} done {n_done} active {active} '
                   f'infra {sum(infra.values())} {dict(infra) if infra else ""}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen-root', default=str(ROOT / 'gen'))
    ap.add_argument('--runs-root', default=str(ROOT / 'runs'))
    ap.add_argument('--registries', default='')
    a = ap.parse_args()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    regs = a.registries.split(',') if a.registries else sorted(p.name for p in SERVING.glob('m5ds-*') if (p / 'endpoints.json').exists())
    print(time.strftime('%H:%M:%S'))
    for r in regs:
        print(' ', server(r, state))
    for line in flat(a.gen_root) + pi(a.runs_root):
        print(' ', line)
    STATE.write_text(json.dumps(state))


if __name__ == '__main__':
    main()
