"""DeepSeek traces for IMO-Bench-style problems with our single-turn protocol: m5/ds/gen_flat.py's generate(), unchanged
(frozen checkout), with two suites registered:

  imo_answer / imo_proof: no train cap of their own (the near-window rule binds: warning at 131,072 - prompt - 32,000 -
  512 Super tokens of body), finishing allowance 32,000 (HLE's), CUT + "[Harness notice] You have about N response
  tokens left ..." and up to 4 finishing attempts from the cut. Every trace is kept, finished or not.

Prompt = the bare problem as the only user message (= Marin's IMO-Bench protocol and the test format).
Input: JSONL rows {"id", "problem", "suite": imo_answer|imo_proof, ...}; --traces M per problem (ids <id>#t<k>).
Output: OUT/traces.jsonl (gen_flat's record schema + 'meta'); resumable.

A row with 'trace_k' (production plan, select_prod.py) is one item, trace k, in file order (= plan order).
--per-server N caps requests in flight at N per unit of live server capacity (gen_flat.Limiter; servers that join
or leave the registries are followed).

Usage: python3 -I gen_traces.py --tasks rows.jsonl --out DIR --registry sbp-analysis[,sbp-analysis-b] [--traces 1]
       [--workers 400] [--per-server 0]
"""
import argparse
import asyncio
import collections
import json
import queue
import sys
import threading
import time
from pathlib import Path

FROZEN = '/data/aai/imobench-synth/code/frozen-d4cf1bcf'
sys.path.insert(0, FROZEN)
from m5.ds import common  # noqa: E402
from m5.ds import gen_flat  # noqa: E402

for s in ('imo_answer', 'imo_proof'):
    common.TRAIN_CAP[s] = 10 ** 9      # near-window bound only
    common.ALLOW[s] = 32000


async def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'traces.jsonl'
    done = set()
    if path.exists():
        for line in path.open():
            r = common.parse_line(line)
            if r:
                done.add(r['id'])
    rows = [json.loads(l) for l in open(a.tasks)]
    items = []
    for r in rows:
        for k in ([r['trace_k']] if 'trace_k' in r else range(1, a.traces + 1)):   # production plan rows: one item each
            tid = f"{r['id']}#t{k}"
            if tid not in done:
                items.append({'id': tid, 'rid': r['id'], 'group': r['id'], 'trace': k, 'suite': r['suite'],
                              'messages': [{'role': 'user', 'content': r['problem']}],
                              'meta': {k2: v for k2, v in r.items() if k2 not in ('problem',)}})
    print(f'{len(rows)} problems x {a.traces}: {len(items)} traces to do ({len(done)} done)', flush=True)
    q = queue.Queue()   # file I/O off the event loop (a dirty-page stall must not freeze the requests)

    def writer():
        with path.open('a') as fh:
            while True:
                line = q.get()
                if line is None:
                    return
                fh.write(line)
                fh.flush()
    wt = threading.Thread(target=writer, daemon=True)
    wt.start()
    stats = collections.Counter()
    c = gen_flat.Client(a.registry.split(','), a.workers, a.per_server)
    sem = asyncio.Semaphore(a.workers)
    t0 = time.time()

    async def one(it):
        async with sem:
            try:
                rec = await gen_flat.generate(c, it, it['suite'])
            except Exception as e:  # noqa: BLE001 - retried on the next invocation
                stats['error'] += 1
                print('error', it['id'], type(e).__name__, str(e)[:300], flush=True)
                return
            rec['meta'] = it['meta']
            q.put(json.dumps(rec, ensure_ascii=False) + '\n')
            stats['written'] += 1
            stats['cut'] += rec['cut']

    async def progress():
        while True:
            await asyncio.sleep(120)
            print(time.strftime('%H:%M:%S'), f'{time.time() - t0:.0f}s', json.dumps(stats), flush=True)
    pt = asyncio.create_task(progress())
    await asyncio.gather(*(one(it) for it in items))
    pt.cancel()
    q.put(None)
    wt.join()
    print('DONE', json.dumps(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--registry', default='sbp-analysis')
    ap.add_argument('--traces', type=int, default=1)
    ap.add_argument('--workers', type=int, default=400)
    ap.add_argument('--per-server', type=int, default=0)
    ap.add_argument('--effort', default=common.EFFORT)
    a = ap.parse_args()
    gen_flat.KW['reasoning_effort'] = a.effort
    asyncio.run(run(a))


if __name__ == '__main__':
    main()
