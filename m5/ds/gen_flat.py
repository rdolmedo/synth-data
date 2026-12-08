"""DeepSeek traces for the single-turn sources (Omniscience, GDP.pdf, HLE, SciCode), M=2 per task, under the Super
campaign's train-cap protocol (/data/aai/m5/ladder/t2/gen_flat.py) with only the teacher changed:

  phase 1: generate up to the warning point = min(train cap, room - allowance - 512) (near-window rule); a natural stop
           before it is the whole trace;
  phase 2 (only if cut at the warning): CUT + notice (+ NOTICE_EXTRA for Omniscience), thinking on, up to the
           allowance; a finish that is cut gets CUT + the refreshed notice (final reserve last); up to 4 attempts from
           the same cut (a trajectory that never finishes is kept too, as its last attempt). Every attempt is recorded.

Budget units: Super tokens of the generated body (response_budget token_counting 'super', as the capped evals), so
DeepSeek gets the same amount of text as Super did. A call asks DeepSeek for at most ceil(cap x 1.15) of its own
tokens (DeepSeek needs ~6% fewer tokens than Super for the same text; 1.15 covers text where it needs more) and the
reply is clipped at the cap in Super tokens (response_budget.super_clip): the cut lands where Super's would have.
A clipped reply counts as a length stop (its real tokens train, records.py cut rule).

Prompts: the first trace's prompt (tasks/<suite>.jsonl, = t2/gen_flat.py). SciCode: trace 1 runs each chain step by
step with DeepSeek's own extracted code from its (finished) earlier steps, as the production chains ran with Super's
(m5/scicode/traces.py); trace 2 samples every step again on trace 1's prompts, as Super's second traces did on its
first traces' prompts. Trace ids: <rid>#ds1, <rid>#ds2.

Output: OUT/<suite>/flat/shard-<i>-of-<n>.jsonl, one JSON per trace in t2/gen_flat.py's schema (records.py t2_flat
reads it) plus {'trace': 1|2, 'teacher', 'counting'}. Resumable: trace ids already written are skipped.

  python -m m5.ds.gen_flat <suite> --registry m5ds-a[,m5ds-b] [--tasks FILE] [--workers 512] [--shard i/n] [--limit N]
"""
import argparse
import asyncio
import collections
import contextlib
import copy
import json
import math
import random
import threading
import time
from pathlib import Path

import httpx

from tb_agents import response_budget as B
from tb_agents.pi_context_limit import with_notice
from m5.ds.common import ALLOW, ATTEMPTS, ROOT, SAMPLING, TASKS, TEMPLATE_KW, EFFORT, TRAIN_CAP, WINDOW, Engines, parse_line

KW = dict(TEMPLATE_KW)   # --effort replaces the reasoning effort (pilot comparison of DeepSeek's effort levels)

DS_TOKENIZER = ('/data/aai/tbench/synth/shared/checkpoints/deepseek-v41-flash-1017/'
                '1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json')
MARGIN = 512
OVERSHOOT = 1.15
MAX_TURNS = 8
lock = threading.Lock()


class Limiter:
    """Requests in flight on live servers <= per_server x their capacity (sum of registry weights, 1 = a 4xB200
    server; re-read with the registry file), or <= a fixed `limit` without per_server. The URL is chosen when a slot is
    granted (Engines.pick), so a waiter admitted after servers joined goes where the work is now, never to the set that
    was live when it started waiting (11-21 review: the backlog stayed on the first server). Requests still running on
    servers that left (removed from the file, stale endpoints) no longer count against the live cap."""

    def __init__(self, eng, limit, per_server=0):
        self.eng, self.limit, self.per = eng, limit, per_server
        self.inflight = collections.Counter()   # url -> requests in flight
        self.cv = asyncio.Condition()

    def room(self):
        """(admit?, ep) for the current live set."""
        ep = self.eng.get()
        if not self.per:
            return sum(self.inflight.values()) < self.limit, ep
        cap = max(1, min(self.limit, int(self.per * ep['capacity'])))
        return sum(self.inflight[u] for u in ep['urls']) < cap, ep

    @contextlib.asynccontextmanager
    async def slot(self, key):
        async with self.cv:
            while True:
                try:
                    ok, ep = self.room()
                except RuntimeError:   # nothing live yet
                    ok = False
                if ok:
                    url, model = self.eng.pick(key)
                    self.inflight[url] += 1
                    if self.room()[0]:
                        self.cv.notify(1)   # room for more (a server joined): pass it on now
                    break
                try:
                    await asyncio.wait_for(self.cv.wait(), 60)   # and re-check at least every minute
                except asyncio.TimeoutError:
                    pass
        try:
            yield url, model
        finally:
            self.inflight[url] -= 1   # before taking the lock: a cancellation here never loses the slot
            async with self.cv:
                self.cv.notify(1)


class Client:
    def __init__(self, registries, limit, per_server=0):
        self.eng = Engines(registries)
        # requests in flight (a SciCode chain runs its second traces in parallel)
        self.sem = Limiter(self.eng, limit, per_server)
        # /tokenize calls run outside the Limiter: cap them too, or a SciCode job's ~20k eager trace-2 tasks queue
        # ~20k requests in httpx's pool at once and the event loop does nothing else (11-21: no progress for 13 min)
        self.tok_sem = asyncio.Semaphore(256)
        self.tok = None
        self.http = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(6 * 3600, connect=60),
                                      limits=httpx.Limits(max_connections=limit + 64, max_keepalive_connections=limit))

    async def chat(self, key, msgs, max_tokens):
        body = {'model': None, 'messages': copy.deepcopy(msgs), 'max_tokens': max(1, int(max_tokens)), 'stream': False,
                'reasoning_effort': KW['reasoning_effort'], 'chat_template_kwargs': KW, **SAMPLING}
        for m in body['messages']:   # vLLM 0.20+ reads `reasoning` from request histories
            if m.get('role') == 'assistant' and m.get('reasoning_content'):
                m['reasoning'] = m['reasoning_content']
        for k in range(6):
            try:
                async with self.sem.slot(key if not k else key + f'#retry{k}') as (url, model):
                    body['model'] = model
                    r = await self.http.post(url.rstrip('/') + '/chat/completions', json=body)
                if r.status_code == 200:
                    return r.json()
                err = f'HTTP {r.status_code}: {r.text[:300]}'
                if r.status_code == 400:
                    raise ValueError(err)
            except (httpx.TransportError, httpx.TimeoutException) as e:
                err = f'{type(e).__name__}: {e}'
            await asyncio.sleep(min(600, 30 * 2 ** k) * (0.5 + random.random()))
        raise RuntimeError(err)

    async def prompt_tokens(self, key, msgs):
        async with self.tok_sem:
            return await self._prompt_tokens(key, msgs)

    async def _prompt_tokens(self, key, msgs):
        try:
            url, model = self.eng.pick(key)
            r = await self.http.post(url.rstrip('/').removesuffix('/v1') + '/tokenize',
                                     json={'model': model, 'messages': msgs, 'add_generation_prompt': True,
                                           'chat_template_kwargs': KW}, timeout=600)
            r.raise_for_status()
            return int(r.json()['count'])
        except (httpx.HTTPError, ValueError, KeyError, RuntimeError):   # fallback: the message text in DeepSeek tokens + 256 template slack
            if self.tok is None:
                from tokenizers import Tokenizer
                self.tok = Tokenizer.from_file(DS_TOKENIZER)
            return sum(len(self.tok.encode(m.get('content') or '', add_special_tokens=False).ids) for m in msgs) + 256


def message(res):
    m = res['choices'][0]['message']
    return {'role': 'assistant', 'reasoning_content': m.get('reasoning_content') or m.get('reasoning') or '',
            'content': m.get('content') or ''}


def clipped(res, cap):
    """(message, finish_reason, super tokens): the reply clipped at `cap` Super tokens; a clip is a length stop."""
    msg = message(res)
    fr = res['choices'][0]['finish_reason']
    out, _, cut, n = B.super_clip(msg, max(1, cap))
    out = {'role': 'assistant', 'reasoning_content': out.get('reasoning_content') or '', 'content': out.get('content') or ''}
    return out, ('length' if cut else fr), n, cut


async def generate(c, item, suite):
    """One trace of one prompt: phase 1 + finishing attempts (t2/gen_flat.py generate())."""
    rid, group, msgs, key = item['rid'], item['group'], item['messages'], item['id']
    room = WINDOW - await c.prompt_tokens(key, msgs) - 64      # DeepSeek's context (its tokens are fewer than Super's)
    allow = ALLOW[suite]
    warn = max(1, min(TRAIN_CAP[suite], room - allow - MARGIN))
    total = min(warn + allow, room - MARGIN)
    budget = B.with_benchmark({'warn_after_response_tokens': warn, 'finish_response_tokens': total - warn,
                               'total_response_tokens': total, 'token_counting': 'super'}, suite)
    t0 = time.time()
    r1 = await c.chat(key, msgs, min(room - MARGIN, math.ceil(warn * OVERSHOOT)))
    first, fr1, n1, cut1 = clipped(r1, warn)
    usage = [r1.get('usage') or {}]
    rec = {'id': item['id'], 'group': group, 'arm': suite, 'split': 'train', 'source_record': rid, 'trace': item['trace'],
           'teacher': r1.get('model'), 'effort': KW['reasoning_effort'], 'counting': 'super', 'prompt': msgs,
           'budget': budget, 'room': room,
           'near_window_bound': warn < TRAIN_CAP[suite],
           'phase1': {'message': first, 'finish_reason': fr1, 'tokens': n1, 'native_finish_reason': r1['choices'][0]['finish_reason'],
                      'native_tokens': (r1.get('usage') or {}).get('completion_tokens')}}
    rec['early_warning'] = fr1 == 'length' and n1 < warn   # native limit before the Super count reached the cap
    if fr1 != 'length':
        rec['cut'] = False
        rec.update(usage=usage, seconds=round(time.time() - t0, 1))
        return rec
    rec['cut'], attempts = True, []
    # an early warning (native limit before the Super count reached the cap) is charged as the warning: the finishing
    # turns get exactly the allowance and the notice states it (review: output_cap's pre-warning branch otherwise)
    used0 = max(n1, warn)
    for k in range(ATTEMPTS):
        hist, used, turns, natural = msgs + [first], used0, [], False
        while used < total and len(turns) < MAX_TURNS:
            left = total - used
            hist = hist + [{'role': 'user', 'content': B.CUT}]
            hist = with_notice(hist, B.notice(left, final=left <= B.reserve(budget), extra=budget.get('notice_extra')))
            cap = min(B.output_cap(used, budget), room - used)   # the adapter's cap: the last 10% is the final reserve
            if cap < 1:
                break
            res = await c.chat(key, hist, min(room - used, math.ceil(cap * OVERSHOOT)))
            usage.append(res.get('usage') or {})
            msg, fr, n, cut = clipped(res, cap)
            used += n
            turns.append({'message': msg, 'finish_reason': fr, 'tokens': n, 'native_finish_reason': res['choices'][0]['finish_reason']})
            hist = hist + [msg]
            if fr == 'stop':
                natural = True
                break
            if fr != 'length':
                break
        attempts.append({'messages': hist[len(msgs) + 1:], 'turns': turns, 'natural': natural,
                         'tokens_after_warning': used - used0})
        if natural:
            break
    rec['finishing'] = attempts
    rec['chosen'] = next((i for i, x in enumerate(attempts) if x['natural']), len(attempts) - 1)
    rec.update(usage=usage, seconds=round(time.time() - t0, 1))
    return rec


def final_content(rec):
    """The trace's answer text: phase 1 if natural, else the chosen attempt's last assistant message."""
    if not rec['cut']:
        return rec['phase1']['message']['content']
    a = rec['finishing'][rec['chosen']]
    return next((m.get('content') or '' for m in reversed(a['messages']) if m['role'] == 'assistant'), '')


# ------------------------------------------------------------------------------------------------------------ items
def flat_items(suite, tasks_file):
    for line in open(tasks_file):
        r = json.loads(line)
        for t in (1, 2):
            yield {'id': f"{r['rid']}#ds{t}", 'rid': r['rid'], 'group': r['group'], 'messages': r['messages'], 'trace': t}


async def scicode_chain(c, row, write, done, stats):
    """Trace 1 of one chain (own code), then trace 2 of every step on trace 1's prompts (concurrently)."""
    from aa_evals.scicode import prompts
    from m5.scicode.traces import to_problem
    prob = to_problem(row['spec'])
    pid, codes, seconds = row['problem_id'], [], []

    async def second(item, prompt):
        it = {**item, 'id': f"{item['rid']}#ds2", 'trace': 2, 'messages': prompt}
        if it['id'] in done:
            return
        if prompt != item['messages']:   # a resumed chain whose trace 1 lost a record: incoherent, no trace 2 (M=2 drops it)
            stats['chain_prompt_mismatch'] += 1
            return
        rec = await generate(c, it, 'scicode')
        rec['step'] = int(it['rid'].rsplit('.', 1)[1])
        write(rec)
        stats['written'] += 1

    try:
        for k in range(row['n_steps']):
            rid = f"scicode:{prob['sub_steps'][k]['step_number']}"
            prompt = prompts.build_prompt(prob, k, codes, with_background=False)
            item = {'id': f'{rid}#ds1', 'rid': rid, 'group': row['group'], 'trace': 1,
                    'messages': [{'role': 'user', 'content': prompt}]}
            rec = done.get(item['id'])
            if rec is None:
                rec = await generate(c, item, 'scicode')
                rec['step'] = k + 1
                write(rec)
                stats['written'] += 1
            codes.append(prompts.extract_code(final_content(rec)))
            seconds.append(asyncio.create_task(second(item, rec['prompt'])))
    finally:   # a failed trace-1 step still waits for the trace-2 tasks it started (never orphaned past the file close)
        res = await asyncio.gather(*seconds, return_exceptions=True)
    errs = [e for e in res if isinstance(e, Exception)]
    if errs:
        raise errs[0]


async def run(a):
    out_dir = Path(a.out) / a.suite / 'flat'
    out_dir.mkdir(parents=True, exist_ok=True)
    si, sn = map(int, a.shard.split('/'))
    out = out_dir / f'shard-{si:02d}-of-{sn:02d}.jsonl'
    done = {}
    for f in out_dir.glob('shard-*.jsonl'):
        for line in f.open():
            r = parse_line(line)   # the same parser as records.py: a record appended onto a torn line counts as done
            if r is not None:
                done.setdefault(r['id'], r)   # records.py keeps the first copy too
    if out.exists() and out.stat().st_size:   # a job killed mid-write leaves a torn last line: never append onto it
        with out.open('rb') as f:
            f.seek(-1, 2)
            torn = f.read(1) != b'\n'
        if torn:
            with out.open('a') as f:
                f.write('\n')
    fh = out.open('a')
    stats = collections.Counter()

    def write(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()

    c = Client(a.registry.split(','), a.workers, a.per_server)
    sem = asyncio.Semaphore(a.workers)
    t0 = time.time()

    async def guarded(coro_fn, label):
        async with sem:
            try:
                await coro_fn()
            except Exception as e:   # retried on the next invocation (nothing written for this unit)
                stats['error'] += 1
                if stats['error'] <= 30:
                    print('error', label, type(e).__name__, str(e)[:300], flush=True)

    tasks_file = a.tasks or str(TASKS / f'{a.suite}.jsonl')
    units = []
    if a.suite == 'scicode':
        rows = [json.loads(l) for l in open(tasks_file)]
        rows = [r for i, r in enumerate(rows) if i % sn == si][:a.limit or None]
        for r in rows:
            units.append((lambda r=r: scicode_chain(c, r, write, done, stats), r['problem_id']))
    else:
        items = [it for i, it in enumerate(flat_items(a.suite, tasks_file)) if (i // 2) % sn == si]
        if a.limit:
            items = items[:2 * a.limit]
        items = [it for it in items if it['id'] not in done]

        async def one(it):
            rec = await generate(c, it, a.suite)
            write(rec)
            stats['written'] += 1
            stats['cut'] += rec['cut']
        units = [(lambda it=it: one(it), it['id']) for it in items]
    print(f'{a.suite} shard {a.shard}: {len(units)} units ({len(done)} traces already written)', flush=True)

    async def progress():
        while True:
            await asyncio.sleep(300)
            print(time.strftime('%H:%M:%S'), f'{time.time() - t0:.0f}s', json.dumps(stats), flush=True)
    pt = asyncio.create_task(progress())
    await asyncio.gather(*(guarded(fn, label) for fn, label in units))
    pt.cancel()
    fh.close()
    print('DONE', a.suite, a.shard, json.dumps(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('suite', choices=sorted(TRAIN_CAP))
    ap.add_argument('--registry', required=True, help='comma-separated serving registries (m5ds-*)')
    ap.add_argument('--tasks', default='', help='task file (default tasks/<suite>.jsonl; pilot: tasks/pilot/...)')
    ap.add_argument('--out', default=str(ROOT / 'gen'))
    ap.add_argument('--workers', type=int, default=512, help='concurrent units (SciCode: chains)')
    ap.add_argument('--per-server', type=int, default=0,
                    help='requests in flight of THIS process per unit of live capacity (registry weight 1 = a 4xB200 '
                         'server); the load on a server is the sum over the processes using it. 0: --workers, fixed')
    ap.add_argument('--limit', type=int, default=0, help='first N tasks (chains) of this shard')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--effort', default=EFFORT, help='reasoning effort (default: the campaign\'s)')
    a = ap.parse_args()
    KW['reasoning_effort'] = a.effort
    asyncio.run(run(a))


if __name__ == '__main__':
    main()
