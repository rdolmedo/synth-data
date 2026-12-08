"""Same-problem check for decontamination pairs (decontam/pairs.jsonl from decontam_retrieve.py): DeepSeek (no
thinking) says whether a pool problem is the same underlying problem as an IMO-Bench item, or a modified version of it.
Writes decontam/verdicts.jsonl (resumable) and, with --finalize, decontam/blocked.json (pool ids to exclude).

--pairs decontam/pairs2.jsonl judges the second retrieval's pairs (decontam_retrieve2.py) into the same verdicts file. A
test id with the suffix ~orig stands for the original statement DeepSeek recalled for that item (decontam/recalled.jsonl);
such a pair blocks the pool problem only on "same" (the recalled text may be a loose reconstruction).

Usage: python3 -I decontam_judge.py --endpoints endpoints.json [--pairs PATH] [--conc 800] [--finalize]
"""
import argparse
import asyncio
import json
import os
import queue
import re
import sys
import threading
import time

import aiohttp

ROOT = '/data/aai/imobench-synth'
PROMPT = '''You compare two competition math problems.

PROBLEM A:
{a}

PROBLEM B:
{b}

Decide how B relates to A:
- "same": the same problem (possibly reworded, translated, renamed variables or objects).
- "modified": a modified version of the same problem: changed constants or numbers, generalized or specialized,
  a proof version vs a find-the-answer version, an extra or dropped condition, or a different setting with the same
  core structure, such that a solution of one transfers essentially directly to the other.
- "related": same topic or technique but a genuinely different problem.
- "different": unrelated.

Return ONLY a JSON object: {{"verdict": "same | modified | related | different", "reason": "one short sentence"}}'''

# v2 (audit 12-03): v1 missed DISGUISED items. IMO-AnswerBench rewrites its sources on purpose (P(x) = f(x+1) - 1,
# closed form -> recurrence, renamed objects, a story); v1 called such pairs "related".
PROMPT_V2 = '''You compare two competition math problems. Benchmark problems are often DISGUISED versions of known problems:
renamed functions/variables/objects, substitutions (e.g. P(x) = f(x+1) - 1, shifted indices), a closed form rewritten as a
recurrence (or the reverse), changed constants, an added story, a find-the-answer version of a proof problem (or the
reverse), an extra or dropped condition. Undo such transformations before deciding.

PROBLEM A:
{a}

PROBLEM B:
{b}

Decide how B relates to A:
- "same": the same problem after undoing renaming/rewording/substitution/re-encoding.
- "modified": a modified version: changed constants, generalized or specialized, proof vs answer version, an extra or
  dropped condition, or another disguise with the same core structure, so that a solution of one transfers essentially
  directly to the other.
- "related": same topic or technique but a genuinely different problem.
- "different": unrelated.

Return ONLY a JSON object: {{"verdict": "same | modified | related | different", "reason": "one short sentence"}}'''


# v3 = verifier for v2 hits (thinking, effort high): v2 is high-recall but calls ~half of its hits "modified" on a
# shared topic or trick. v3 must exhibit the correspondence before saying same/modified.
PROMPT_V3 = '''Problem A is from a benchmark. Benchmark problems are often DISGUISED versions of known competition problems:
renamed functions/variables/objects, substitutions (e.g. P(x) = f(x+1) - 1, shifted indices), a closed form rewritten as a
recurrence (or the reverse), changed constants, an added story, a find-the-answer version of a proof problem (or the
reverse), an extra or dropped condition.

PROBLEM A:
{a}

PROBLEM B:
{b}

Question: is B the same problem as A, or a modified version of it, such that someone who has studied B and its solution
has essentially seen how to solve A?
- "same": after undoing renaming/rewording/substitution/re-encoding, B is A.
- "modified": same core problem with changed constants, generalized or specialized, proof vs answer version, an extra or
  dropped condition; the solution of one carries over to the other with routine changes.
- "related": shares a topic, technique, trick, answer or flavour, but solving B does not essentially solve A.
- "different": unrelated.
Before answering "same" or "modified", find the explicit correspondence (the substitution or mapping between the two
statements) and check that it really maps one problem onto the other. If you cannot exhibit one, the answer is
"related" or "different". A shared method (e.g. both use AM-GM, both factor a difference of squares) is NOT enough.

Return ONLY a JSON object: {{"verdict": "same | modified | related | different", "mapping": "the correspondence, or none", "reason": "one short sentence"}}'''


def writer(path, q):
    # drain the queue in batches: one blocking get per batch. A get + write + flush per row ran at ~55 rows/s here,
    # every blocking call waiting out the GIL switch interval against the busy event loop, and fell behind the judge.
    with open(path, 'a') as f:
        while True:
            rows = [q.get()]
            while True:
                try:
                    rows.append(q.get_nowait())
                except queue.Empty:
                    break
            f.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows if r is not None))
            f.flush()
            if any(r is None for r in rows):
                return
            time.sleep(0.5)


def parse(text):
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', (text or '').strip())
    i, j = t.find('{'), t.rfind('}')
    try:
        d = json.loads(t[i:j + 1])
    except (ValueError, json.JSONDecodeError):
        return None
    return d if d.get('verdict') in ('same', 'modified', 'related', 'different') else None


THINK = False   # --thinking (audit): effort high, the verdict after reasoning
PV = 'v1'       # --prompt


async def one(sess, url, model, pair, a_text, b_text, sem, q, stats):
    kw = {'thinking': True, 'reasoning_effort': 'high', 'drop_thinking': False} if THINK else {'thinking': False}
    body = {'model': model, 'max_tokens': 32768 if THINK else 512, 'temperature': 0.0, 'chat_template_kwargs': kw,
            'messages': [{'role': 'user', 'content': {'v1': PROMPT, 'v2': PROMPT_V2, 'v3': PROMPT_V3}[PV].format(a=a_text, b=b_text)}]}
    async with sem:
        for attempt in range(3):
            try:
                async with sess.post(url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                if r.status != 200:
                    raise RuntimeError(f'HTTP {r.status}: {str(j)[:200]}')
                v = parse(j['choices'][0]['message'].get('content'))
                if v is None:
                    stats['bad'] += 1
                    continue
                q.put({**pair, **{k: v[k] for k in ('verdict', 'reason', 'mapping') if k in v}})
                stats['ok'] += 1
                return
            except Exception as e:  # noqa: BLE001
                stats['err'] += 1
                print(f'[warn] {pair} {e}', file=sys.stderr, flush=True)
                await asyncio.sleep(5 + 10 * attempt)
        stats['failed'] += 1


async def judge(a):
    ep = json.load(open(a.endpoints))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    test = {}
    for fn in ('ab', 'pb'):
        for l in open(f'{ROOT}/test/{fn}.jsonl'):
            r = json.loads(l)
            test[r['id']] = r['problem'] + (f"\n(Answer: {r['answer']})" if r.get('answer') else '')
    if os.path.exists(f'{ROOT}/decontam/recalled.jsonl'):
        for l in open(f'{ROOT}/decontam/recalled.jsonl'):
            x = json.loads(l)
            test[x['id'] + '~orig'] = x['original']
    pairs = [json.loads(l) for l in open(a.pairs)]
    need = {p['pool_id'] for p in pairs}
    pool = {}
    for l in open(f'{ROOT}/pool/candidates.jsonl'):
        r = json.loads(l)
        if r['id'] in need and r['id'] not in test:
            ans = r['answer'] if r['answer'] not in ('proof', 'notfound', '') else ''
            pool[r['id']] = r['problem'][:4000] + (f'\n(Answer: {ans})' if ans else '')
    for k in need & test.keys():   # validation pairs: an IMO-Bench item vs its recalled original
        pool[k] = test[k]
    if a.texts:   # v2: judge the statement as it appears in the records (normalized), with the pool answer
        T = json.load(open(a.texts))
        for g in ('used', 'spare'):
            for k, t in T[g].items():
                if k in pool:
                    ans = pool[k].rsplit('\n(Answer: ', 1)[1][:-1] if '\n(Answer: ' in pool[k] else ''
                    pool[k] = t[:4000] + (f'\n(Answer: {ans})' if ans else '')
    path = a.verdicts
    done = {(json.loads(l)['test_id'], json.loads(l)['pool_id']) for l in open(path)} if os.path.exists(path) else set()
    todo = [p for p in pairs if (p['test_id'], p['pool_id']) not in done]
    print(f'{len(pairs)} pairs, {len(done)} done, {len(todo)} to do', flush=True)
    stats = {'ok': 0, 'bad': 0, 'err': 0, 'failed': 0}
    q = queue.Queue()
    wt = threading.Thread(target=writer, args=(path, q), daemon=True)
    wt.start()
    sem = asyncio.Semaphore(a.conc)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     connector=aiohttp.TCPConnector(limit=a.conc + 8), trust_env=False) as sess:
        tasks = [asyncio.create_task(one(sess, url, model, p, test[p['test_id']], pool[p['pool_id']], sem, q, stats))
                 for p in todo]
        t0 = time.time()
        while True:
            n = sum(t.done() for t in tasks)
            print(f'[{time.time() - t0:6.0f}s] {n}/{len(tasks)} {stats}', flush=True)
            if n == len(tasks):
                break
            await asyncio.sleep(30)
    q.put(None)
    wt.join()


def finalize():
    v = [json.loads(l) for l in open(f'{ROOT}/decontam/verdicts.jsonl')]
    def hit(x):
        return x['verdict'] == 'same' if x['test_id'].endswith('~orig') else x['verdict'] in ('same', 'modified')
    blocked = sorted({x['pool_id'] for x in v if hit(x)})
    per_test = {}
    for x in v:
        if hit(x):
            per_test.setdefault(x['test_id'].removesuffix('~orig'), []).append(x['pool_id'])
    json.dump({'blocked_pool_ids': blocked, 'by_test_item': per_test}, open(f'{ROOT}/decontam/blocked.json', 'w'), indent=1)
    from collections import Counter
    print('verdicts', Counter(x['verdict'] for x in v))
    print(f'{len(blocked)} pool problems blocked; test items with >=1 match: {len(per_test)} '
          f"(AB {sum(k.startswith('imo-bench') for k in per_test)}/400, PB {sum(k.startswith('PB') for k in per_test)}/60)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--endpoints', default='/data/aai/tbench/tasksynth/serving/sbp-analysis/endpoints.json')
    ap.add_argument('--pairs', default=f'{ROOT}/decontam/pairs.jsonl')
    ap.add_argument('--conc', type=int, default=800)
    ap.add_argument('--finalize', action='store_true')
    ap.add_argument('--verdicts', default=f'{ROOT}/decontam/verdicts.jsonl', help='judge output (audits: their own file)')
    ap.add_argument('--thinking', action='store_true', help='audit mode: reasoning effort high')
    ap.add_argument('--prompt', default='v1', choices=['v1', 'v2', 'v3'])
    ap.add_argument('--texts', default='', help='v2: decontam/v2/texts.json, statements as used in the records')
    a = ap.parse_args()
    global THINK
    THINK = a.thinking
    global PV
    PV = a.prompt
    if a.finalize:
        finalize()
    else:
        asyncio.run(judge(a))


if __name__ == '__main__':
    main()
