"""Contamination audit, recitation: traces often try to place a problem ("Could be IMO 2005? Let's search memory") and
sometimes recite remembered problems. This finds every place where a trace names the competition AND year of an
IMO-Bench item's source (e.g. "ISL 2004", "IMO 2024", "USAMO 2025", "Sharygin 2009"), plus every word-13-gram hit from
audit_traces.py, and writes a window of the trace text (+-700 chars) for a judge (decontam/audit_recite_input.jsonl).
judge: DeepSeek, no thinking: does the window state (verbatim or paraphrased, fully or partly) the test problem or the
original it was adapted from, or give its answer? -> decontam/audit_recite_verdicts.jsonl.

  python3 -I audit_recite.py find [--workers 32]
  python3 -I audit_recite.py judge [--conc 300]
"""
import argparse
import asyncio
import collections
import concurrent.futures as cf
import json
import re
import sys

ROOT = '/data/aai/imobench-synth'
ENDPOINTS = '/data/aai/tbench/tasksynth/serving/sbp-analysis/endpoints.json'
W = 700
YEAR = re.compile(r'(?<!\d)(19[89]\d|20[0-2]\d)(?!\d)')
STATE = {}


def comp_key(source):
    s = re.sub(r'^\s*\((modified|translated)\)\s*', '', source, flags=re.I)
    m = YEAR.search(s)
    if not m:
        return None
    name = s[:m.start()].strip(' ,')
    if not name:
        return None
    if re.search(r'shortlist', name, re.I):
        pat = r'(ISL|IMO\s*SL|shortlist|short\s*list)'
    elif re.fullmatch(r'IMO', name, re.I):
        pat = r'\bIMO\b'
    else:
        pat = r'\b' + re.escape(name.split()[0]) + r'\b'
    return m.group(1), pat


def init(items):
    STATE['items'] = items


def find_one(line):
    r = json.loads(line)
    text = '\n'.join((m.get('reasoning_content') or '') + '\n' + (m.get('content') or '')
                     for m, w in zip(r['messages'], r['weights']) if w)
    out, seen = [], set()
    for m in YEAR.finditer(text):
        y = m.group(1)
        lo, hi = max(0, m.start() - 60), m.end() + 60
        near = text[lo:hi]
        for tid, (yy, pat) in STATE['items'].items():
            if yy == y and re.search(pat, near, re.I) and (tid, m.start() // 2000) not in seen:
                seen.add((tid, m.start() // 2000))
                out.append({'id': r['id'], 'test_id': tid, 'via': 'source_mention',
                            'window': text[max(0, m.start() - W):m.end() + W]})
    return out


PROMPT = '''Below is an excerpt from a model's reasoning about some math problem, and a competition problem P.

EXCERPT:
"""
{window}
"""

PROBLEM P (from {source}):
{problem}

Does the excerpt state problem P, or the original competition problem P was adapted from (same core problem, possibly
with other constants or wording), verbatim or paraphrased, fully or in large part? Does it state P's answer?
A bare mention of the competition name or year, or an unrelated problem from the same competition, is NOT a statement
of P.
Return ONLY a JSON object: {{"states_problem": true | false, "states_answer": true | false, "reason": "one short sentence"}}'''


async def judge_one(sess, url, model, row, test, sem):
    t = test[row['test_id'].removesuffix('~orig')]
    body = {'model': model, 'max_tokens': 512, 'temperature': 0.0, 'chat_template_kwargs': {'thinking': False},
            'messages': [{'role': 'user', 'content': PROMPT.format(window=row['window'], source=t['source'], problem=t['problem'])}]}
    async with sem:
        for _ in range(3):
            try:
                async with sess.post(url + '/chat/completions', json=body) as resp:
                    j = await resp.json(content_type=None)
                txt = re.sub(r'^```(?:json)?\s*|\s*```$', '', (j['choices'][0]['message'].get('content') or '').strip())
                d = json.loads(txt[txt.find('{'):txt.rfind('}') + 1])
                return {k: row[k] for k in ('id', 'test_id', 'via')} | {'states_problem': bool(d.get('states_problem')),
                                                                       'states_answer': bool(d.get('states_answer')),
                                                                       'reason': d.get('reason', '')}
            except Exception:  # noqa: BLE001
                await asyncio.sleep(3)
    return {k: row[k] for k in ('id', 'test_id', 'via')} | {'states_problem': None}


async def judge(a):
    import aiohttp
    ep = json.load(open(ENDPOINTS))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    test = {}
    for fn in ('ab', 'pb'):
        for l in open(f'{ROOT}/test/{fn}.jsonl'):
            x = json.loads(l)
            test[x['id']] = x
    rows = [json.loads(l) for l in open(f'{ROOT}/decontam/audit_recite_input.jsonl')]
    sem = asyncio.Semaphore(a.conc)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), trust_env=False,
                                     connector=aiohttp.TCPConnector(limit=a.conc + 8)) as sess:
        res = await asyncio.gather(*(judge_one(sess, url, model, r, test, sem) for r in rows))
    with open(f'{ROOT}/decontam/audit_recite_verdicts.jsonl', 'w') as f:
        for x in res:
            f.write(json.dumps(x) + '\n')
    c = collections.Counter((x['via'], x['states_problem'], x.get('states_answer')) for x in res)
    print(json.dumps({str(k): v for k, v in c.items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['find', 'judge'])
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--conc', type=int, default=300)
    a = ap.parse_args()
    if a.cmd == 'judge':
        asyncio.run(judge(a))
        return
    items = {}
    for fn in ('ab', 'pb'):
        for l in open(f'{ROOT}/test/{fn}.jsonl'):
            x = json.loads(l)
            k = comp_key(x['source'])
            if k:
                items[x['id']] = k
    print('test items with a competition + year source', len(items), flush=True)
    lines = []
    for h in ('imo_answer', 'imo_proof'):
        lines += open(f'{ROOT}/records/{h}.jsonl').read().splitlines()
    out = []
    with cf.ProcessPoolExecutor(a.workers, initializer=init, initargs=(items,)) as ex:
        for res in ex.map(find_one, lines, chunksize=32):
            out += res
    # the 13-gram hits of audit_traces.py, windows around their first shared gram
    hits = [json.loads(l) for l in open(f'{ROOT}/decontam/audit_traces.jsonl')]
    need = {h['id'] for h in hits}
    recs = {}
    for l in lines:
        i = l[8:l.index('"', 8)]
        if i in need:
            recs[i] = json.loads(l)
    for h in hits:
        r = recs[h['id']]
        text = '\n'.join((m.get('reasoning_content') or '') + '\n' + (m.get('content') or '') for m, w in zip(r['messages'], r['weights']) if w)
        words = h['examples'][0].split()[:6]
        m = re.search(r'\W+'.join(map(re.escape, words)), text, re.I)
        if m:
            out.append({'id': h['id'], 'test_id': h['test_id'], 'via': 'ngram13', 'window': text[max(0, m.start() - W):m.end() + W]})
    with open(f'{ROOT}/decontam/audit_recite_input.jsonl', 'w') as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    c = collections.Counter(x['via'] for x in out)
    print('windows', len(out), dict(c), 'records', len({x['id'] for x in out}))


if __name__ == '__main__':
    main()
