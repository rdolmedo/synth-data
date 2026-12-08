"""Label olympiad problems with DeepSeek: category, level, form, answer type, techniques, figure/self-containedness.

Used for (a) the IMO-Bench test items (analysis only: never in a generator or trace prompt) and (b) the seed pool.
Input JSONL rows: {"id", "problem", "answer"?, "solution"?, ...}; output: <out>/labels.jsonl (resumable by id).

Usage: python3 -I label.py --data rows.jsonl --endpoints endpoints.json --out DIR [--effort high|none] [--conc 256]
"""
from __future__ import annotations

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

LEVELS = ('below_olympiad', 'pre_imo', 'imo_easy', 'imo_medium', 'imo_hard')
SCHEMA = r'''
{
  "category": "algebra | combinatorics | geometry | number_theory | other",
  "subtopic": "short phrase, e.g. functional equation, inequality, graph theory, extremal combinatorics, game, triangle geometry, diophantine equation, divisibility",
  "level": "below_olympiad | pre_imo | imo_easy | imo_medium | imo_hard",
  "form": "prove | find_all_and_prove | find_value | find_extremum | find_all | count | determine | construct",
  "answer_type": "none | integer | rational | real_closed_form | expression_in_parameters | set_of_values | tuples | functions_or_polynomials | yes_no_or_winner | other",
  "techniques": ["1-3 short tags for the key ideas a solution needs"],
  "needs_figure": true | false,
  "self_contained": true | false,
  "multi_part": true | false,
  "statement_issue": "none | ambiguous | missing_information | wrong_or_unsolvable | translation_garbled | other"
}'''.strip()

GUIDE = '''Level scale (judge the difficulty of finding a complete solution, for a strong olympiad student):
- below_olympiad: school exercise or routine contest warm-up (textbook, AMC 10/12 early problems, MATHCOUNTS).
- pre_imo: needs a real idea but standard olympiad technique: AIME, national olympiad early rounds, junior olympiads.
- imo_easy: IMO Problem 1/4 or easiest shortlist problems.
- imo_medium: IMO Problem 2/5 or mid-shortlist.
- imo_hard: IMO Problem 3/6 or the hardest shortlist problems.
Form: what the statement asks. "find_all_and_prove" = it asks to determine something AND explicitly to prove/justify it;
"find_all" = determine all objects/values with the answer being the main deliverable; "determine" = yes/no, who wins,
whether something is possible; "construct" = show existence by example. answer_type "none" for pure proofs.
needs_figure: true only if the statement refers to a picture that is not described in the text.'''

SYSTEM = 'You are an experienced olympiad coach who classifies competition problems precisely and concisely.'


def render(rec: dict) -> str:
    parts = [f"PROBLEM:\n{rec['problem'].strip()}"]
    if rec.get('answer'):
        parts.append(f"REFERENCE ANSWER:\n{str(rec['answer']).strip()}")
    if rec.get('solution'):
        sol = str(rec['solution']).strip()
        parts.append(f"REFERENCE SOLUTION (may be truncated):\n{sol[:6000]}")
    return ('\n\n'.join(parts) + '\n\n' + GUIDE
            + '\n\nReturn ONLY a JSON object with these keys:\n' + SCHEMA)


def parse(text: str) -> dict | None:
    if not text:
        return None
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
    i, j = t.find('{'), t.rfind('}')
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(t[i:j + 1])
    except json.JSONDecodeError:
        return None
    if not {'category', 'level', 'form', 'answer_type'} <= set(d) or d.get('level') not in LEVELS:
        return None
    return d


def writer(path: str, q: queue.Queue):
    with open(path, 'a') as f:
        while True:
            row = q.get()
            if row is None:
                return
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()


async def one(sess, url, model, rec, effort, sem, q, stats):
    if effort == 'none':
        kw = {'thinking': False}
        max_tokens = 2048
    else:
        kw = {'thinking': True, 'reasoning_effort': effort, 'drop_thinking': False}
        max_tokens = 32768
    body = {'model': model, 'max_tokens': max_tokens, 'chat_template_kwargs': kw,
            'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': render(rec)}]}
    async with sem:
        for attempt in range(3):
            t0 = time.time()
            try:
                async with sess.post(url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                if r.status != 200:
                    raise RuntimeError(f'HTTP {r.status}: {str(j)[:200]}')
                msg = j['choices'][0]['message']
                lab = parse(msg.get('content') or '')
                if lab is None:
                    stats['bad'] += 1
                    continue
                q.put({'id': rec['id'], 'label': lab, 'usage': j.get('usage'),
                       'sec': round(time.time() - t0, 1), 'attempt': attempt, 'effort': effort})
                stats['ok'] += 1
                return
            except Exception as e:  # noqa: BLE001 - retry transport/parse failures
                stats['err'] += 1
                print(f"[warn] {rec['id']} attempt {attempt}: {e}", file=sys.stderr, flush=True)
                await asyncio.sleep(5 + 10 * attempt)
        stats['failed'] += 1


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--endpoints', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--conc', type=int, default=256)
    ap.add_argument('--effort', default='high', help='high | max | none (no thinking)')
    a = ap.parse_args()
    ep = json.load(open(a.endpoints))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    recs = [json.loads(l) for l in open(a.data)]
    if a.limit:
        recs = recs[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'labels.jsonl')
    done = {json.loads(l)['id'] for l in open(path)} if os.path.exists(path) else set()
    todo = [r for r in recs if r['id'] not in done]
    print(f'{len(recs)} rows, {len(done)} done, {len(todo)} to do; url={url} conc={a.conc} effort={a.effort}', flush=True)
    stats = {'ok': 0, 'bad': 0, 'err': 0, 'failed': 0}
    q: queue.Queue = queue.Queue()
    wt = threading.Thread(target=writer, args=(path, q), daemon=True)
    wt.start()
    sem = asyncio.Semaphore(a.conc)
    conn = aiohttp.TCPConnector(limit=a.conc + 8)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3 * 3600), connector=conn,
                                     trust_env=False) as sess:
        tasks = [asyncio.create_task(one(sess, url, model, r, a.effort, sem, q, stats)) for r in todo]
        t0 = time.time()
        while True:
            n = sum(t.done() for t in tasks)
            print(f'[{time.time() - t0:7.0f}s] {n}/{len(tasks)} {stats}', flush=True)
            if n == len(tasks):
                break
            await asyncio.sleep(30)
    q.put(None)
    wt.join()
    print('FINISHED', stats, flush=True)


if __name__ == '__main__':
    asyncio.run(main())
