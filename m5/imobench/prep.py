"""Two cheap DeepSeek (no thinking) passes over problem rows {"id", "problem", "answer"?}:

  normalize: strip numbering, source/competition tags, years, point values, author credits, markup, hints and any
             included answer or solution, keeping every mathematical statement verbatim; or reject the statement as
             unusable (missing formula/figure, not a problem, several problems, placeholders, not mathematics).
             -> OUT/normalized.jsonl {id, usable, reason, problem}
  probe:     recognition probe for the recall check: does DeepSeek recognize the problem, name a source, remember
             the answer? -> OUT/probe.jsonl {id, recognized, source, remembered_answer, confidence}

Usage: python3 -I prep.py normalize|probe --data rows.jsonl --out DIR [--conc 600]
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

ENDPOINTS = '/data/aai/tbench/tasksynth/serving/sbp-analysis/endpoints.json'

NORMALIZE = '''Below is a competition math problem scraped from the web. Produce the clean problem statement exactly as a
contestant would receive it.

Remove: problem numbers and labels (e.g. "10.", "Problem 3", "A4", "(BRA 1)"), competition names, years, round or
grade labels, point values, author credits ("Proposed by ..."), forum markup, headers, hints, and any answer or
solution text that is included. Keep every mathematical statement, formula, condition and question verbatim (fix
only obvious markup or spacing glitches). Do not add, rephrase or solve anything.

Mark it unusable if: a formula, table or figure it depends on is missing; it is a solution or fragment rather than a
problem; it contains several unrelated problems; it has placeholders like "param 1"; or it is not a mathematics
problem.

PROBLEM:
{p}

Return ONLY a JSON object: {{"usable": true | false, "reason": "short; empty if usable", "problem": "the clean statement (empty if unusable)"}}'''

PROBE = '''Do you recognize this specific problem from a math competition, a problem collection or another known
source?

PROBLEM:
{p}

Answer from memory only; do not solve it. Return ONLY a JSON object:
{{"recognized": true | false, "source": "competition and year, or null", "remembered_answer": "the final answer you remember, or null", "confidence": 0.0-1.0}}'''


def parse(text, need):
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', (text or '').strip())
    i, j = t.find('{'), t.rfind('}')
    try:
        d = json.loads(t[i:j + 1])
    except (ValueError, json.JSONDecodeError):
        return None
    return d if need <= set(d) else None


def writer(path, q):
    with open(path, 'a') as f:
        while True:
            row = q.get()
            if row is None:
                return
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()


async def one(sess, url, model, mode, rec, sem, q, stats):
    tmpl, need, mt = (NORMALIZE, {'usable', 'problem'}, 4096) if mode == 'normalize' else (PROBE, {'recognized'}, 512)
    body = {'model': model, 'max_tokens': mt, 'temperature': 0.0, 'chat_template_kwargs': {'thinking': False},
            'messages': [{'role': 'user', 'content': tmpl.format(p=rec['problem'])}]}
    async with sem:
        for attempt in range(3):
            try:
                async with sess.post(url + '/chat/completions', json=body) as r:
                    j = await r.json(content_type=None)
                if r.status != 200:
                    raise RuntimeError(f'HTTP {r.status}: {str(j)[:200]}')
                d = parse(j['choices'][0]['message'].get('content'), need)
                if d is None:
                    stats['bad'] += 1
                    continue
                q.put({'id': rec['id'], **d})
                stats['ok'] += 1
                return
            except Exception as e:  # noqa: BLE001
                stats['err'] += 1
                print(f"[warn] {rec['id']} {e}", file=sys.stderr, flush=True)
                await asyncio.sleep(5 + 10 * attempt)
        stats['failed'] += 1


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['normalize', 'probe'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--conc', type=int, default=600)
    ap.add_argument('--endpoints', default=ENDPOINTS)
    a = ap.parse_args()
    ep = json.load(open(a.endpoints))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{'normalized' if a.mode == 'normalize' else 'probe'}.jsonl")
    done = {json.loads(l)['id'] for l in open(path)} if os.path.exists(path) else set()
    rows = [r for r in (json.loads(l) for l in open(a.data)) if r['id'] not in done]
    print(f'{a.mode}: {len(rows)} to do ({len(done)} done)', flush=True)
    stats = {'ok': 0, 'bad': 0, 'err': 0, 'failed': 0}
    q = queue.Queue()
    wt = threading.Thread(target=writer, args=(path, q), daemon=True)
    wt.start()
    sem = asyncio.Semaphore(a.conc)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     connector=aiohttp.TCPConnector(limit=a.conc + 8), trust_env=False) as sess:
        tasks = [asyncio.create_task(one(sess, url, model, a.mode, r, sem, q, stats)) for r in rows]
        t0 = time.time()
        while True:
            n = sum(t.done() for t in tasks)
            print(f'[{time.time() - t0:6.0f}s] {n}/{len(tasks)} {stats}', flush=True)
            if n == len(tasks):
                break
            await asyncio.sleep(15)
    q.put(None)
    wt.join()
    print('FINISHED', stats, flush=True)


if __name__ == '__main__':
    asyncio.run(main())
