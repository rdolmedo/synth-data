"""Source-guided queries for decontamination: for each IMO-Bench item with a named source (AnswerBench's Source column,
ProofBench's "(Modified) X"), DeepSeek writes the ORIGINAL competition statement from memory. Those texts become extra
retrieval queries (decontam_retrieve2.py), so an original that the adaptation reworded beyond lexical similarity is
still found. Output decontam/recalled.jsonl {id, original, confident}.

Usage: python3 -I decontam_recall.py [--conc 460]
"""
import argparse
import asyncio
import json
import re

import aiohttp

ROOT = '/data/aai/imobench-synth'
ENDPOINTS = '/data/aai/tbench/tasksynth/serving/sbp-analysis/endpoints.json'
PROMPT = '''The problem below was adapted from {source} (names, constants or the question may have been changed).
From memory, write the ORIGINAL problem statement as it appeared in {source}. If you do not remember it exactly,
write your best reconstruction of the original.

ADAPTED PROBLEM:
{problem}

Return ONLY a JSON object: {{"original": "the original statement", "confident": true | false}}'''


async def one(sess, url, model, r, sem):
    body = {'model': model, 'max_tokens': 16384,
            'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'high', 'drop_thinking': False},
            'messages': [{'role': 'user', 'content': PROMPT.format(source=r['source'], problem=r['problem'])}]}
    async with sem:
        for _ in range(3):
            try:
                async with sess.post(url + '/chat/completions', json=body) as resp:
                    j = await resp.json(content_type=None)
                t = j['choices'][0]['message'].get('content') or ''
                t = re.sub(r'^```(?:json)?\s*|\s*```$', '', t.strip())
                d = json.loads(t[t.find('{'):t.rfind('}') + 1])
                if d.get('original'):
                    return {'id': r['id'], 'original': d['original'], 'confident': bool(d.get('confident'))}
            except Exception:  # noqa: BLE001
                await asyncio.sleep(5)
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conc', type=int, default=460)
    a = ap.parse_args()
    ep = json.load(open(ENDPOINTS))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    rows = []
    for l in open(f'{ROOT}/test/ab.jsonl'):
        r = json.loads(l)
        if r['source'].strip():
            rows.append(r)
    for l in open(f'{ROOT}/test/pb.jsonl'):
        r = json.loads(l)
        src = re.sub(r'^\s*\((modified|translated)\)\s*', '', r['source'], flags=re.I).strip()
        if src and 'novel' not in src.lower() and 'folklore' not in src.lower():
            rows.append({**r, 'source': src})
    sem = asyncio.Semaphore(a.conc)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), trust_env=False,
                                     connector=aiohttp.TCPConnector(limit=a.conc + 8)) as sess:
        res = await asyncio.gather(*(one(sess, url, model, r, sem) for r in rows))
    with open(f'{ROOT}/decontam/recalled.jsonl', 'w') as f:
        for x in res:
            if x:
                f.write(json.dumps(x, ensure_ascii=False) + '\n')
    print(len(rows), 'items;', sum(x is not None for x in res), 'recalled;', sum(bool(x and x['confident']) for x in res), 'confident')


if __name__ == '__main__':
    asyncio.run(main())
