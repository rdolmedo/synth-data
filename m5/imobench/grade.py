"""Answer equivalence with IMO-Bench's AnswerAutoGrader prompt (paper appendix A.5, as Marin uses it; text in
answer_grader_prompt.txt), judged by DeepSeek. Analysis only (pilot accuracy, the recall probe's remembered answers);
no production filter uses it.

Input rows {"id", "problem", "candidate", "reference"} -> OUT {"id", "correct": true|false|null}.
Usage: python3 -I grade.py --data rows.jsonl --out out.jsonl [--conc 300] [--thinking]
"""
import argparse
import asyncio
import json
import os
import re

import aiohttp

ENDPOINTS = '/data/aai/tbench/tasksynth/serving/sbp-analysis/endpoints.json'
TEMPLATE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'answer_grader_prompt.txt')).read()


def prompt(r):
    return (TEMPLATE.replace('{question}', r['problem']).replace('{candidate}', r['candidate'] or '(no answer)')
            .replace('{reference}', r['reference']))


async def one(sess, url, model, r, sem, thinking):
    kw = {'thinking': True, 'reasoning_effort': 'high', 'drop_thinking': False} if thinking else {'thinking': False}
    body = {'model': model, 'max_tokens': 16384 if thinking else 4096, 'temperature': 0.0, 'chat_template_kwargs': kw,
            'messages': [{'role': 'user', 'content': prompt(r)}]}
    async with sem:
        for attempt in range(3):
            try:
                async with sess.post(url + '/chat/completions', json=body) as resp:
                    j = await resp.json(content_type=None)
                txt = j['choices'][0]['message'].get('content') or ''
                m = re.findall(r'\\boxed\{(Correct|Incorrect)\}', txt)
                if m:
                    return {'id': r['id'], 'correct': m[-1] == 'Correct'}
            except Exception:  # noqa: BLE001
                await asyncio.sleep(5)
        return {'id': r['id'], 'correct': None}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--conc', type=int, default=300)
    ap.add_argument('--thinking', action='store_true')
    a = ap.parse_args()
    ep = json.load(open(ENDPOINTS))
    url, model = ep['urls'][0].rstrip('/'), ep['served_name']
    rows = [json.loads(l) for l in open(a.data)]
    sem = asyncio.Semaphore(a.conc)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), trust_env=False,
                                     connector=aiohttp.TCPConnector(limit=a.conc + 8)) as sess:
        res = await asyncio.gather(*(one(sess, url, model, r, sem, a.thinking) for r in rows))
    with open(a.out, 'w') as f:
        for x in res:
            f.write(json.dumps(x) + '\n')
    print('graded', len(res), 'correct', sum(x['correct'] is True for x in res), 'unparsed', sum(x['correct'] is None for x in res))


if __name__ == '__main__':
    asyncio.run(main())
