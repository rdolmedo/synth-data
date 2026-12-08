"""Stage 2: DeepSeek writes the addendum for each paper (single turn), or skips an unsuitable paper.

A task is the paper plus this addendum plus the official PaperBench Code-Dev instructions. No rubric (training data
only, problems only). The style guide is the only benchmark-derived text in the prompt; PaperBench's papers, addenda
and rubrics never enter it.

Usage: python -m task_synthesis.paperbench.author --papers DIR --ids ids.txt --out ROUND_DIR [--servers a,b]
"""
import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path

import httpx

SERVING = Path('/data/aai/tbench/tasksynth/serving')
POOL = Path('/data/aai/tbench/tasksynth/ds-pool.json')   # shared servers rotate; ds keeps this list current
STYLE = Path('/data/aai/paperbench-synth/style/STYLE_GUIDE.md')
# Length buckets fitted to the 20 test addenda: 5 under 200 words, 11 at 200-700, 4 over 700.
BUCKETS = [('short', '60-200 words', 0.25), ('medium', '200-700 words', 0.55), ('long', '700-2,000 words', 0.20)]
# Form fitted to the same 20: 12 use markdown headers, 8 are plain bullets or paragraphs (r1: 100% had headers).
FORMS = [('headers', 'Organise it under a few short markdown headers.', 0.6),
         ('plain', 'Do NOT use markdown headers: write a few plain paragraphs and/or one flat bullet list.', 0.4)]

SYSTEM = """You prepare paper-replication tasks. Someone will be given a machine-learning research paper and asked to \
re-implement its core contributions from scratch: the methods, the experimental setup and the evaluation code for the \
experiments described in the main text. Experiments that appear only in the appendix are out of scope by default. They \
may not look at the paper's own code. Along with the paper they receive a short addendum written by the paper's \
authors. You write that addendum.

{style}"""

USER = """Below is the paper, converted from its LaTeX source (figures are placeholders; their captions are kept).

First decide whether the paper suits a replication task. It suits one when its main text describes a method or system \
that can be implemented in code together with experiments that evaluate it. Skip it (SKIP) when the main text has no \
such core: a purely theoretical paper, a survey or position paper, a paper whose contribution is only a dataset or \
benchmark collected by hand, or a conversion so broken that the method cannot be read. Large compute or large datasets \
are NOT a reason to skip: use the addendum to put such experiments out of scope.

If it suits, write the addendum. Write as the authors, who know details the paper leaves out: where the paper is \
silent or ambiguous on something a re-implementer needs, state a concrete, sensible choice as a fact, consistent with \
everything in the paper. Only state a correction if the paper itself is inconsistent (for example the appendix \
disagrees with the main text). Never mention or link the paper's own code repository.

Scope: put out of scope only whole results, each named precisely (a figure, a table, a section, a baseline's own \
re-implementation, an experiment on one very large dataset, a hardware-specific timing or memory measurement, \
qualitative examples). Never ask for a reduced-scale, shorter or smaller version of an experiment, and never restrict \
an experiment to a subset of its settings, environments, datasets or seeds: whatever stays in scope is replicated as \
the paper describes it.

Target length: {bucket} (follow the paper's real needs within that range). Form: {form}

Answer in exactly this format:
<decision>SUITABLE or SKIP</decision>
<reason>one sentence</reason>
<addendum>
...markdown addendum (empty if SKIP)...
</addendum>

<paper>
{paper}
</paper>"""


def endpoint(name):
    d = json.loads((SERVING / name / 'endpoints.json').read_text())
    if time.time() - float(d['updated_at']) > 120:
        raise RuntimeError(f'{name}: endpoints.json stale')
    return d['urls'][0], d['served_name'], d['request']['overrides']


def live_servers():
    """Pool members with a fresh endpoints.json, re-read on every call."""
    p = json.loads(POOL.read_text())
    reg = Path(p.get('registry', SERVING))
    out = []
    for n in p['names']:
        try:
            d = json.loads((reg / n / 'endpoints.json').read_text())
            if time.time() - float(d['updated_at']) <= 120:
                out.append(n)
        except (OSError, ValueError, KeyError):
            continue
    return out


async def waiting(client, url):
    try:
        r = await client.get(url.rsplit('/v1', 1)[0] + '/metrics', timeout=10)
        return sum(float(l.split()[-1]) for l in r.text.splitlines() if l.startswith('vllm:num_requests_waiting'))
    except (httpx.HTTPError, ValueError):
        return 0.0


def parse(text):
    def tag(t):
        m = re.search(rf'<{t}>(.*?)</{t}>', text, re.S)
        return m.group(1).strip() if m else None
    return tag('decision'), tag('reason'), tag('addendum')


async def one(client, sem, servers, pid, papers, out, rng):
    dst = out / 'authored' / f'{pid}.json'
    if dst.exists() and dst.stat().st_size > 0:
        return json.loads(dst.read_text())
    paper = (papers / pid / 'paper.md').read_text()
    bucket = rng.choices(BUCKETS, weights=[b[2] for b in BUCKETS])[0]
    form = rng.choices(FORMS, weights=[f[2] for f in FORMS])[0]
    style = STYLE.read_text()
    msgs = [{'role': 'system', 'content': SYSTEM.format(style=style)},
            {'role': 'user', 'content': USER.format(bucket=f'{bucket[0]} ({bucket[1]})', form=form[1], paper=paper)}]
    async with sem:
        for attempt in range(4):
            live = live_servers() if servers == ['pool'] else servers
            if not live:
                await asyncio.sleep(60)
                continue
            name = live[(sum(map(ord, pid)) + attempt) % len(live)]
            try:
                url, model, ov = endpoint(name)
                while await waiting(client, url) > 0:
                    await asyncio.sleep(30)
                t0 = time.time()
                body = {'model': model, 'messages': msgs, 'max_tokens': 60000, **ov}
                r = await client.post(url + '/chat/completions', json=body, timeout=7200)
                r.raise_for_status()
                j = r.json()
                msg = j['choices'][0]['message']
                decision, reason, addendum = parse(msg.get('content') or '')
                rec = {'paper_id': pid, 'server': name, 'bucket': bucket[0], 'form': form[0], 'prompt_version': 2,
                       'decision': decision, 'reason': reason,
                       'addendum': addendum, 'finish_reason': j['choices'][0].get('finish_reason'),
                       'usage': j.get('usage'), 'seconds': round(time.time() - t0, 1),
                       'reasoning_chars': len(msg.get('reasoning_content') or msg.get('reasoning') or ''),
                       'raw_content': None if decision else (msg.get('content') or '')[-4000:]}
                tmp = dst.with_suffix('.json.tmp')
                tmp.write_text(json.dumps(rec, indent=1))
                tmp.replace(dst)
                return rec
            except (httpx.HTTPError, KeyError, RuntimeError) as e:
                print(f'{pid} attempt {attempt}: {type(e).__name__}: {str(e)[:200]}', flush=True)
                await asyncio.sleep(30 * (attempt + 1))
    return {'paper_id': pid, 'decision': None, 'error': 'all attempts failed'}


async def amain(a):
    out = Path(a.out)
    (out / 'authored').mkdir(parents=True, exist_ok=True)
    ids = [x.strip() for x in open(a.ids) if x.strip()]
    rng = random.Random(a.seed)
    servers = a.servers.split(',')
    sem = asyncio.Semaphore(a.inflight)
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=a.inflight + 8)) as client:
        recs = await asyncio.gather(*(one(client, sem, servers, pid, Path(a.papers), out, random.Random(f'{a.seed}-{pid}'))
                                      for pid in ids))
    summary = {'n': len(recs), 'suitable': sum(r.get('decision') == 'SUITABLE' for r in recs),
               'skip': sum(r.get('decision') == 'SKIP' for r in recs),
               'failed': sum(r.get('decision') not in ('SUITABLE', 'SKIP') for r in recs)}
    (out / 'author_summary.json').write_text(json.dumps(summary, indent=1))
    print(summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--papers', required=True)
    ap.add_argument('--ids', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--servers', default='pool', help="'pool' = follow ds-pool.json, or a comma list")
    ap.add_argument('--inflight', type=int, default=64)
    ap.add_argument('--seed', default='r1')
    asyncio.run(amain(ap.parse_args()))


if __name__ == '__main__':
    main()
