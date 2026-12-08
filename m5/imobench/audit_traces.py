"""Contamination audit, trace text: does any assistant text (reasoning + content) in the records reproduce an IMO-Bench
problem, or the original competition problem an item was adapted from (recalled originals), e.g. a model reciting
"this is ISL 2004 C1: ..." while working on a related seed? Word 13-grams (lower-cased, LaTeX commands stripped).
Boilerplate grams (also present in >= 3 pool problem statements) are ignored.
Writes decontam/audit_traces.jsonl {id, test_id, n_shared, examples}; prints a summary.

Usage: python3 -I audit_traces.py [--workers 32]
"""
import argparse
import collections
import concurrent.futures as cf
import json
import re

ROOT = '/data/aai/imobench-synth'
N = 13
G = {}


def toks(text):
    return re.findall(r'[a-z0-9]+', re.sub(r'\\[A-Za-z]+', ' ', (text or '').lower()))


def grams(text):
    w = toks(text)
    return {' '.join(w[i:i + N]) for i in range(len(w) - N + 1)}


def init(gmap):
    G.update(gmap)


def scan(line):
    r = json.loads(line)
    hits = collections.defaultdict(list)
    for m, w in zip(r['messages'], r['weights']):
        if not w:
            continue
        for part in (m.get('reasoning_content'), m.get('content')):
            ws = toks(part)
            for i in range(len(ws) - N + 1):
                g = ' '.join(ws[i:i + N])
                for t in G.get(g, ()):
                    hits[t].append(g)
    return [{'id': r['id'], 'test_id': t, 'n_shared': len(set(gs)), 'examples': sorted(set(gs))[:3]} for t, gs in hits.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    src = {}
    for fn in ('ab', 'pb'):
        for l in open(f'{ROOT}/test/{fn}.jsonl'):
            x = json.loads(l)
            src[x['id']] = x['problem']
    for l in open(f'{ROOT}/decontam/recalled.jsonl'):
        x = json.loads(l)
        src[x['id'] + '~orig'] = x['original']
    gmap = collections.defaultdict(list)
    for t, text in src.items():
        for g in grams(text):
            gmap[g].append(t)
    # boilerplate: grams present in >= 3 pool statements
    cnt = collections.Counter()
    for l in open(f'{ROOT}/pool/candidates.jsonl'):
        p = json.loads(l)['problem']
        for g in grams(p) & gmap.keys():
            cnt[g] += 1
    boiler = {g for g, c in cnt.items() if c >= 3}
    gmap = {g: ts for g, ts in gmap.items() if g not in boiler}
    print('test/original grams', len(gmap), 'boilerplate dropped', len(boiler), flush=True)
    lines = []
    for h in ('imo_answer', 'imo_proof'):
        lines += open(f'{ROOT}/records/{h}.jsonl').read().splitlines()
    out = []
    with cf.ProcessPoolExecutor(a.workers, initializer=init, initargs=(gmap,)) as ex:
        for res in ex.map(scan, lines, chunksize=32):
            out += res
    with open(f'{ROOT}/decontam/audit_traces.jsonl', 'w') as f:
        for x in sorted(out, key=lambda x: -x['n_shared']):
            f.write(json.dumps(x) + '\n')
    c = collections.Counter(min(x['n_shared'], 10) for x in out)
    print('records', len(lines), 'record-item hits', len(out), 'records with a hit', len({x['id'] for x in out}),
          'n_shared histogram (10 = 10+)', sorted(c.items()))


if __name__ == '__main__':
    main()
