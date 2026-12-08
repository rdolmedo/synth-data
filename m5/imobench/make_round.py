"""Assemble a pilot round: seeds (normalized, usable, first N per quota cell in the selector's order) and, as an
analysis-only reference group, IMO-Bench items (never trained on; kept in ROUND/ref/, mode 700).

  ROUND/seeds.jsonl      {id, problem, suite, category, level, reference, group: seed, ...}
  ROUND/ref/refs.jsonl   {id, problem, suite, category, level, reference, group: ref}
  ROUND/probe_input.jsonl  both groups, for prep.py probe

Usage: python3 -I make_round.py --round DIR --n 120 [--ab-refs 100]
"""
import argparse
import collections
import json
import os
import random

ROOT = '/data/aai/imobench-synth'
CATMAP = {'Algebra': 'algebra', 'Combinatorics': 'combinatorics', 'Geometry': 'geometry', 'Number theory': 'number_theory'}
PB_LEVEL = {'pre-IMO': 'pre_imo', 'IMO-easy': 'imo_easy', 'IMO-medium': 'imo_medium', 'IMO-hard': 'imo_hard'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', required=True)
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--ab-refs', type=int, default=100)
    a = ap.parse_args()
    R = a.round
    norm = {}
    for l in open(f'{R}/normalized.jsonl'):
        r = json.loads(l)
        norm.setdefault(r['id'], r)
    seeds = []
    for head in ('imo_answer', 'imo_proof'):
        cand = [json.loads(l) for l in open(f'{R}/{head}.candidates.jsonl')]
        # quota per cell = the selector's quota: recover it from the oversampled counts (round(k * over) >= k)
        cells = collections.OrderedDict()
        for r in cand:
            cells.setdefault(r['quota_cell'], []).append(r)
        total = sum(len(v) for v in cells.values())
        for cell, rows in cells.items():
            k = max(1, round(len(rows) * a.n / total))
            ok = [r for r in rows if norm.get(r['id'], {}).get('usable') and norm[r['id']].get('problem', '').strip()]
            for r in ok[:k]:
                seeds.append({**{x: r[x] for x in ('id', 'suite', 'category', 'level', 'source', 'quota_cell')},
                              'problem': norm[r['id']]['problem'].strip(), 'raw_problem': r['problem'],
                              'reference': r['answer'] if r['answer'] not in ('proof', 'notfound') else '',
                              'group': 'seed'})
    with open(f'{R}/seeds.jsonl', 'w') as f:
        for r in seeds:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    lab = {}
    for l in open(f'{ROOT}/test/labels_none/labels.jsonl'):
        x = json.loads(l)
        lab.setdefault(x['id'], x['label'])
    ab = [json.loads(l) for l in open(f'{ROOT}/test/ab.jsonl')]
    rng = random.Random(0)
    refs = []
    per = a.ab_refs // 4
    for cat in CATMAP:
        rows = [r for r in ab if r['category'] == cat]
        rng.shuffle(rows)
        for r in rows[:per]:
            refs.append({'id': r['id'], 'problem': r['problem'], 'suite': 'imo_answer', 'category': CATMAP[cat],
                         'level': lab.get(r['id'], {}).get('level'), 'reference': r['answer'], 'group': 'ref'})
    for l in open(f'{ROOT}/test/pb.jsonl'):
        r = json.loads(l)
        refs.append({'id': r['id'], 'problem': r['problem'], 'suite': 'imo_proof', 'category': CATMAP[r['category']],
                     'level': PB_LEVEL[r['level_true']], 'reference': r['answer'], 'group': 'ref'})
    os.makedirs(f'{R}/ref', exist_ok=True)
    os.chmod(f'{R}/ref', 0o700)
    with open(f'{R}/ref/refs.jsonl', 'w') as f:
        for r in refs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(f'{R}/ref/probe_input.jsonl', 'w') as f:
        for r in seeds + refs:
            f.write(json.dumps({'id': r['id'], 'problem': r['problem']}, ensure_ascii=False) + '\n')
    c = collections.Counter((r['group'], r['suite']) for r in seeds + refs)
    print(dict(c))
    print('seed cells', collections.Counter((r['suite'], r['quota_cell']) for r in seeds))


if __name__ == '__main__':
    main()
