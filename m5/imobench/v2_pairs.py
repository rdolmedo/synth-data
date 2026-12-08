"""Contamination check v2, stage 2: candidate pairs for every problem in the records (used) and every spare problem a
top-up could draw on (spare), against the 460 IMO-Bench items and the recalled original statements (test_id~orig).

v1 gaps this closes (audit 12-03):
- top-K saturation: a famous problem has dozens of copies in the pool, so the top 30 for its recalled original held
  only blocked copies and the copy we used sat lower. Here retrieval runs over used+spare only (26k problems), so blocked
  copies take no slots, and K is larger.
- lexical-only retrieval: adds bge-small embeddings.
- near-duplicates of blocked problems: any used/spare problem with char-TF-IDF cosine >= --dup to a blocked problem is
  paired with that problem's test items.
Routes: per query (test item or original) the top --k targets by word TF-IDF, char TF-IDF and embedding; per target the
top --r queries by each; near-dups of blocked problems; every pair judged before (v1 verdicts, audits A and B).
Writes decontam/v2/pairs.jsonl {test_id, pool_id, via: [...], word, char, emb}.

Usage: /data/aai/venvs/m5-scicode/bin/python -I v2_pairs.py [--k 100] [--r 3] [--dup 0.8]
"""
import argparse
import collections
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = '/data/aai/imobench-synth'
D = f'{ROOT}/decontam/v2'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=100)
    ap.add_argument('--r', type=int, default=3)
    ap.add_argument('--dup', type=float, default=0.8)
    a = ap.parse_args()
    T = json.load(open(f'{D}/texts.json'))
    X = list(T['used']) + list(T['spare'])
    Xt = [T['used'].get(i) or T['spare'][i] for i in X]
    Q = list(T['test']) + list(T['orig'])
    Qt = [T['test'].get(q) or T['orig'][q] for q in Q]
    B = list(T['blocked'])
    Bt = [T['blocked'][b] for b in B]
    E = {g: np.load(f'{D}/emb_{g}.npy') for g in ('used', 'spare', 'test', 'orig')}
    ids = {g: json.load(open(f'{D}/ids_{g}.json')) for g in ('used', 'spare', 'test', 'orig')}
    assert ids['used'] + ids['spare'] == X and ids['test'] + ids['orig'] == Q
    sims = {}
    for name, vec in (('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.3, sublinear_tf=True,
                                               token_pattern=r'\\[A-Za-z]+|[A-Za-z]{2,}|\d+')),
                      ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, max_df=0.3,
                                               sublinear_tf=True))):
        M = vec.fit_transform(Xt + Qt + Bt)
        MX, MQ, MB = M[:len(X)], M[len(X):len(X) + len(Q)], M[len(X) + len(Q):]
        sims[name] = (MQ @ MX.T).toarray()
        if name == 'char':
            dupS = (MX @ MB.T).toarray()
        print(name, 'done', flush=True)
    sims['emb'] = np.concatenate([E['test'], E['orig']]) @ np.concatenate([E['used'], E['spare']]).T
    pairs = {}

    def add(q, x, via):
        p = pairs.setdefault((q, x), {'test_id': q, 'pool_id': x, 'via': set()})
        p['via'].add(via)
    for name, S in sims.items():
        top = np.argpartition(-S, a.k, axis=1)[:, :a.k]
        for qi, row in enumerate(top):
            for xi in row:
                add(Q[qi], X[xi], f'fwd_{name}')
        rev = np.argpartition(-S, a.r, axis=0)[:a.r, :]
        for xi in range(len(X)):
            for qi in rev[:, xi]:
                add(Q[qi], X[xi], f'rev_{name}')
    # near-duplicates of blocked problems inherit the blocked problem's test items
    v1 = collections.defaultdict(set)
    for l in open(f'{ROOT}/decontam/verdicts.jsonl'):
        x = json.loads(l)
        if x['verdict'] == 'same' or (x['verdict'] == 'modified' and not x['test_id'].endswith('~orig')):
            v1[x['pool_id']].add(x['test_id'])
    nd = 0
    for xi, bi in zip(*np.nonzero(dupS >= a.dup)):
        for q in v1.get(B[bi], ()):
            add(q, X[xi], 'dup_of_blocked')
            nd += 1
    # every pair judged before
    Xs = set(X)
    for fn in ('verdicts.jsonl', 'audit_verdicts_A.jsonl', 'audit_verdicts_B.jsonl'):
        for l in open(f'{ROOT}/decontam/{fn}'):
            x = json.loads(l)
            if x['pool_id'] in Xs:
                add(x['test_id'], x['pool_id'], 'judged_before')
    qi_of = {q: i for i, q in enumerate(Q)}
    xi_of = {x: i for i, x in enumerate(X)}
    with open(f'{D}/pairs.jsonl', 'w') as f:
        for (q, x), p in pairs.items():
            i, j = qi_of.get(q), xi_of[x]
            row = {'test_id': q, 'pool_id': x, 'via': sorted(p['via'])}
            if i is not None:
                row |= {n: round(float(sims[n][i, j]), 4) for n in sims}
            f.write(json.dumps(row) + '\n')
    c = collections.Counter(v for p in pairs.values() for v in p['via'])
    print('pairs', len(pairs), 'targets', len({x for _, x in pairs}), 'near-dup pairs', nd, dict(c))


if __name__ == '__main__':
    main()
