"""Second decontamination retrieval, adding candidate pairs the first pass (decontam_retrieve.py: top-30 pool problems
per test item) can miss. Writes decontam/pairs2.jsonl with only pairs not already in decontam/pairs.jsonl:

  via=recall   the ORIGINAL statement DeepSeek recalled for a sourced test item (decontam_recall.py) as an extra query:
               top-K pool problems per original, per signal. Two pair rows each: (test item, pool) and
               (test_id~orig, pool); the second compares the pool problem with the recalled original.
  via=deep     the first pass, deeper: top --k-forward (100) pool problems per test item (matches still appeared at
               ranks 25-30 of the first pass, so the tail goes on past 30).
  via=reverse  the other direction: for every pool problem, its top-R test items per signal, kept if the similarity is
               at least --min-sim. Catches a source outranked by 30+ similar pool problems on a crowded topic.

Same signals as the first pass (TF-IDF word 1-2 grams with LaTeX tokens; char_wb 3-5 grams).
Usage: /data/aai/venvs/m5-scicode/bin/python -I decontam_retrieve2.py [--k 30] [--k-forward 100] [--r 2] [--min-sim 0.2] [--count-only]
"""
import argparse
import collections
import json
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = '/data/aai/imobench-synth'


def vecs():
    return [('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.3, sublinear_tf=True,
                                     token_pattern=r'\\[A-Za-z]+|[A-Za-z]{2,}|\d+', max_features=2_000_000)),
            ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_df=0.3,
                                     sublinear_tf=True, max_features=3_000_000))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=30)
    ap.add_argument('--k-forward', type=int, default=100)
    ap.add_argument('--r', type=int, default=2)
    ap.add_argument('--min-sim', type=float, default=0.2)
    ap.add_argument('--count-only', action='store_true')
    a = ap.parse_args()
    pool = [json.loads(l) for l in open(f'{ROOT}/pool/candidates.jsonl')]
    test = [json.loads(l) for l in open(f'{ROOT}/test/ab.jsonl')] + [json.loads(l) for l in open(f'{ROOT}/test/pb.jsonl')]
    rec = {}
    if os.path.exists(f'{ROOT}/decontam/recalled.jsonl'):
        for l in open(f'{ROOT}/decontam/recalled.jsonl'):
            x = json.loads(l)
            rec[x['id']] = x['original']
    old = {(p['test_id'], p['pool_id']) for p in map(json.loads, open(f'{ROOT}/decontam/pairs.jsonl'))}
    P = [r['problem'] for r in pool]
    T = [r['problem'] for r in test]
    O_ids = [t['id'] for t in test if t['id'] in rec]
    O = [rec[i] for i in O_ids]
    new = {}

    def add(tid, pid, via, name, s):
        if (tid, pid) in old:
            return
        new.setdefault((tid, pid), {'test_id': tid, 'pool_id': pid, 'via': via})[f'sim_{name}'] = round(float(s), 4)

    for name, vec in vecs():
        vec.fit(P + T + O)
        Xp, Xt = vec.transform(P), vec.transform(T)
        if O:
            Xo = vec.transform(O)
            for s in range(0, len(O), 20):
                S = (Xo[s:s + 20] @ Xp.T).toarray()
                idx = np.argpartition(-S, a.k, axis=1)[:, :a.k]
                for r, row in enumerate(idx):
                    for j in row:
                        add(O_ids[s + r], pool[j]['id'], 'recall', name, S[r, j])
                        add(O_ids[s + r] + '~orig', pool[j]['id'], 'recall', name, S[r, j])
        for s in range(0, len(T), 20):
            S = (Xt[s:s + 20] @ Xp.T).toarray()
            idx = np.argpartition(-S, a.k_forward, axis=1)[:, :a.k_forward]
            for r, row in enumerate(idx):
                for j in row:
                    add(test[s + r]['id'], pool[j]['id'], 'deep', name, S[r, j])
        XtT = Xt.T.tocsc()
        for s in range(0, len(P), 20000):
            S = (Xp[s:s + 20000] @ XtT).toarray()
            idx = np.argpartition(-S, a.r, axis=1)[:, :a.r]
            for r, row in enumerate(idx):
                for j in row:
                    if S[r, j] >= a.min_sim:
                        add(test[j]['id'], pool[s + r]['id'], 'reverse', name, S[r, j])
        print(name, 'done', len(new), flush=True)
    c = collections.Counter(v['via'] for v in new.values())
    print('new pairs', len(new), dict(c))
    if not a.count_only:
        with open(f'{ROOT}/decontam/pairs2.jsonl', 'w') as f:
            for v in new.values():
                f.write(json.dumps(v) + '\n')


if __name__ == '__main__':
    main()
