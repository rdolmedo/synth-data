"""Candidate (test item, pool problem) pairs for decontamination: for each of the 460 IMO-Bench items, the top-K pool
problems under two TF-IDF signals (word 1-2 grams incl. LaTeX tokens; character 3-5 grams), unioned. A DeepSeek
same-problem check (decontam_judge.py) then decides each pair.

Usage: /data/aai/venvs/m5-scicode/bin/python -I decontam_retrieve.py [--k 30]
"""
import argparse
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = '/data/aai/imobench-synth'


def topk(Xt, Xp, k):
    S = (Xt @ Xp.T).toarray() if hasattr(Xt @ Xp.T, 'toarray') else Xt @ Xp.T
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    return idx, np.take_along_axis(S, idx, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=30)
    a = ap.parse_args()
    pool = [json.loads(l) for l in open(f'{ROOT}/pool/candidates.jsonl')]
    test = [json.loads(l) for l in open(f'{ROOT}/test/ab.jsonl')] + [json.loads(l) for l in open(f'{ROOT}/test/pb.jsonl')]
    P = [r['problem'] for r in pool]
    T = [r['problem'] for r in test]
    pairs = {}
    for name, vec in [('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.3, sublinear_tf=True,
                                               token_pattern=r'\\[A-Za-z]+|[A-Za-z]{2,}|\d+', max_features=2_000_000)),
                      ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, max_df=0.3,
                                               sublinear_tf=True, max_features=3_000_000))]:
        vec.fit(P + T)
        Xp, Xt = vec.transform(P), vec.transform(T)
        for s in range(0, len(T), 20):   # 20 test rows at a time: dense 20 x 254k
            S = (Xt[s:s + 20] @ Xp.T).toarray()
            idx = np.argpartition(-S, a.k, axis=1)[:, :a.k]
            for r, row in enumerate(idx):
                ti = s + r
                for j in row:
                    key = (test[ti]['id'], pool[j]['id'])
                    pairs.setdefault(key, {'test_id': test[ti]['id'], 'pool_id': pool[j]['id']})[f'sim_{name}'] = round(float(S[r, j]), 4)
        print(name, 'done', len(pairs), flush=True)
    with open(f'{ROOT}/decontam/pairs.jsonl', 'w') as f:
        for v in pairs.values():
            f.write(json.dumps(v) + '\n')
    sims = np.array([max(v.get('sim_word', 0), v.get('sim_char', 0)) for v in pairs.values()])
    print(len(pairs), 'pairs; max-sim quantiles', np.quantile(sims, [.5, .9, .99]).round(3))


if __name__ == '__main__':
    main()
