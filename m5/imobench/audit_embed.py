"""Contamination audit, semantic retrieval: a signal independent of the TF-IDF passes. bge-small-en-v1.5 (CLS
pooling, normalized) embeds every problem used in the records, the 460 IMO-Bench problems and the recalled originals.
Candidate pairs: per test item (and per recalled original, mapped to its item), the top --k used problems; per used
problem, its top --r test items. Pairs already judged (decontam/verdicts.jsonl, audit files) are skipped.
Writes decontam/audit_pairs_A.jsonl {test_id, pool_id, audit: 'embed', cos}.

Usage: /data/aai/venvs/qwen35sft/bin/python -I audit_embed.py [--k 20] [--r 2]
"""
import argparse
import glob
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = '/data/aai/imobench-synth'
MODEL = '/data/aai/models/bge-small-en-v1.5'


def embed(texts, tok, model, bs=128):
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors='pt')
            h = model(**b).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(h, dim=-1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--r', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(32)
    used = {}
    for h in ('imo_answer', 'imo_proof'):
        for l in open(f'{ROOT}/records/{h}.jsonl'):
            r = json.loads(l)
            used.setdefault(r['source_record'], r['messages'][0]['content'])
    test = {}
    for fn in ('ab', 'pb'):
        for l in open(f'{ROOT}/test/{fn}.jsonl'):
            x = json.loads(l)
            test[x['id']] = x['problem']
    orig = {}
    for l in open(f'{ROOT}/decontam/recalled.jsonl'):
        x = json.loads(l)
        orig[x['id']] = x['original']
    done = set()
    for p in [f'{ROOT}/decontam/verdicts.jsonl'] + glob.glob(f'{ROOT}/decontam/audit_verdicts_*.jsonl') + glob.glob(f'{ROOT}/decontam/audit_pairs_B.jsonl'):
        for l in open(p):
            x = json.loads(l)
            done.add((x['test_id'].removesuffix('~orig'), x['pool_id']))
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    U = list(used)
    EU = embed([used[u] for u in U], tok, model)
    T = list(test)
    ET = embed([test[t] for t in T], tok, model)
    O = list(orig)
    EO = embed([orig[o] for o in O], tok, model)
    pairs = {}

    def add(t, u, c):
        if (t, u) not in done and ((t, u) not in pairs or pairs[(t, u)]['cos'] < c):
            pairs[(t, u)] = {'test_id': t, 'pool_id': u, 'audit': 'embed', 'cos': round(float(c), 4)}
    for ids, E in ((T, ET), (O, EO)):
        S = E @ EU.T
        idx = np.argpartition(-S, a.k, axis=1)[:, :a.k]
        for i, row in enumerate(idx):
            for j in row:
                add(ids[i], U[j], S[i, j])
    S = EU @ ET.T
    idx = np.argpartition(-S, a.r, axis=1)[:, :a.r]
    for i, row in enumerate(idx):
        for j in row:
            add(T[j], U[i], S[i, j])
    best = (EU @ ET.T).max(1)
    print('used problems', len(U), 'max cos to any test item: p50 %.3f p99 %.3f max %.3f' % (np.median(best), np.quantile(best, .99), best.max()))
    with open(f'{ROOT}/decontam/audit_pairs_A.jsonl', 'w') as f:
        for p in sorted(pairs.values(), key=lambda x: -x['cos']):
            f.write(json.dumps(p) + '\n')
    print('new pairs', len(pairs))


if __name__ == '__main__':
    main()
