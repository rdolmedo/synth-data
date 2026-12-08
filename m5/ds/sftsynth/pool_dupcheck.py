"""New tasks vs m5ds-full's tasks of the same source: near-verbatim duplicates (disjointness check).
Flags a new task when its best pool match has TF-IDF (word 1-2 gram) cosine >= 0.85 or word 8-gram containment >= 0.5
(share of the new text's 8-grams found in that pool text). Writes OUT/<source>-dups.json (flagged ids + scores) and a
histogram of best-match cosines.  python pool_dupcheck.py --out DIR"""
import argparse, glob, json, re, collections
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

S = Path('/data/aai/sftsynth')
M5 = Path('/data/aai/m5')

def rows(p):
    for l in open(p):
        if l.strip():
            try: yield json.loads(l)
            except ValueError: pass

def grams(t, n=8):
    w = re.findall(r'\w+', t.lower()); return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}

def fed(source):
    ids = set()
    for d in S.glob('tasks/*'):
        f = d / {'hle': 'hle.jsonl', 'critpt': 'critpt.txt'}[source]
        if not f.exists(): continue
        if source == 'hle': ids |= {json.loads(l)['rid'].split(':', 1)[1] for l in open(f)}
        else: ids |= set(f.read_text().split())
    return ids

def texts(source):
    pool_ids = ({json.loads(l)['rid'].split(':', 1)[1] for l in open('/data/aai/m5ds/tasks/hle.jsonl')} if source == 'hle'
                else set(open('/data/aai/m5ds/tasks/critpt.txt').read().split()))
    new_ids, pool, new = fed(source), {}, {}
    if source == 'hle':
        files = glob.glob(str(M5 / 'hle/production/problems/b*.jsonl')) + glob.glob(str(S / 'hle/gen/problems/b*.jsonl'))
        for f in files:
            for p in rows(f):
                if p.get('question'):
                    (pool if p['id'] in pool_ids else new if p['id'] in new_ids else {})[p['id']] = p['question']
    else:
        files = [M5 / 'critpt/gen/pilot/problems.jsonl', M5 / 'critpt/gen/prod1/problems.jsonl',
                 S / 'critpt/gen/new1/problems.jsonl', S / 'critpt/gen/new2/problems.jsonl']
        for f in files:
            for p in rows(f):
                i = p['problem_id']
                (pool if i in pool_ids else new if i in new_ids else {})[i] = p['description']
    return pool, new

def check(source, out):
    pool, new = texts(source)
    pid, nid = list(pool), list(new)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words='english', min_df=2, max_features=500000)
    X = vec.fit_transform([pool[i] for i in pid] + [new[i] for i in nid])
    P, N = X[:len(pid)], X[len(pid):]
    best, arg = np.zeros(len(nid)), np.zeros(len(nid), dtype=int)
    for s in range(0, len(nid), 512):
        M = (N[s:s + 512] @ P.T).toarray()
        best[s:s + 512], arg[s:s + 512] = M.max(1), M.argmax(1)
    flags = {}
    for j, i in enumerate(nid):
        g = grams(new[i]); m = pid[arg[j]]
        cont = len(g & grams(pool[m])) / max(1, len(g))
        if best[j] >= 0.85 or cont >= 0.5:
            flags[i] = {'pool': m, 'cos': round(float(best[j]), 3), 'contain8': round(cont, 3)}
    hist = collections.Counter(round(float(b), 1) for b in best)
    res = {'source': source, 'n_pool': len(pid), 'n_new': len(nid), 'n_flagged': len(flags), 'flags': flags,
           'best_cos_hist': {str(k): v for k, v in sorted(hist.items())}}
    Path(out, f'{source}-dups.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'flags'}), flush=True)

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--sources', default='hle,critpt')
a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
for s in a.sources.split(','): check(s, a.out)
