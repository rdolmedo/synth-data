"""Near-duplicate meter over generated conversations (TF-IDF cosine of the scenario text and of the opening message).
Reports the share of conversations whose nearest neighbour (within the set) is >= thresholds, plus examples.
Usage: python3 -I dupmeter.py <gen dir> --pylib <dir with sklearn> [--last N]"""
import json
import sys

sys.path.insert(0, sys.argv[sys.argv.index('--pylib') + 1])
import numpy as np   # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer   # noqa: E402
from sklearn.neighbors import NearestNeighbors   # noqa: E402

rows = [json.loads(l) for l in open(f'{sys.argv[1]}/convs.jsonl', encoding='utf-8', errors='replace') if l.strip().endswith('}')]
rows = [r for r in rows if r.get('status') == 'ok']
if '--last' in sys.argv:
    rows = rows[-int(sys.argv[sys.argv.index('--last') + 1]):]
print(f'{len(rows)} ok conversations')
for name, get in [('scenario', lambda r: r['author'].get('scenario', '')), ('opening', lambda r: r['messages'][0]['content'])]:
    texts = [get(r) for r in rows]
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(texts)
    nn = NearestNeighbors(n_neighbors=2, metric='cosine').fit(X)
    d, i = nn.kneighbors(X)
    sim = 1 - d[:, 1]
    print(f'{name}: nearest-neighbour cosine p50 {np.median(sim):.2f} p90 {np.quantile(sim, .9):.2f}; '
          + ', '.join(f'>={t}: {100 * np.mean(sim >= t):.1f}%' for t in (0.6, 0.7, 0.8, 0.9)))
    top = np.argsort(-sim)[:3]
    for k in top:
        print(f'   {sim[k]:.2f} | {texts[k][:110]!r}\n        | {texts[i[k, 1]][:110]!r}')
