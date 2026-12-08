"""Round audit: automatic checks on authored addenda and converted papers, against the PaperBench test set's shape.

The qualitative read and spirit check are done by hand on top of this report (feedback: quality rounds before traces).

Usage: python -m task_synthesis.paperbench.audit --round ROUND_DIR --papers PAPERS_DIR
"""
import argparse
import collections
import json
import re
import statistics as st
from pathlib import Path

STYLE = Path('/data/aai/paperbench-synth/style/STYLE_GUIDE.md')
TEST_WORDS = [424, 1062, 555, 66, 570, 2029, 513, 396, 451, 441, 256, 780, 509, 123, 161, 97, 761, 110, 287, 644]
HEDGE = re.compile(r'\b(may|might|could|perhaps|possibly|we suggest|consider|it is recommended|you may want)\b', re.I)
PREAMBLE = re.compile(r'^\s*(this addendum|this document|in this addendum|addendum\b)', re.I)
SCALE_DOWN = re.compile(r'\b(reduced scale|smaller scale|reduced-scale|scaled[- ]down|subset of (the )?(settings|environments|'
                        r'datasets|tasks|seeds|algorithms)|one (environment|dataset|task) per|instead of the full|at reduced|'
                        r'fewer (steps|epochs|seeds))\b', re.I)
POOL = Path('/data/aai/paperbench-synth/pool/candidates.parquet')
BUCKET_RANGE = {'short': (60, 200), 'medium': (200, 700), 'long': (700, 2000)}


OWN_CODE = re.compile(r'\b(our|official) (code|implementation|repository)', re.I)


def own_repo_map(pool=POOL):
    import pandas as pd
    return {r.arxiv_id: str(r.github).rstrip('/').lower()
            for r in pd.read_parquet(pool, columns=['arxiv_id', 'github']).itertuples()}


def flags(rec, gh):
    """Automatic rejections for an authored record (production filter; rounds report them instead)."""
    a = rec.get('addendum') or ''
    out = []
    if SCALE_DOWN.search(a):
        out.append('scale_down')
    repo = gh.get(rec.get('paper_id'), '')
    if OWN_CODE.search(a) or (len(repo) > 19 and repo.split('github.com/')[-1] in a.lower()):
        out.append('own_code')
    if PREAMBLE.search(a):
        out.append('preamble')
    if rec.get('finish_reason') != 'stop':
        out.append('finish_' + str(rec.get('finish_reason')))
    return out


def ngrams(text, n=8):
    w = re.findall(r'\w+', text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', required=True)
    ap.add_argument('--papers', required=True)
    a = ap.parse_args()
    rnd, papers = Path(a.round), Path(a.papers)
    recs = [json.loads(f.read_text()) for f in sorted((rnd / 'authored').glob('*.json')) if f.stat().st_size > 0]
    dec = collections.Counter(r.get('decision') for r in recs)
    ok = [r for r in recs if r.get('decision') == 'SUITABLE' and r.get('addendum')]
    words = [len(r['addendum'].split()) for r in ok]
    in_bucket = sum(BUCKET_RANGE[r['bucket']][0] * 0.8 <= len(r['addendum'].split()) <= BUCKET_RANGE[r['bucket']][1] * 1.2
                    for r in ok)
    style_example = STYLE.read_text().split('```')[1] if '```' in STYLE.read_text() else ''
    ex_ng = ngrams(style_example)
    copy_example = [r['paper_id'] for r in ok if len(ngrams(r['addendum']) & ex_ng) >= 3]
    # Own code = the paper's repo (papercopilot `github`) or a phrase pointing at it; links to datasets or other works'
    # code are fine (12 of 20 test addenda have them).
    gh = own_repo_map()
    own_code = [r['paper_id'] for r in ok if 'own_code' in flags(r, gh)]
    hedges = [len(HEDGE.findall(r['addendum'])) for r in ok]
    preamble = [r['paper_id'] for r in ok if PREAMBLE.search(r['addendum'])]
    headers = sum(bool(re.search(r'^#+ ', r['addendum'], re.M)) for r in ok)
    out_scope = sum(bool(re.search(r'out of scope|not required|do not need|does not need|need not', r['addendum'], re.I))
                    for r in ok)
    refs_paper = sum(bool(re.search(r'\b(Section|Figure|Table|Eq(uation)?|Algorithm|Appendix)\b\.? ?\(?[A-Z]?\d', r['addendum']))
                     for r in ok)
    # Cross-addendum 8-gram overlap: generic boilerplate shared across tasks.
    ng = {r['paper_id']: ngrams(r['addendum']) for r in ok}
    shared = collections.Counter(g for s in ng.values() for g in s)
    boiler = sorted(((c, ' '.join(g)) for g, c in shared.items() if c >= max(4, len(ok) // 10)), reverse=True)[:10]
    usage = [r.get('usage') or {} for r in recs if r.get('usage')]
    comp = [u.get('completion_tokens', 0) for u in usage]
    prompt = [u.get('prompt_tokens', 0) for u in usage]
    metas = [json.loads((papers / r['paper_id'] / 'meta.json').read_text()) for r in recs
             if (papers / r['paper_id'] / 'meta.json').exists()]
    rep = {
        'n_authored': len(recs), 'decisions': dict(dec),
        'skip_reasons': [(r['paper_id'], r.get('reason')) for r in recs if r.get('decision') == 'SKIP'],
        'finish_reasons': dict(collections.Counter(r.get('finish_reason') for r in recs)),
        'addendum_words': {'median': st.median(words) if words else None, 'min': min(words, default=None),
                           'max': max(words, default=None), 'test_median': st.median(TEST_WORDS)},
        'buckets': dict(collections.Counter(r['bucket'] for r in ok)), 'in_bucket_frac': round(in_bucket / max(1, len(ok)), 2),
        'with_headers_frac': round(headers / max(1, len(ok)), 2), 'test_with_headers_frac': 0.6,
        'out_of_scope_frac': round(out_scope / max(1, len(ok)), 2), 'test_out_of_scope_frac': 0.8,
        'refs_paper_numbers_frac': round(refs_paper / max(1, len(ok)), 2),
        'hedges_per_addendum': round(st.mean(hedges), 2) if hedges else None,
        'scale_down': [r['paper_id'] for r in ok if SCALE_DOWN.search(r['addendum'])],
        'forms': dict(collections.Counter(r.get('form', 'headers(v1)') for r in ok)),
        'preamble': preamble, 'own_code_mentions': own_code, 'copied_style_example': copy_example,
        'boilerplate_8grams': boiler,
        'tokens': {'prompt_median': st.median(prompt) if prompt else None,
                   'completion_median': st.median(comp) if comp else None, 'completion_max': max(comp, default=None),
                   'completion_total': sum(comp)},
        'paper_chars_median': st.median(m.get('chars', 0) for m in metas if m.get('ok')) if metas else None,
        'papers_with_unresolved_refs': sum(1 for m in metas if m.get('unresolved_refs', 0) > 3),
    }
    (rnd / 'audit.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
