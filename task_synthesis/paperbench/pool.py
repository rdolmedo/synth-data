"""Stage 0: candidate papers for PaperBench-style replication tasks.

Pool (user, 2026-12-03/04): highly cited papers from conferences before ICML 2024, not too old, and never a paper from
ICML 2024 or a later conference. Window: ICML 2022-23, NeurIPS 2022-23 (main track), ICLR 2022-24.
Citations: papercopilot/paperlists `gs_citation`. Each venue file has its own snapshot date, so papers are ranked
within their venue-year (citation percentile), never across files.

Exclusions: PaperBench's 23 papers (all/dev/debug splits), every ICML 2024 title, titles of the PaperBench papers'
arXiv versions. arXiv ids come from an exact normalized-title match against the arXiv metadata snapshot.

Usage: python -m task_synthesis.paperbench.pool --out /data/aai/paperbench-synth/pool/candidates.parquet
"""
import argparse
import glob
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

VENUES = ['icml2022', 'icml2023', 'nips2022', 'nips2023', 'iclr2022', 'iclr2023', 'iclr2024']
EXCLUDE_VENUES = ['icml2024']
COPILOT = Path('/data/aai/paperbench-synth/venues/papercopilot')
ARXIV_META = '/data/aai/m5/shared/arxiv/metadata/train-*.parquet'
PAPERBENCH = Path('/data/aai/aa_evals/data/paperbench/raw_20261203/repo/project/paperbench')
REJECT = re.compile(r'reject|withdraw|journal', re.I)
# Before ICML 2024 (Vienna, 2024-07-21): an arXiv first version after this date cannot be a pre-ICML-2024 paper.
LATEST_FIRST_VERSION = pd.Timestamp('2024-07-21')


def norm_title(t):
    t = re.sub(r'\\[a-zA-Z]+|[{}$]', ' ', str(t or '')).lower()
    return re.sub(r'[^a-z0-9]+', '', t)


def load_venue(v):
    d = json.load(open(COPILOT / f'{v}.json'))
    rows = []
    for x in d:
        status = str(x.get('status') or '')
        if not status or REJECT.search(status) or x.get('track', 'main') != 'main':
            continue
        g = str(x.get('gs_citation') or '0')
        rows.append({'venue': v, 'status': status, 'title': x.get('title', ''), 'ntitle': norm_title(x.get('title')),
                     'gs_citation': int(g) if g.lstrip('-').isdigit() else 0, 'site': x.get('site'),
                     'github': x.get('github') or '', 'abstract': x.get('abstract') or ''})
    df = pd.DataFrame(rows).drop_duplicates('ntitle')
    df['cite_pct'] = df.gs_citation.rank(pct=True, method='average')
    df['cite_rank'] = df.gs_citation.rank(ascending=False, method='first').astype(int)
    return df


def paperbench_titles():
    out = set()
    for cfg in glob.glob(str(PAPERBENCH / 'data/papers/*/config.yaml')):
        m = re.search(r'title:\s*"?(.*?)"?\s*$', open(cfg).read(), re.M)
        if m:
            out.add(norm_title(m.group(1)))
    return out


def arxiv_index(ntitles):
    hits = []
    for f in sorted(glob.glob(ARXIV_META)):
        t = pq.read_table(f, columns=['id', 'title', 'categories', 'versions', 'update_date']).to_pandas()
        t['ntitle'] = t.title.map(norm_title)
        t = t[t.ntitle.isin(ntitles)]
        if len(t):
            hits.append(t)
    a = pd.concat(hits)
    a['first_version'] = a.versions.map(lambda v: pd.to_datetime(v[0]['created'], utc=True).tz_localize(None)
                                        if len(v) else pd.NaT)
    # Same title twice (rare): keep the earliest arXiv record.
    return a.sort_values('first_version').drop_duplicates('ntitle')[['ntitle', 'id', 'categories', 'first_version']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--venues', default=','.join(VENUES))
    a = ap.parse_args()
    df = pd.concat([load_venue(v) for v in a.venues.split(',')], ignore_index=True)
    later = set(pd.concat([load_venue(v) for v in EXCLUDE_VENUES]).ntitle)
    pb = paperbench_titles()
    n0 = len(df)
    df = df[~df.ntitle.isin(later | pb)]
    print(f'accepted main-track papers {n0}; after ICML 2024 / PaperBench title exclusion {len(df)}')
    ax = arxiv_index(set(df.ntitle))
    df = df.merge(ax, on='ntitle', how='left').rename(columns={'id': 'arxiv_id'})
    print(f'arXiv title match: {df.arxiv_id.notna().sum()} / {len(df)}')
    df = df[df.arxiv_id.notna() & (df.first_version <= LATEST_FIRST_VERSION)]
    df = df.sort_values(['cite_pct', 'gs_citation'], ascending=False)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(df.groupby('venue').agg(n=('arxiv_id', 'size'), med_cites=('gs_citation', 'median')).to_string())
    print(f'wrote {len(df)} -> {a.out}')


if __name__ == '__main__':
    main()
