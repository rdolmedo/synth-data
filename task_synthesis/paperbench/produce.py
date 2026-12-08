"""Production producer (#714): fetched papers -> addenda (author v2 on the shared DeepSeek pool) -> audit filter ->
Harbor tasks -> chunks of a synth stream that both production campaigns (s1 eval protocol, s2 compaction) read.

Papers go in pool order (citation percentile within venue, highest first). A paper is attempted once: its authored
record (SUITABLE, SKIP, or a failure) stays in PROD/authored and is never re-authored. Tasks are built in node-local
scratch and published with `synth.stream publish`; the stream is ended once --target tasks are published, or when the
fetch is over and no paper is left.

Usage: python3 -m task_synthesis.paperbench.produce --stream DIR --prod DIR --target 800 \
         [--batch 100] [--exclude-tasks pilot_tasks.txt ...] [--seed-authored ROUND_DIR ...]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

PAPERS = Path('/data/aai/paperbench-synth/papers')
POOL = Path('/data/aai/paperbench-synth/pool/candidates.parquet')
TOP_PCT = 0.85
REPO = Path(__file__).resolve().parents[2]


def log(msg):
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}', flush=True)


def task_name(pid):
    return 'pb-' + pid.replace('/', '_').replace('.', '_')


def published(stream):
    out = []
    for f in sorted((stream / 'chunks').glob('*.json')):
        out += json.loads(f.read_text())['tasks']
    return out


def ready(pid):
    m = PAPERS / pid.replace('/', '_') / 'meta.json'
    if not m.exists():
        return None   # not fetched yet
    try:
        return bool(json.loads(m.read_text()).get('ok')) and (m.parent / 'paper.pdf').exists()
    except ValueError:
        return None


def run(cmd, **kw):
    env = {**os.environ, 'PYTHONPATH': str(REPO), 'PYTHONNOUSERSITE': '1'}
    r = subprocess.run(cmd, cwd=REPO, env=env, text=True, capture_output=True, **kw)
    if r.returncode:
        raise RuntimeError(f'{cmd[:4]} rc={r.returncode}: {r.stderr[-1500:]}')
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', required=True)
    ap.add_argument('--prod', required=True)
    ap.add_argument('--target', type=int, required=True, help='tasks to publish in all, then end the stream')
    ap.add_argument('--batch', type=int, default=100)
    ap.add_argument('--exclude-tasks', nargs='*', default=[], help='task lists already traced elsewhere (pilots)')
    ap.add_argument('--seed-authored', nargs='*', default=[],
                    help='round dirs whose prompt-v2 records are reused instead of re-authoring')
    ap.add_argument('--fetch-log', default='/data/aai/paperbench-synth/prod/fetch.log')
    ap.add_argument('--inflight', type=int, default=64)
    a = ap.parse_args()
    stream, prod = Path(a.stream), Path(a.prod)
    (prod / 'authored').mkdir(parents=True, exist_ok=True)
    (stream / 'chunks').mkdir(parents=True, exist_ok=True)
    exclude = {t.strip() for f in a.exclude_tasks for t in open(f) if t.strip()}
    for rd in a.seed_authored:
        for f in Path(rd, 'authored').glob('*.json'):
            rec = json.loads(f.read_text()) if f.stat().st_size else {}
            dst = prod / 'authored' / f.name
            if rec.get('prompt_version') == 2 and not dst.exists() and task_name(rec['paper_id']) not in exclude:
                dst.write_text(json.dumps(rec, indent=1))
    df = pd.read_parquet(POOL)
    order = list(df[df.cite_pct >= TOP_PCT].sort_values(['cite_pct', 'gs_citation'], ascending=False).arxiv_id)
    order = [p for p in order if task_name(p) not in exclude]
    log(f'pool {len(order)} papers after exclusions; target {a.target} tasks')
    while True:
        done = published(stream)
        if len(done) >= a.target:
            run([sys.executable, '-m', 'synth.stream', 'end', str(stream), '--reason', f'target {a.target} reached'])
            log(f'published {len(done)} tasks; stream ended')
            return
        authored = {f.stem for f in (prod / 'authored').glob('*.json') if f.stat().st_size}
        built = set(done)
        # Papers authored (seeded) but not yet published come first, then new papers in pool order.
        pending = [p for p in order if p in authored and task_name(p) not in built and not (prod / 'built' / p).exists()]
        fresh = [p for p in order if p not in authored and not (prod / 'built' / p).exists() and ready(p)]
        fetching = os.path.exists(a.fetch_log) and time.time() - os.path.getmtime(a.fetch_log) < 900
        need = a.batch
        if len(pending) + len(fresh) < need and fetching:
            log(f'waiting for papers: {len(pending)} pending, {len(fresh)} fetched, fetch running')
            time.sleep(120)
            continue
        new = fresh[:max(0, need - len(pending))]
        if not pending and not new:
            run([sys.executable, '-m', 'synth.stream', 'end', str(stream), '--reason', 'pool exhausted'])
            log(f'no papers left; published {len(done)} tasks; stream ended')
            return
        with tempfile.TemporaryDirectory(prefix='pbprod-') as td:
            ids = Path(td) / 'ids.txt'
            if new:
                ids.write_text('\n'.join(new) + '\n')
                t0 = time.time()
                log(f'authoring {len(new)} papers')
                run([sys.executable, '-m', 'task_synthesis.paperbench.author', '--papers', str(PAPERS), '--ids', str(ids),
                     '--out', str(prod), '--servers', 'pool', '--inflight', str(a.inflight), '--seed', 'prod'])
                log(f'authored in {time.time() - t0:.0f} s')
            batch = pending + new
            ids.write_text('\n'.join(batch) + '\n')
            stage = Path(td) / 'tasks'
            run([sys.executable, '-m', 'task_synthesis.paperbench.build_tasks', '--round', str(prod), '--papers',
                 str(PAPERS), '--pool', str(POOL), '--ids', str(ids), '--out', str(stage), '--filter'])
            summary = json.loads((prod / 'build_summary-tasks.json').read_text())
            names = [task_name(p) for p in batch if task_name(p) in set(summary['built'])]
            names = names[:a.target - len(done)]
            for n in set(summary['built']) - set(names):
                shutil.rmtree(stage / n)
            chunk_log = prod / 'chunks.jsonl'
            if names:
                order_f = Path(td) / 'order.txt'
                order_f.write_text('\n'.join(names) + '\n')
                src = json.dumps({'producer': 'task_synthesis.paperbench.produce', 'papers': len(batch),
                                  'skipped': summary['skipped']})
                out = run([sys.executable, '-m', 'synth.stream', 'publish', str(stream), str(stage), '--order', str(order_f),
                           '--source', src])
                log(f'published {len(names)} tasks ({len(summary["skipped"])} skipped): {out.strip()[-200:]}')
            # Attempted only once the chunk is committed: a failed publish leaves the batch to be offered again.
            (prod / 'built').mkdir(exist_ok=True)
            for p in batch:
                (prod / 'built' / p).touch()
            with open(chunk_log, 'a') as f:
                f.write(json.dumps({'time': time.time(), 'batch': batch, 'published': names,
                                    'skipped': summary['skipped']}) + '\n')


if __name__ == '__main__':
    main()
