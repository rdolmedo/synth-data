"""Stage 1: download arXiv source + PDF for selected papers and build paper.md.

Per paper, /data keeps only: source.bin (the e-print as served), paper.pdf, paper.md, meta.json. Sources are unpacked on
node-local scratch and deleted after conversion (no per-figure files on /data). Downloaded archives are untrusted data:
they are only unpacked (tar members with absolute or parent paths are skipped) and read as text, never executed.

Usage: python -m task_synthesis.paperbench.fetch --ids ids.txt --out /data/aai/paperbench-synth/papers --workers 6
"""
import argparse
import gzip
import io
import json
import shutil
import tarfile
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from task_synthesis.paperbench import latex2md

UA = 'paper-replication-research/0.1'
BASES = ['https://arxiv.org', 'https://export.arxiv.org']
_lock = threading.Lock()
_last = [0.0]
MIN_GAP = 1.0   # seconds between request starts across all workers (polite to arXiv)


def polite_get(client, path, dest: Path, timeout=600):
    for attempt in range(4):
        with _lock:
            wait = _last[0] + MIN_GAP - time.time()
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        base = BASES[attempt % 2]
        try:
            with client.stream('GET', base + path, timeout=timeout, follow_redirects=True) as r:
                if r.status_code == 404:
                    return None
                if r.status_code != 200:
                    raise httpx.HTTPError(f'status {r.status_code}')
                tmp = dest.with_suffix(dest.suffix + '.part')
                with open(tmp, 'wb') as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                tmp.rename(dest)
                return r.headers.get('content-type', '')
        except (httpx.HTTPError, OSError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f'download failed: {path}')


def unpack(blob: bytes, dst: Path):
    """e-print = tar.gz, gzipped single .tex, or a PDF (no source)."""
    if blob[:4] == b'%PDF':
        return 'pdf_only'
    data = blob
    if blob[:2] == b'\x1f\x8b':
        data = gzip.decompress(blob)
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            for m in tf.getmembers():
                p = Path(m.name)
                if p.is_absolute() or '..' in p.parts or not (m.isfile() or m.isdir()):
                    continue
                if m.isfile() and p.suffix.lower() not in ('.tex', '.bbl', '.sty', '.cls', '.bib', '.ltx', '.def',
                                                           '.cfg', '.txt', ''):
                    continue
                tf.extract(m, dst, set_attrs=False)
        return 'tar'
    except tarfile.TarError:
        (dst / 'main.tex').write_bytes(data)
        return 'single'


def process(client, aid, out_root: Path, scratch: Path):
    d = out_root / aid.replace('/', '_')
    if (d / 'meta.json').exists():
        return json.loads((d / 'meta.json').read_text())
    d.mkdir(parents=True, exist_ok=True)
    meta = {'arxiv_id': aid}
    try:
        if not (d / 'source.bin').exists():
            polite_get(client, f'/e-print/{aid}', d / 'source.bin')
        if not (d / 'paper.pdf').exists():
            polite_get(client, f'/pdf/{aid}', d / 'paper.pdf')
        blob = (d / 'source.bin').read_bytes() if (d / 'source.bin').exists() else b''
        with tempfile.TemporaryDirectory(dir=scratch) as td:
            kind = unpack(blob, Path(td)) if blob else 'missing'
            meta['source_kind'] = kind
            if kind in ('tar', 'single'):
                md, stats = latex2md.convert(Path(td))
                (d / 'paper.md').write_text(md)
                meta.update(stats, ok=True)
            else:
                meta.update(ok=False, error=f'no LaTeX source ({kind})')
    except Exception as e:   # one bad paper must not stop the batch
        meta.update(ok=False, error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-1500:])
    (d / 'meta.json').write_text(json.dumps(meta, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--scratch', default='/tmp')
    a = ap.parse_args()
    ids = [x.strip() for x in open(a.ids) if x.strip()]
    out_root = Path(a.out)
    scratch = Path(tempfile.mkdtemp(prefix='pbfetch-', dir=a.scratch))
    ok = bad = 0
    with httpx.Client(headers={'User-Agent': UA}) as client, ThreadPoolExecutor(a.workers) as ex:
        for i, meta in enumerate(ex.map(lambda x: process(client, x, out_root, scratch), ids), 1):
            ok += bool(meta.get('ok'))
            bad += not meta.get('ok')
            if i % 10 == 0 or i == len(ids):
                print(f'{time.strftime("%H:%M:%S")} {i}/{len(ids)} ok={ok} bad={bad}', flush=True)
    shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
