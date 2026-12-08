"""Task list for the compaction-protocol trace campaign (sample 2 of M=2, as DeepSWE's prod-s2): the tasks whose
eval-protocol trace (prod-s1) was long enough to see the context finish notice, i.e. the tasks that need more than
one window. Tasks whose prod-s1 attempt was interrupted are left out. The list is shuffled with a fixed seed and the
task directories are copied byte for byte from the stream chunks into one bundle.

  python -m task_synthesis.swebenchpro.select_compaction <prod-s1 campaign root> <stream dir> <out dir> [--seed 0]
"""
import argparse
import glob
import gzip
import hashlib
import json
import random
import tarfile
from pathlib import Path


def prod_rows(root):
    """task -> {'tokens', 'notice', 'interrupted'} from the packed attempts (and any exports not packed)."""
    rows = {}
    for f in sorted(glob.glob(str(root / 'train' / 'attempts' / 'attempts-*.jsonl.gz'))):
        for line in gzip.open(f, 'rt'):
            d = json.loads(line)
            ex = d.get('export')
            ex = json.loads(ex) if isinstance(ex, str) else ex
            if not ex or not ex.get('usable'):
                continue
            w = d.get('worker_result') or ex.get('worker_result') or {}
            rows[d['task']] = {'tokens': ex['tokens'], 'notice': bool(d.get('finish_notices')),
                               'interrupted': bool(w.get('interrupted'))}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('stream', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if list((a.root / 'train').glob('exports/*.json.gz')):
        raise SystemExit(f'{a.root}: exports not all packed yet (wait for the archive)')
    rows = prod_rows(a.root)
    pick = sorted(t for t, r in rows.items() if r['notice'] and not r['interrupted'])
    random.Random(a.seed).shuffle(pick)
    want = set(pick)
    a.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tarfile.open(a.out / 'tasks.tar', 'w') as out:
        for ch in sorted(glob.glob(str(a.stream / 'chunks' / '*.tar'))):
            with tarfile.open(ch) as tf:
                for m in tf.getmembers():
                    parts = m.name.split('/')
                    if len(parts) >= 2 and parts[0] == 'tasks' and parts[1] in want:
                        seen.add(parts[1])
                        out.addfile(m, tf.extractfile(m) if m.isfile() else None)
    missing = want - seen
    pick = [t for t in pick if t in seen]
    (a.out / 'tasks.txt').write_text(''.join(t + '\n' for t in pick))
    complete = [r for r in rows.values() if not r['interrupted']]
    sel = [rows[t]['tokens'] for t in pick]
    print(json.dumps({'prod_usable': len(rows), 'prod_complete': len(complete),
                      'complete_with_notice': sum(r['notice'] for r in complete), 'selected': len(pick),
                      'missing_from_stream': len(missing), 'selected_mean_s1_tokens': round(sum(sel) / max(1, len(sel))),
                      'tasks_sha256': hashlib.sha256((a.out / 'tasks.txt').read_bytes()).hexdigest()}, indent=1))


if __name__ == '__main__':
    main()
