"""Split tasks/tb_bundle.tar into N sub-bundles of consecutive tasks in TB's order (tasks/tb.txt): every pi_eval worker
extracts its whole bundle, so ~1k-task bundles (~1.2 GB) instead of one 9.5 GB bundle. Writes tasks/tb/part-<i>.tar
and part-<i>.txt (task ids).

  python -m m5.ds.tb_split [--parts 8]
"""
import argparse
import tarfile
from pathlib import Path

from m5.ds.common import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', type=int, default=8)
    a = ap.parse_args()
    order = (TASKS / 'tb.txt').read_text().split()
    k = -(-len(order) // a.parts)
    part = {t: i // k for i, t in enumerate(order)}
    out = TASKS / 'tb'
    out.mkdir(exist_ok=True)
    tars = [tarfile.open(out / f'part-{i}.tmp', 'w') for i in range(a.parts)]
    seen = [set() for _ in range(a.parts)]
    with tarfile.open(TASKS / 'tb_bundle.tar') as src:
        for m in src:
            parts = Path(m.name).parts
            if len(parts) < 2:
                continue
            i = part[parts[1]]
            tars[i].addfile(m, src.extractfile(m) if m.isfile() else None)
            seen[i].add(parts[1])
    for i, t in enumerate(tars):
        t.close()
        want = [x for x in order if part[x] == i]
        assert set(want) == seen[i], (i, len(want), len(seen[i]))
        (out / f'part-{i}.tmp').replace(out / f'part-{i}.tar')
        (out / f'part-{i}.txt').write_text('\n'.join(want) + '\n')
        print(i, len(want), 'tasks', flush=True)


if __name__ == '__main__':
    main()
