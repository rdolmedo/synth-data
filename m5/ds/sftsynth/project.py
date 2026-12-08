"""Projected new unique Snowball tokens per source from the fed task files, with per-class estimates (pilot-measured)
for tasks not yet measured. HLE: the balance order over all fed + generated-unfed candidates, prefix to the target.
  python project.py [--pool DIR]   (DIR: a records/pool snapshot with index.jsonl per suite, for measured values)"""
import collections, glob, json, subprocess, sys
from pathlib import Path
S = Path('/data/aai/sftsynth')
TARGET = {'hle': 287e6, 'critpt': 235e6, 'scicode': 183e6}
EST = {('hle', 'surplus', 'knowledge'): 36.5e3, ('hle', 'surplus', 'reasoning'): 46.0e3,
       ('hle', 'fresh', 'knowledge'): 21.5e3, ('hle', 'fresh', 'reasoning'): 41.5e3,
       'critpt': 60e3, 'scicode': 85e3}
SURPLUS_DIRS = {'pilot', 'prod1'}

def tasks(src):
    out = {}
    for d in sorted(S.glob('tasks/*')):
        f = d / {'hle': 'hle.jsonl', 'scicode': 'scicode.jsonl', 'critpt': 'critpt.txt'}[src]
        if not f.exists():
            continue
        if src == 'critpt':
            for i in f.read_text().split():
                out.setdefault(i, d.name)
        else:
            for l in open(f):
                r = json.loads(l)
                out.setdefault(r['rid' if src == 'hle' else 'problem_id'].split(':', 1)[-1], d.name)
    return out

def main():
    excl_cp = set((S / 'cands/critpt-tailkilled.ids').read_text().split())
    t = tasks('critpt'); t = {k: v for k, v in t.items() if k not in excl_cp}
    print('critpt fed (clean)', len(t), 'proj', round(len(t) * EST['critpt'] / 1e6), 'M of', TARGET['critpt'] / 1e6)
    t = tasks('scicode'); print('scicode fed', len(t), 'proj', round(len(t) * EST['scicode'] / 1e6), 'M of', TARGET['scicode'] / 1e6)
    # HLE: balance order over fed tasks (surplus first) + all generated ok problems not fed
    fed = tasks('hle')
    cands = [S / 'cands/hle-surplus.jsonl', S / 'cands/hle-fresh-all.jsonl']
    o = S / 'cands/hle-order.txt'
    subprocess.run(['/home/user/python-3.11/bin/python3', '-m', 'm5.ds.extra', 'order', 'hle', '--cands',
                    ','.join(map(str, cands)), '--out', str(o), '--exclude', str(S / 'decon/hle-surplus/excl.ids')],
                   cwd='/opt/aai/worktrees/sft-synth', check=True, capture_output=True)
    tot, n, c, unfed = 0, 0, collections.Counter(), 0
    for line in open(o):
        i, cell = line.rstrip('\n').split('\t')
        part = cell.split('/')[0]
        cls = 'surplus' if fed.get(i) in SURPLUS_DIRS else 'fresh'
        if tot >= TARGET['hle']:
            break
        tot += EST[('hle', cls, part)]; n += 1; c[part] += 1; unfed += i not in fed
    print('hle prefix to target:', n, 'tasks', dict(c), 'proj', round(tot / 1e6), 'M; unfed in prefix', unfed,
          '; fed total', len(fed))

main()
