"""Quality-round reading aid: print an authored task the way a reviewer needs it (statement, materials, workbench,
compare outcome, and the upstream fix it is built on), or a one-line table of a round.

  python -m task_synthesis.swesci.review table <round>
  python -m task_synthesis.swesci.review show <round> <task_id|index> [--full]
"""
import argparse
import json
from pathlib import Path

from .author import ROUNDS
from .common import read_json


def tasks(rnd):
    d = ROUNDS / rnd
    recs = [read_json(p) for p in sorted((d / 'work').glob('*/record.json'))]
    return [r for r in recs if r]


def table(a):
    for i, r in enumerate(tasks(a.round)):
        sess = r.get('session') or {}
        cmp_ = r.get('compare') or {}
        print(f'{i:3d} {r.get("status", "?"):18s} {r["task_id"][:60]:60s} words={r.get("words", "-")!s:4s} '
              f'cmds={sess.get("commands", "-")!s:4s} out={sess.get("completion", "-")!s:7s} '
              f'submits={r.get("submits", "-")} compares={r.get("compares", "-")} rc={cmp_.get("rc_buggy")}/{cmp_.get("rc_fixed")}')


def show(a):
    recs = tasks(a.round)
    r = recs[int(a.task)] if a.task.isdigit() else next(x for x in recs if x['task_id'] == a.task)
    print(json.dumps({k: v for k, v in r.items() if k not in ('session', 'trace')}, indent=1)[:3000])
    t = Path(r.get('task') or '')
    if not r.get('task') or not (t / 'instruction.md').exists():   # rejected records have no task
        return
    meta = read_json(t / 'swesci.json', {})
    spec = meta.get('spec', {})
    print('\n=== SPEC', {k: spec.get(k) for k in ('repo', 'number', 'title', 'snapshot_date', 'framing', 'explicit',
                                                 'method', 'repro_style', 'words', 'effort')})
    print('\n=== instruction.md\n' + (t / 'instruction.md').read_text())
    ws = t / 'environment' / 'workspace'
    print('=== workspace files')
    for f in sorted(ws.rglob('*')):
        if f.is_file():
            print(f'  {f.relative_to(ws)} ({f.stat().st_size} B)')
    lim = None if a.full else 4000
    for f in sorted(ws.rglob('*')):
        if f.is_file() and f.suffix in ('.py', '.md') and f.stat().st_size < 200_000:
            txt = f.read_text(errors='ignore')
            print(f'\n=== {f.relative_to(ws)}\n' + (txt if lim is None else txt[:lim] + ('\n[...]' if len(txt) > lim else '')))
    fix = (t / 'solution' / 'fix.patch').read_text()
    print('\n=== upstream fix (private)\n' + (fix if a.full else fix[:4000]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='op', required=True)
    t = sub.add_parser('table')
    t.add_argument('round')
    s = sub.add_parser('show')
    s.add_argument('round')
    s.add_argument('task')
    s.add_argument('--full', action='store_true')
    a = ap.parse_args()
    {'table': table, 'show': show}[a.op](a)


if __name__ == '__main__':
    main()
