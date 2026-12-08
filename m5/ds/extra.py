"""New tasks for m5ds-format DeepSeek traces (sft-synth, 2026-11-25): tasks of the M5 generators that are NOT in
m5ds-full, as task files gen_flat.py / launch_pi.py read, so the new traces are interchangeable with m5ds-full's.

Candidates per source = the generator's accepted problems minus m5ds-full's tasks, minus the earlier
decontamination's exclusions, minus problems the Super run traced without a usable trace (CritPt: no submission;
HLE: no answer; m5l2-full only holds Super-usable tasks, so these stay out to keep the task distribution).
SciCode has no such filter (m5l2-full kept unsubmitted chains too).

  python -m m5.ds.extra surplus <hle|critpt|scicode> --out CANDS.jsonl      # surplus of the M5 production run
  python -m m5.ds.extra fresh <hle|critpt|scicode> --gen DIR --out CANDS.jsonl   # new generator output (status ok)
  python -m m5.ds.extra tasks <hle|critpt|scicode> --cands C1.jsonl[,C2] --out DIR [--exclude IDS.txt[,..]] [--limit N]
       hle: DIR/hle.jsonl {rid, group, messages} (= inventory.py's: aa_evals.hle.prompts.build_messages by type,
            text only, system role; text parts joined, as the export stored them; 13,932/13,932 m5ds prompts equal)
       scicode: DIR/scicode.jsonl {problem_id, group, n_steps, steps, spec} (every step of the chain)
       critpt: DIR/critpt.txt task ids (the bundle: python -m m5.critpt.traces bundle --problems CANDS --out B.tar)
  python -m m5.ds.extra order hle --cands C1.jsonl[,C2] --out ORDER.txt [--exclude IDS.txt[,..]]
       the M5 trace driver's --balance rule continued past the pool: cell counts start at m5ds-full's HLE tasks, then
       each pick takes the first queued candidate (file order) of the cell furthest below its fitted share
       (traces.spread_targets); the dataset takes a prefix of ORDER.txt by token budget
Candidate rows are the generators' own problem rows (HLE problems/b*.jsonl, CritPt problems.jsonl, SciCode specs.jsonl).
"""
import argparse
import collections
import glob
import json
from pathlib import Path

from m5.ds.common import TASKS, order_key

M5 = Path('/data/aai/m5')
HLE_PROBLEMS = str(M5 / 'hle/production/problems/b*.jsonl')
HLE_TRACES = M5 / 'hle/production/traces/traces.jsonl'
HLE_DECON = M5 / 'hle/private/decon/excluded.json'
CRITPT_GEN = [M5 / 'critpt/gen/pilot/problems.jsonl', M5 / 'critpt/gen/prod1/problems.jsonl']
CRITPT_RUNS = M5 / 'critpt/runs/m5_critpt'
CRITPT_EXPORT = M5 / 'critpt/export/final/full/manifest.json'
CRITPT_DECON = M5 / 'critpt/decon-final/excluded.json'
SCICODE_SPECS = [M5 / 'scicode/production/gen/specs.jsonl']
SCICODE_DECON = M5 / 'scicode/decon/prod/exclude.json'


def rows(path):
    for line in open(path):
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError:
                continue   # a torn last line of a live writer


def pool_ids(source):
    """Task ids of m5ds-full's source (inventory.py's task files)."""
    if source == 'hle':
        return {r['rid'].split(':', 1)[1] for r in rows(TASKS / 'hle.jsonl')}
    if source == 'scicode':
        return {r['problem_id'] for r in rows(TASKS / 'scicode.jsonl')}
    return set((TASKS / 'critpt.txt').read_text().split())


def surplus(source):
    used, stats = pool_ids(source), collections.Counter()
    out = {}
    if source == 'hle':
        excl = set(json.loads(HLE_DECON.read_text())['excluded'])
        traced = {r['id']: r.get('kept') for r in rows(HLE_TRACES) if r.get('status') == 'ok'}
        for f in sorted(glob.glob(HLE_PROBLEMS)):
            for p in rows(f):
                if p.get('status') != 'ok' or p['id'] in used or p['id'] in out:
                    continue
                why = 'decon' if p['id'] in excl else 'super_unusable' if traced.get(p['id']) is False else None
                stats[why or ('super_kept' if p['id'] in traced else 'untraced')] += 1
                if why is None:
                    out[p['id']] = p
    elif source == 'critpt':
        excl = set(json.loads(CRITPT_DECON.read_text())['excluded'])
        launched = set()
        for f in CRITPT_RUNS.glob('*/items.jsonl'):
            launched |= {r.get('item_id') for r in rows(f)}   # attempts that ended (a killed tail never lands here)
        usable = {r['task'] for r in json.loads(CRITPT_EXPORT.read_text())['records'] if r['usable']}
        for g in CRITPT_GEN:
            for p in rows(g):
                i = p['problem_id']
                if i in used or i in out:
                    continue
                why = ('decon' if i in excl else None if i in usable or i not in launched else 'super_unusable')
                stats[why or ('super_usable' if i in usable else 'untraced')] += 1
                if why is None:
                    out[i] = p
    else:
        excl = set(json.loads(SCICODE_DECON.read_text())['exclude'])
        specs = {}
        for f in SCICODE_SPECS:
            for s in rows(f):
                specs[s['problem_id']] = s   # the last row per problem wins (inventory.py)
        for i, s in specs.items():
            if i in used:
                continue
            stats['decon' if i in excl else 'kept'] += 1
            if i not in excl:
                out[i] = s
    return list(out.values()), stats


def fresh(source, gen):
    """Accepted rows of a new generator run (HLE: status ok in problems/b*.jsonl; CritPt: problems.jsonl; SciCode:
    specs.jsonl, last row per problem)."""
    gen, out = Path(gen), {}
    if source == 'hle':
        for f in sorted(gen.glob('problems/b*.jsonl')):
            for p in rows(f):
                if p.get('status') == 'ok':
                    out.setdefault(p['id'], p)
    elif source == 'critpt':
        for p in rows(gen / 'problems.jsonl'):
            out.setdefault(p['problem_id'], p)
    else:
        for s in rows(gen / 'specs.jsonl'):
            out[s['problem_id']] = s
    return list(out.values())


def hle_order(cand_files, excl):
    from m5.hle.traces import cell_of, spread_targets
    targets = spread_targets()
    used, cells = pool_ids('hle'), collections.Counter()
    for f in sorted(glob.glob(HLE_PROBLEMS)):
        for p in rows(f):
            if p['id'] in used:
                cells[cell_of(p)] += 1
    queue, seen = collections.defaultdict(list), set()
    for f in cand_files:
        for p in rows(f):
            if p['id'] in used or p['id'] in excl or p['id'] in seen or p.get('status', 'ok') != 'ok':
                continue
            seen.add(p['id'])
            queue[cell_of(p)].append(p['id'])
    out = []
    while any(queue.values()):
        n = sum(cells.values()) + 1
        c = max((c for c in queue if queue[c]), key=lambda c: targets.get(c, 0.0) * n - cells[c])
        out.append((queue[c].pop(0), c))
        cells[c] += 1
    return out


def flat_text(m):
    c = m['content']
    if not isinstance(c, str):
        c = ''.join(x.get('text', '') for x in c)
    return {'role': m['role'], 'content': c}


def hle_row(p):
    from aa_evals.hle import prompts
    from m5.hle.traces import item_of
    msgs = prompts.build_messages(item_of(p), policy='by_type', text_only=True, system_role='system')
    return {'rid': f"hle:{p['id']}", 'group': f"hle:{p['id']}", 'messages': [flat_text(m) for m in msgs]}


def scicode_row(s):
    from m5.scicode.traces import to_problem
    n = len(to_problem(s)['sub_steps'])
    return {'problem_id': s['problem_id'], 'group': f"scicode:{s['problem_id']}", 'n_steps': n,
            'steps': list(range(1, n + 1)), 'spec': s}


def pid(source, p):
    return p['id'] if source == 'hle' else p['problem_id']


def write_jsonl(path, items):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    with tmp.open('w') as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    assert sum(1 for _ in tmp.open()) == len(items), tmp
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['surplus', 'fresh', 'tasks', 'order'])
    ap.add_argument('source', choices=['hle', 'critpt', 'scicode'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--gen', default='')
    ap.add_argument('--cands', default='')
    ap.add_argument('--exclude', default='', help='id files (one id per line) to leave out (decon, dedup)')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if a.action in ('surplus', 'fresh'):
        items, stats = surplus(a.source) if a.action == 'surplus' else (fresh(a.source, a.gen), {})
        used = pool_ids(a.source)
        items = [p for p in items if pid(a.source, p) not in used]
        write_jsonl(a.out, items)
        print(json.dumps({'source': a.source, 'candidates': len(items), **stats}))
        return
    excl = set()
    for f in (a.exclude.split(',') if a.exclude else []):
        excl |= set(Path(f).read_text().split())
    if a.action == 'order':
        assert a.source == 'hle', 'order: HLE only (the driver that balanced cells)'
        o = hle_order(a.cands.split(','), excl)
        Path(a.out).write_text(''.join(f"{i}\t{'/'.join(c)}\n" for i, c in o))
        print(json.dumps({'source': a.source, 'ordered': len(o), 'out': a.out}))
        return
    used, seen, items = pool_ids(a.source), set(), []
    for f in a.cands.split(','):
        for p in rows(f):
            i = pid(a.source, p)
            if i in used or i in excl or i in seen:
                continue
            seen.add(i)
            items.append(p)
    items.sort(key=lambda p: order_key(f'{a.source}:{pid(a.source, p)}'))   # hash order: a prefix is a uniform sample
    if a.limit:
        items = items[:a.limit]
    out = Path(a.out)
    if a.source == 'hle':
        write_jsonl(out / 'hle.jsonl', [hle_row(p) for p in items])
    elif a.source == 'scicode':
        write_jsonl(out / 'scicode.jsonl', [scicode_row(s) for s in items])
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'critpt.txt').write_text(''.join(pid('critpt', p) + '\n' for p in items))
        write_jsonl(out / 'critpt_problems.jsonl', items)
    print(json.dumps({'source': a.source, 'tasks': len(items), 'excluded': len(excl), 'out': str(out)}))


if __name__ == '__main__':
    main()
