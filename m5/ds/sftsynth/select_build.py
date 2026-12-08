"""sft-synth final selection: from every built record (build/all) to the delivered records set (records/), the m5ds
layout (records/{flat,pi,fin_pi}/<suite>.jsonl) that sft/mixv2 reads alongside /data/aai/m5ds/records.

Rules (all sources): a task is kept only with both DS traces (M=2; SciCode: both traces of every step of the chain),
not excluded by decontamination (surplus + fresh passes), the pool near-duplicate check, and (CritPt) not one of the
tail-killed M5 surplus problems. CritPt: trace 1 must have submitted (verifier reward 1 = /work/answer.py written; the
M5 CritPt rule with the teacher swapped). HLE: the trace driver's --balance order (m5.ds.extra order) over the
eligible tasks, prefix up to the HLE token target (measured Snowball tokens); CritPt and SciCode: every eligible task.

  python select_build.py select      # build/all/{records,pool} -> records/, tasks/final/, build/select.json
"""
import collections, glob, json, os, subprocess, sys
from pathlib import Path

from tbshared import runpack   # pi_eval runs may be packed once finished (#706)

S = Path('/data/aai/sftsynth')
B = S / 'build'
TARGET_HLE = 287e6
EXCL = {
    'hle': ['decon/hle-surplus/excl.ids', 'decon/hle-fresh/excl.ids', 'dupcheck/hle-dups.ids'],
    'critpt': ['decon/critpt-surplus/excl.ids', 'decon/critpt-fresh-all/excl.ids', 'dupcheck/critpt-dups.ids',
               'cands/critpt-tailkilled.ids'],
    'scicode': ['decon/scicode-surplus/excl.ids', 'decon/scicode-fresh/excl.ids'],
}


def ids(paths):
    out = set()
    for p in paths:
        f = S / p
        assert f.exists(), f'missing exclusion list {f}'
        out |= set(f.read_text().split())
    return out


def tokens(suite):
    t = collections.defaultdict(int)
    for l in open(B / 'all/pool' / suite / 'index.jsonl'):
        r = json.loads(l)
        t[r['id']] = r['n_tokens']
    return t


def recs(path):
    for l in open(path):
        yield json.loads(l)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    with tmp.open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    assert sum(1 for _ in tmp.open()) == len(rows)
    tmp.replace(path)


def fed_rows(suite):
    out = {}
    for d in sorted(S.glob('tasks/*')):
        if d.name == 'final':
            continue
        f = d / f'{suite}.jsonl'
        if f.exists():
            for l in open(f):
                r = json.loads(l)
                out.setdefault(r['group'], r)
    return out


def critpt_submitted(rec):
    """trace-1 attempt's verifier reward (outcome.json next to the trial archive)."""
    run, att = rec['id'].split('/')[-2], rec['id'].split('/')[-1]
    for root in (S / 'runs/m5ds_critpt', S / 'pilot/runs/m5ds_critpt'):
        o = root / run / 'attempts' / att / 'outcome.json'
        if runpack.exists(o):   # a packed run (#706): from its zip
            return json.loads(runpack.read_bytes(o)).get('reward') == 1.0
    return False


def main():
    only = sys.argv[2].split(',') if len(sys.argv) > 2 else ['hle', 'critpt', 'scicode']
    stats = json.loads((B / 'select.json').read_text()) if (B / 'select.json').exists() else {}
    if 'scicode' in only:
        scicode(stats)
    if 'critpt' in only:
        critpt(stats)
    if 'hle' in only:
        hle(stats)
    finish_lists(stats, only)


def scicode(stats):
    # ---- SciCode
    ex, tok = ids(EXCL['scicode']), tokens('scicode')
    steps = {g: r['n_steps'] for g, r in fed_rows('scicode').items()}
    by = collections.defaultdict(list)
    for r in recs(B / 'all/records/flat/scicode.jsonl'):
        by[r['group']].append(r)
    keep, why = [], collections.Counter()
    for g, rs in by.items():
        if g.split(':', 1)[1] in ex: why['excluded'] += 1; continue
        if g not in steps: why['not_fed'] += 1; continue
        have = {(int(r['source_record'].rsplit('.', 1)[1]), r['trace']) for r in rs}
        if len(have) != 2 * steps[g] or len(rs) != len(have): why['incomplete_m2'] += 1; continue
        keep += rs; why['kept'] += 1
    write(S / 'records/flat/scicode.jsonl', keep)
    stats['scicode'] = {**why, 'records': len(keep), 'snowball_tokens': sum(tok[r['id']] for r in keep)}


def critpt(stats):
    # ---- CritPt
    ex, tok = ids(EXCL['critpt']), tokens('critpt')
    by = collections.defaultdict(dict)
    for f in (B / 'all/records/pi/critpt.jsonl', B / 'all/records/pi/critpt-pilot.jsonl'):
        for r in recs(f):
            by[r['group']].setdefault(r['trace'], r)
    keep, why = [], collections.Counter()
    for g, tr in by.items():
        t = g.split(':', 1)[1]
        if t in ex: why['excluded'] += 1; continue
        if set(tr) != {1, 2}: why['incomplete_m2'] += 1; continue
        if not critpt_submitted(tr[1]): why['trace1_no_submit'] += 1; continue
        keep += [tr[1], tr[2]]; why['kept'] += 1
    write(S / 'records/pi/critpt.jsonl', keep)
    stats['critpt'] = {**why, 'records': len(keep), 'snowball_tokens': sum(tok[r['id']] for r in keep)}


def hle(stats):
    # ---- HLE: balance order over eligible tasks, prefix to the target
    ex, tok = ids(EXCL['hle']), tokens('hle')
    by = collections.defaultdict(dict)
    for r in recs(B / 'all/records/flat/hle.jsonl'):
        by[r['group']].setdefault(r['trace'], r)
    eligible = {g for g, tr in by.items() if set(tr) == {1, 2} and g.split(':', 1)[1] not in ex}
    elig_ids = B / 'hle-eligible-excl.ids'   # everything NOT eligible, for the order's --exclude
    allp = set()
    for f in (S / 'cands/hle-surplus.jsonl', S / 'cands/hle-fresh-final.jsonl'):
        allp |= {json.loads(l)['id'] for l in open(f)}
    elig_ids.write_text(''.join(i + '\n' for i in sorted(allp - {g.split(':', 1)[1] for g in eligible})))
    order = B / 'hle-order.txt'
    subprocess.run(['/home/user/python-3.11/bin/python3', '-m', 'm5.ds.extra', 'order', 'hle', '--cands',
                    f'{S}/cands/hle-surplus.jsonl,{S}/cands/hle-fresh-final.jsonl', '--out', str(order),
                    '--exclude', str(elig_ids)], cwd='/opt/aai/worktrees/sft-synth', check=True)
    keep, tot, cells = [], 0, collections.Counter()
    for line in open(order):
        i, cell = line.rstrip('\n').split('\t')
        if tot >= TARGET_HLE:
            break
        tr = by[f'hle:{i}']
        keep += [tr[1], tr[2]]
        tot += tok[tr[1]['id']] + tok[tr[2]['id']]
        cells[cell.split('/')[0]] += 1
    write(S / 'records/flat/hle.jsonl', keep)
    stats['hle'] = {'eligible': len(eligible), 'kept': len(keep) // 2, 'partition': dict(cells), 'records': len(keep),
                    'snowball_tokens': tot, 'excluded_or_incomplete': len(by) - len(eligible)}


def finish_lists(stats, only):
    for s in only:
        p = S / 'records' / ('pi' if s == 'critpt' else 'flat') / f'{s}.jsonl'
        groups = sorted({json.loads(l)['group'] for l in open(p)})
        (S / 'tasks/final').mkdir(parents=True, exist_ok=True)
        (S / 'tasks/final' / f'{s}.txt').write_text(''.join(g + '\n' for g in groups))
    (B / 'select.json').write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()   # select_build.py select [hle,critpt,scicode]
