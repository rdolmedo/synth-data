"""Finishing resamples of the Pi traces that were warned and did not finish naturally (user 2026-11-15: k=4 attempts, the
first natural finish is kept, else the last; non-finishers train too), as the Super second traces'
(/data/aai/m5/ladder/t2/build_resample_inputs.py + finish/launch_pi.py --kind t2fin): the original trace is
attempt 1; rounds 2..4 replay it up to its warning point in a fresh sandbox (real tools, the original charges, so the
replay reaches the threshold at the same message) and let DeepSeek finish live under the same budget and notices.
Each trace index (attempt __a0 / __a1 of a task) gets its own replay index and runs (pi_eval keys replays by task).

  python -m m5.ds.resample inputs <suite> [--records records/pi/<suite>.jsonl]       # -> fin/<suite>/inputs, index
  python -m m5.ds.resample launch <suite> --registry R --round k [--max-in-flight N] [--burst 400] [--dry-run]

Round k's tasks are the trace's tasks with no natural finish in rounds 2..k-1: remaining() reads every earlier trial in
parallel (--scan-workers; the serial scan took 13 min per round with the server idle, 11-22). New runs start at
--burst 400 new sessions per minute (pi_eval's 32 held ~130 sessions per run in the finishing window, 11-22).
m5/ds/finish.py runs the rounds back to back on one server.
"""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from m5.ds.common import ALLOW, EFFORT, ROOT, TASKS, TRAIN_CAP
from m5.ds import launch_pi as LP
from tbshared import runpack   # earlier rounds may be packed runs (#706)

sys.path[:0] = ['/data/aai/m5/ladder/finish']
FIN = ROOT / 'fin'


def native_ids(m):
    import build_inputs as FB   # Super-tokenizer ids of the body (+ EOS): the 'super' budget unit of the replayed usage
    return FB.native_ids(m)


def inputs(suite, records, effort=''):
    out = FIN / suite / 'inputs'
    out.mkdir(parents=True, exist_ok=True)
    index, kinds, skipped = collections.defaultdict(dict), collections.Counter(), collections.Counter()
    warns = set()
    for line in open(records):
        r = json.loads(line)
        m = r['meta']
        if not m.get('warned') or m.get('natural'):
            continue
        warn = int(m['warn'])
        warns.add(warn)
        at = next((k for k, c in enumerate(m['charges']) if c[1] >= warn), None)
        if at is None:
            skipped['no_warning_turn'] += 1
            continue
        wi = m['charges'][at][0]
        msgs, wts = r['messages'][:wi + 1], r['weights'][:wi + 1]
        replay, prev = [], 0
        for k, (i, after, _, wire_fr) in enumerate(m['charges'][:at + 1]):
            msg = msgs[i]
            charge = (min(after, warn) if k == at else after) - prev
            prev = after
            fr = 'tool_calls' if msg.get('tool_calls') else wire_fr
            replay.append({'message': msg, 'ids': native_ids(msg), 'finish_reason': fr, 'charge': max(0, charge)})
        w = msgs[wi]
        if wi in r['cut_spans']:
            kind = 'text' if (w.get('content') or '').strip() else 'reasoning'
            replay[-1]['finish_reason'] = 'length'
        elif w.get('tool_calls'):
            kind = 'tool'
        else:
            skipped[f'warning_turn_not_cut:{replay[-1]["finish_reason"]}'] += 1
            continue
        from m5.ds.records import parse_att
        task = parse_att(r['id'].rsplit('/', 1)[1])[0]   # <task>__a<j>__r<retry>
        j = str(r['trace'] - 1)   # records.run_trace: a '<id>.t2' relaunch run's __a0 is trace 2
        key = hashlib.sha256(r['id'].encode()).hexdigest()[:20]
        rec = {'id': r['id'], 'group': r['group'], 'task': task, 'trace': int(j) + 1, 'arm': suite, 'split': 'train',
               'source': 'ds', 'threshold': warn, 'cut': {'kind': kind, 'turn': len(replay) - 1, 'charged': warn},
               'tools': r.get('tools'), 'messages': msgs, 'weights': wts, 'replay': replay, 'key': key,
               'original': {'used': m['used'], 'end': m.get('end')}}
        (out / f'{key}.json').write_text(json.dumps(rec, ensure_ascii=False))
        assert task not in index[j], ('two traces of one task with one index', task, j)
        index[j][task] = str(out / f'{key}.json')
        kinds[kind] += 1
    for j, idx in index.items():
        (FIN / suite / f'replay_index.a{j}.json').write_text(json.dumps(idx, indent=1))
    # the traces' own warning(s) and effort: launch_one runs the finishing rounds at them (--warn / --effort must agree)
    s = {'suite': suite, 'inputs': {f'a{j}': len(v) for j, v in index.items()}, 'cut_kinds': dict(kinds), 'skipped': dict(skipped),
         'warn': sorted(warns), 'effort': effort or EFFORT}
    (FIN / suite / 'inputs.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s), flush=True)


def natural(tar):
    try:
        with runpack.open_tar(tar) as tf:
            m = [x for x in tf.getmembers() if x.name.endswith('pi-cont16k/response-budget-wire.jsonl')]
            W = [json.loads(l) for l in tf.extractfile(m[-1]).read().decode('utf-8', 'replace').splitlines() if l.strip()]
    except Exception:
        return False
    T = [w for w in W if 'turn' in w]
    if not T or W[-1].get('synthetic'):
        return False
    c = (T[-1].get('response') or {}).get('choices', [{}])[0]
    return c.get('finish_reason') == 'stop' and not (c.get('message') or {}).get('tool_calls')


def _natural_task(tar):
    """The attempt's task if its trial finished naturally, else None (a worker of remaining()'s pool)."""
    from m5.ds.records import parse_att
    return parse_att(Path(tar).parent.name)[0] if natural(tar) else None


SCAN_WORKERS = 8
_LEFT = {}   # (FIN, suite, j, round) -> remaining(): finish.py counts a round, then launch() reuses the scan


def remaining(suite, j, rnd, workers=None):
    """Trace j's tasks with no natural finish in rounds 2..rnd-1 (sorted)."""
    key = (str(FIN), suite, str(j), rnd)
    if key not in _LEFT:
        left = set(json.loads((FIN / suite / f'replay_index.a{j}.json').read_text()))
        tars = [t for k in range(2, rnd) for t in
                runpack.attempt_files([str(FIN / suite / 'runs' / f'm5ds_{suite}_fin' / f'r{k}-a{j}*')])]
        n = workers or SCAN_WORKERS
        if n > 1 and len(tars) > 64:
            with ProcessPoolExecutor(n) as ex:
                done = set(ex.map(_natural_task, tars, chunksize=16))
        else:
            done = {_natural_task(t) for t in tars}
        _LEFT[key] = sorted(left - done)
    return _LEFT[key]


def launch(a):
    assert a.round >= 2, 'rounds start at 2 (the original trace is attempt 1)'
    runs = FIN / a.suite / 'runs'
    for idx in sorted((FIN / a.suite).glob('replay_index.a*.json')):
        j = idx.name.split('.a')[1].split('.')[0]
        left = remaining(a.suite, j, a.round)
        if not left:
            print(a.suite, f'a{j}', 'round', a.round, ': nothing left')
            continue
        # TB: one run per part bundle (every pi_eval worker extracts its whole bundle; the full one is 9.5 GB)
        parts = ([(f'-p{i}', str(TASKS / 'tb' / f'part-{i}.tar'), set((TASKS / 'tb' / f'part-{i}.txt').read_text().split()))
                  for i in range(len(list((TASKS / 'tb').glob('part-*.txt'))))]
                 if a.suite == 'tb' and not a.bundle else [('', a.bundle, None)])
        share = max(1, a.max_in_flight // len(parts))   # --max-in-flight is per suite and trace, split over TB's parts
        for suffix, bundle, members in parts:
            tasks = [t for t in left if members is None or t in members]
            if tasks:
                launch_one(a, idx, j, f'r{a.round}-a{j}{suffix}', tasks, bundle, runs, share)


def budget_for(a):
    """(warn, effort) of a finishing launch: the traces' own, recorded by inputs() in inputs.json (older inputs without
    them: common.TRAIN_CAP / EFFORT, the m5ds campaign's); an explicit --warn / --effort must agree with them."""
    rec = {}
    p = FIN / a.suite / 'inputs.json'
    if p.exists():
        rec = json.loads(p.read_text())
    warns = rec.get('warn') or [TRAIN_CAP[a.suite]]
    assert len(warns) == 1, (a.suite, 'traces with several warnings in one inputs set', warns)
    warn, effort = warns[0], rec.get('effort') or EFFORT
    want_w, want_e = getattr(a, 'warn', 0), getattr(a, 'effort', '')
    assert not want_w or want_w == warn, (a.suite, f'--warn {want_w} != the traces\' warning {warn} (inputs.json)')
    assert not want_e or want_e == effort, (a.suite, f'--effort {want_e} != the traces\' effort {effort} (inputs.json)')
    return warn, effort


def launch_one(a, idx, j, run_id, tasks, bundle, runs, max_in_flight):
    warn, effort = budget_for(a)
    inc = FIN / a.suite / f'{run_id}.tasks.txt'
    inc.write_text('\n'.join(tasks) + '\n')
    ns = argparse.Namespace(suite=a.suite, run_id=run_id, registry=a.registry, tasks=str(inc), attempts=1,
                            max_in_flight=min(len(tasks), max_in_flight), burst=getattr(a, 'burst', 400), workers=0, bundle=bundle,
                            wall_cap=LP.WALL_CAP, warn=warn, effort=effort)
    cmd, n, budget = LP.command(ns)
    cmd[cmd.index('--seed-namespace') + 1] = f'm5ds-{a.suite}-fin-{run_id}'
    cmd[cmd.index('--bench') + 1] = f'm5ds_{a.suite}_fin'
    cmd += ['--harbor-env', 'PI_RESPONSE_REPLAY_INDEX=' + str(idx)]
    (FIN / a.suite / f'{run_id}.command.json').write_text(json.dumps(cmd, indent=1))
    print(a.suite, run_id, n, 'tasks; budget', budget, flush=True)
    if a.dry_run:
        return
    env = {**os.environ, 'AA_RUNS_ROOT': str(runs), 'PYTHONPATH': str(LP.CODE), 'PYTHONDONTWRITEBYTECODE': '1'}
    p = subprocess.run(cmd, cwd=LP.CODE, env=env, capture_output=True, text=True)
    (FIN / a.suite / f'{run_id}.launch.log').write_text(p.stdout + p.stderr)
    print(p.stdout[-1500:], p.stderr[-1500:], flush=True)
    assert p.returncode == 0


def main():
    global FIN, SCAN_WORKERS
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['inputs', 'launch'])
    ap.add_argument('suite')
    ap.add_argument('--records', default='')
    ap.add_argument('--registry', default='')
    ap.add_argument('--round', type=int, default=2)
    ap.add_argument('--max-in-flight', type=int, default=160)
    ap.add_argument('--burst', type=int, default=400, help='new sessions per minute per run (default %(default)s)')
    ap.add_argument('--scan-workers', type=int, default=SCAN_WORKERS, help='processes reading earlier trials')
    ap.add_argument('--bundle', default='')
    ap.add_argument('--root', default='', help='FIN root other than /data/aai/m5ds/fin (pilot)')
    ap.add_argument('--warn', type=int, default=0, help='launch: the traces\' warning; default the one inputs.json recorded (must agree)')
    ap.add_argument('--effort', default='', help='inputs: the traces\' reasoning effort, recorded (default common.EFFORT); launch: must agree')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    SCAN_WORKERS = a.scan_workers
    if a.root:
        FIN = Path(a.root)
    if a.action == 'inputs':
        inputs(a.suite, a.records or str(ROOT / 'records' / 'pi' / f'{a.suite}.jsonl'), a.effort)
    else:
        launch(a)


if __name__ == '__main__':
    main()
