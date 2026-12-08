"""Production launcher of the m5ds campaign.

  python -m m5.ds.prod serve <name> --role pi|flat [--gpus 4] [--dry-run]
       DeepSeek server m5ds-<name>: --pipeline task-synthesis, 4xB200, bid 63; role pi adds --cpus 40 --allow-shape
       (Pi synthesis at the profile's 20 CPUs contends for host CPU, and adds --api-server-count 12:
       task_synthesis/serve/serve_teacher.py). Never
       2xB200: DeepSeek V4.1 Flash on 2 GPUs keeps 1.1M KV tokens per rank (17.9M on 4), so it thrashes on long
       contexts.

Every task runs in production (effort max); the pilot (effort high) stays pilot-only (coordinator 2026-11-21: no mixed
efforts in m5ds-full).

  python -m m5.ds.prod flat <suite> --registries m5ds-a,m5ds-b --jobs N [--workers W] [--code DIR] [--dry-run]
  python -m m5.ds.prod pi <suite> --registry m5ds-c --part i/n --run-id ID [--max-in-flight M] [--dry-run]
       (TB: --part i/8 takes tasks/tb/part-<i> and its bundle; others take every n-th task from i)
       [--slots S] (worker CPUs/RAM come from pipeline.json's DeepSeek-teacher shapes, launch_pi.SHAPE_KEY; RAM scales
       per slot, so far below the default slots a worker can get less RAM than its flat base needs)
       [--missing] relaunch on new code: only the (task, trace) pairs no run has done or has in flight; runs '<id>'
       (both traces), '<id>.t1' / '<id>.t2' (one trace, own seeds), the in-flight cap split by attempts. Refuses while
       an older run with these tasks still claims (stop it with pi_eval run.py --stop) or when a run dir exists.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from m5.ds.common import FLAT, PI, ROOT, TASKS

def flat(a):
    code = a.code or str(ROOT / 'code' / (ROOT / 'code' / 'CURRENT').read_text().strip())
    for i in range(a.jobs):
        cmd = ['condor_submit_bid', '36', '-a', f'NAME={a.suite}-{i}of{a.jobs}', '-a', f'SUITE={a.suite}',
               '-a', f'REG={a.registries}', '-a', f'WORKERS={a.workers}', '-a', f'SHARD={i}/{a.jobs}',
               '-a', f'CODE={code}', '-a', 'TASKS=', '-a', f'EXTRA={a.extra}', '-a', f'MEM_GB={a.mem}',
               str(ROOT / 'jobs' / 'gen_flat.sub')]
        print(' '.join(cmd))
        if not a.dry_run:
            subprocess.run(cmd, check=True, cwd='/tmp')


def serve(a):
    assert a.gpus == 4, '2xB200 DeepSeek has 1.1M KV tokens per rank (17.9M on 4xB200): it thrashes on this workload'
    cmd = [sys.executable, '-m', 'task_synthesis.serve.serve_teacher', 'submit', '--pipeline', 'task-synthesis',
           '--teacher', 'deepseek-v41-flash-1017', '--name', a.suite, '--gpus', str(a.gpus), '--bid', str(a.bid), '--hours', '12']
    if a.role == 'pi':   # 40 CPUs + 12 API servers: 4 single-threaded API servers saturate on Pi chat requests
        cmd += ['--cpus', '40', '--allow-shape', '--tunables', json.dumps({'extra_args': ['--api-server-count', '12']})]
    if a.dry_run:
        cmd.append('--dry-run')
    print(' '.join(cmd))
    subprocess.run(cmd, check=True)


STALE_SEC = 1200   # a claim untouched this long has no live worker (pi_eval's reap_stale age)


def traces_done(suite, runs_root=None):
    """(done, active): task -> {trace} with a finished, non-infrastructure attempt in any run of the suite, read as
    records.py reads them (attempts/<k>/trial.tar.gz + outcome.json, so an outcome that only reached outcome.json
    counts), and task -> {trace} claimed now by a live worker (claim dir touched within STALE_SEC; an orphaned claim
    is not in flight). Trace numbering as records.run_trace: __a<k> is trace k+1, a '<id>.t<k>' run holds trace k."""
    from m5.ds.records import parse_att, run_trace
    from tbshared import runpack   # finished runs may be packed (#706): read from their zip
    done, active = collections.defaultdict(set), collections.defaultdict(set)
    now = time.time()
    for run in (Path(runs_root) if runs_root else ROOT / 'runs' / f'm5ds_{suite}').glob('*'):
        t = runpack.RunTree(run)
        if not t.isdir('queue'):
            continue
        finished = set()
        for o in t.glob('attempts/*/outcome.json'):
            att = o.parent
            finished.add(att.name)
            try:
                r = json.loads(runpack.read_bytes(o))
            except ValueError:
                continue
            if r.get('infrastructure_failure') or not runpack.exists(att / 'trial.tar.gz'):
                continue
            task, k, _ = parse_att(att.name)
            done[task].add(run_trace(run.name, k))
        finished |= {f.name[:-5] for f in t.glob('queue/done/*.json')}
        if t.is_packed:   # finished: no live claim
            continue
        for c in (run / 'queue' / 'claims').glob('*') if (run / 'queue' / 'claims').exists() else []:
            if c.name in finished:
                continue
            try:
                t = max(p.stat().st_mtime for p in [c, *c.iterdir()])
            except (FileNotFoundError, ValueError):
                continue
            if now - t <= STALE_SEC:
                task, k, _ = parse_att(c.name)
                active[task].add(run_trace(run.name, k))
    return done, active


def plan_missing(tasks, done, active):
    """-> (both, only1, only2): tasks that need both traces, only trace 1, only trace 2 (neither done nor in flight)."""
    out = ([], [], [])
    for t in tasks:
        need = {1, 2} - done.get(t, set()) - active.get(t, set())
        if need == {1, 2}:
            out[0].append(t)
        elif need:
            out[next(iter(need))].append(t)
    return out


def launch(a, tasks, run_id, attempts, extra):
    lst = ROOT / 'runs' / 'tasks' / f'{a.suite}.{run_id}.txt'
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text('\n'.join(tasks) + '\n')
    cmd = [sys.executable, '-m', 'm5.ds.launch_pi', a.suite, '--registry', a.registry, '--run-id', run_id,
           '--tasks', str(lst), '--max-in-flight', str(a.max_in_flight), '--burst', str(a.burst),
           '--attempts', str(attempts)] + extra
    if a.slots:
        cmd += ['--slots', str(a.slots)]
    if a.replica_choice:
        cmd += ['--replica-choice', a.replica_choice]
    if a.dry_run:
        cmd.append('--dry-run')
    print(len(tasks), 'tasks:', ' '.join(cmd))
    if tasks:
        subprocess.run(cmd, check=True)


def pi(a):
    i, n = map(int, a.part.split('/'))
    extra = []
    if a.suite == 'tb':
        tasks = (TASKS / 'tb' / f'part-{i}.txt').read_text().split()
        extra = ['--bundle', str(TASKS / 'tb' / f'part-{i}.tar')]
    else:
        tasks = [t for j, t in enumerate((TASKS / f'{a.suite}.txt').read_text().split()) if j % n == i]
    if not a.missing:
        return launch(a, tasks, a.run_id, 2, extra)
    # relaunch (11-22: new code, e.g. the proxy's local detokenize): only the (task, trace) pairs that no run has done
    # and no live worker has in flight. The older runs must be stopped first (run.py --stop: their running attempts
    # finish, nothing new is claimed), else they keep claiming what this launches; relaunch again after they drain.
    runs = ROOT / 'runs' / f'm5ds_{a.suite}'
    mine = set(tasks)

    def shares_tasks(r):   # a live run of another part (e.g. this relaunch's other parts) claims none of these tasks
        try:
            return any(l.split()[0] in mine for l in (r / 'queue' / 'items.txt').read_text().splitlines() if l.strip())
        except OSError:
            return True
    live = [r.name for r in runs.glob('*') if (r / 'queue').is_dir() and not (r / 'STOP_WORKERS').exists()
            and shares_tasks(r)]
    if live:
        sys.exit(f'refusing --missing: runs of {a.suite} with these tasks still claim (no STOP_WORKERS): {", ".join(sorted(live))}; '
                 f'stop them first (pi_eval run.py --stop)')
    ids = [a.run_id, f'{a.run_id}.t1', f'{a.run_id}.t2']
    taken = [i for i in ids if (runs / i).exists()]
    if taken:
        sys.exit(f'refusing --missing: run dir(s) exist: {", ".join(taken)} (pi_eval would resume them and ignore the '
                 f'new task list); pick a new --run-id')
    done, active = traces_done(a.suite)
    both, one1, one2 = plan_missing(tasks, done, active)
    n_att = 2 * len(both) + len(one1) + len(one2)
    print(f'{a.suite} part {a.part}: {len(tasks)} tasks; to launch: {len(both)} both traces, {len(one1)} trace 1 only, '
          f'{len(one2)} trace 2 only ({n_att} attempts); {sum(1 for t in tasks if active.get(t))} with a trace in '
          f'flight', flush=True)
    cap = a.max_in_flight   # one budget for the three runs on one registry, split by their attempts
    for lst, rid, att in ((both, a.run_id, 2), (one1, f'{a.run_id}.t1', 1), (one2, f'{a.run_id}.t2', 1)):
        if lst:
            a.max_in_flight = max(1, round(cap * att * len(lst) / max(1, n_att)))
            launch(a, lst, rid, att, extra)
    a.max_in_flight = cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['flat', 'pi', 'serve'])
    ap.add_argument('suite', nargs='?')
    ap.add_argument('--registries', default='')
    ap.add_argument('--registry', default='')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--workers', type=int, default=1024)
    ap.add_argument('--mem', type=int, default=8, help='GB for a gen_flat job (GDP.pdf: 24, its prompts are large)')
    ap.add_argument('--code', default='')
    ap.add_argument('--extra', default='', help='flat: extra gen_flat arguments (e.g. --per-server 350)')
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--run-id', default='')
    ap.add_argument('--max-in-flight', type=int, default=1000)
    ap.add_argument('--burst', type=int, default=64)
    ap.add_argument('--missing', action='store_true', help='pi: only the traces no run of the suite has yet')
    ap.add_argument('--slots', type=int, default=0, help='pi: attempts per worker job (default: the measured shape)')
    ap.add_argument('--replica-choice', default='', choices=('', 'hash', 'least_loaded'),
                    help='pi: least_loaded with --registry m5ds-pi (the aggregate registry over all Pi servers)')
    ap.add_argument('--role', choices=['pi', 'flat'], default='pi', help='serve: the server\'s workload')
    ap.add_argument('--gpus', type=int, default=4)
    ap.add_argument('--bid', type=int, default=63, help='serve: condor bid (ab-decouple, user 11-25: 61)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    {'flat': lambda: flat(a), 'pi': lambda: pi(a), 'serve': lambda: serve(a)}[a.action]()


if __name__ == '__main__':
    main()
