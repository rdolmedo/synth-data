"""Finishing window: the Pi finishing resamples of every suite on one server, rounds back to back at max concurrency
(the 11-22 window: fin_orch.py + fin_final.py). Per suite, round k+1 starts as soon as every run of round k is done;
its tasks are the traces with no natural finish yet (resample.remaining(), read in parallel). A round with fewer than
--min-traces left is skipped under the no-tails rule (its traces train on their last attempt; the count is logged), as
is everything past --max-round. A round is done when every run of it is complete (no active claim, no pending
infrastructure retry) on two ticks in a row. When every suite is through, --release drains the server (verified: no
live session on it, vLLM idle) and releases it, then removes the finished suites' finishing workers.
--max-in-flight is per run (one run per suite and trace; TB: split over its part bundles): the server's own queue
bounds the total.

  python -m m5.ds.finish --registry m5ds-g2 [--suites gdpval,tb,...] [--max-round 4] [--min-traces 300]
                         [--max-in-flight 800] [--burst 400] [--release] [--dry-run]

The suites' inputs (python -m m5.ds.resample inputs <suite>) must exist. Run it on the login node (it only scans files
and launches pi_eval runs); the server must be healthy before workers claim (pi_eval waits otherwise).
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

from m5.ds import ops, resample as RS
from m5.ds.common import PI


def round_runs(suite, k):
    return sorted((RS.FIN / suite / 'runs' / f'm5ds_{suite}_fin').glob(f'r{k}-a*'))


def last_round(suite):
    """The highest round with runs (1: none yet; the original trace is attempt 1)."""
    ks = [int(p.name[1:].split('-', 1)[0]) for p in (RS.FIN / suite / 'runs' / f'm5ds_{suite}_fin').glob('r*-a*')
          if p.name[1:].split('-', 1)[0].isdigit()]
    return max(ks, default=1)


def round_done(suite, k):
    return all(ops.run_complete(r) for r in round_runs(suite, k))


def traces(suite):
    return sorted(p.name.split('.a')[1].split('.')[0] for p in (RS.FIN / suite).glob('replay_index.a*.json'))


def step(a, state, log, jobs=None):
    """Advance every suite once; -> True when all are through. `jobs` (ops.worker_jobs()): warn about a running round
    with no worker left."""
    for s in a.suites:
        st = state.setdefault(s, {})
        if st.get('through'):
            continue
        k = last_round(s)
        if not round_done(s, k):
            st['done'] = [k, 0]
            if jobs is not None and k > 1 and not any(b == f'm5ds_{s}_fin' and r.startswith(f'r{k}-') for b, r in jobs):
                log(f'{s}: round {k} unfinished and NO worker left (pi_eval run --resubmit to revive)')
            continue
        seen = st.get('done', [k, 0])
        st['done'] = [k, seen[1] + 1 if seen[0] == k else 1]
        if k > 1 and st['done'][1] < 2:   # claims, retries and outcomes are separate files on /data: look twice
            continue
        if k >= a.max_round:
            st['through'] = f'round {k} done (max {a.max_round})'
            log(f'{s}: {st["through"]}')
            continue
        nxt = k + 1
        left = sum(len(RS.remaining(s, j, nxt, a.scan_workers)) for j in traces(s))
        if left == 0:
            st['through'] = f'nothing left after round {k}'
        elif nxt > 2 and left < a.min_traces:
            st['through'] = f'round {nxt} SKIPPED (no tails): {left} traces < {a.min_traces}; they keep their last attempt'
        if st.get('through'):
            log(f'{s}: {st["through"]}')
            continue
        log(f'{s}: launching round {nxt} ({left} traces)')
        ns = argparse.Namespace(suite=s, registry=a.registry, round=nxt, max_in_flight=a.max_in_flight,
                                burst=a.burst, bundle=getattr(a, 'bundle', ''), dry_run=a.dry_run,
                                warn=getattr(a, 'warn', 0), effort=getattr(a, 'effort', ''))
        RS.launch(ns)
        if a.dry_run:
            st['through'] = f'dry run: round {nxt} would launch'
    return all(state[s].get('through') for s in a.suites)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--registry', required=True)
    ap.add_argument('--suites', default=','.join(PI))
    ap.add_argument('--max-round', type=int, default=4)
    ap.add_argument('--min-traces', type=int, default=0, help='skip a round (after the first) with fewer traces left')
    ap.add_argument('--max-in-flight', type=int, default=800, help='per run (suite x trace), not per server')
    ap.add_argument('--burst', type=int, default=400)
    ap.add_argument('--scan-workers', type=int, default=8)
    ap.add_argument('--every', type=float, default=60)
    ap.add_argument('--release', action='store_true', help='at the end: release the server and remove the finishing workers')
    ap.add_argument('--log-dir', default=str(ops.LOGS))
    ap.add_argument('--members', default=str(ops.MEMBERS), help='aggregate members file (--release: marks the server drain)')
    ap.add_argument('--flat-members', default=str(ops.FLAT_MEMBERS))
    ap.add_argument('--warn', type=int, default=0, help='the traces\' warning (default common.TRAIN_CAP)')
    ap.add_argument('--effort', default='', help='the traces\' reasoning effort (default common.EFFORT)')
    ap.add_argument('--root', default='', help='FIN root other than /data/aai/m5ds/fin')
    ap.add_argument('--bundle', default='', help='task bundle of the traces (default the suite\'s; ds-e50: the extra '
                                                   'GDPval tasks have their own bundle, finished from their own root)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.root:
        RS.FIN = Path(a.root)
    a.suites = [s for s in a.suites.split(',') if s]
    assert not a.bundle or (len(a.suites) == 1 and a.suites != ['tb']), ('--bundle: one non-TB suite', a.suites)
    log = ops._logger(Path(a.log_dir) / 'finish.log')
    missing = [s for s in a.suites if not (RS.FIN / s / 'inputs.json').exists()]
    if missing:
        raise SystemExit(f'no finishing inputs for {missing}: python -m m5.ds.resample inputs <suite> first')
    def jobs():
        if a.dry_run:
            return None
        try:
            return ops.worker_jobs()
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:   # one bad condor_q: skip the liveness check
            log(f'condor_q failed ({e!r}): no worker check this tick')
            return None
    state = {}
    while True:
        try:
            if step(a, state, log, jobs()):
                break
        except OSError as e:   # a /data hiccup reading a queue: the next tick reads it again
            log(f'tick failed: {e!r}')
        RS._LEFT.clear()   # the next tick sees the newest trials
        time.sleep(a.every)
    log('finishing through: ' + '; '.join(f'{s} {state[s]["through"]}' for s in a.suites))
    if a.release and not a.dry_run:
        released = ops.cmd_drain_release(argparse.Namespace(
            names=[a.registry], reason='finishing window done', apply=True, log_dir=a.log_dir, members=a.members,
            flat_members=a.flat_members, runs_root=[RS.FIN / s / 'runs' for s in a.suites], max_drain_min=60), {})
        mine = {f'm5ds_{s}_fin' for s in a.suites}
        fin = [j['id'] for (bench, _), js in ops.worker_jobs().items() if bench in mine for j in js]
        ops.condor_rm(fin, log)
        log(f'removed {len(fin)} finishing workers of {sorted(mine)}')
        if a.registry not in released:
            log(f'{a.registry} NOT RELEASED (drain timed out or condor_rm failed): it is still running, release it')
            print(json.dumps(state))
            raise SystemExit(2)
    print(json.dumps(state))


if __name__ == '__main__':
    main()
