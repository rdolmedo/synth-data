"""GDPval: place one run against fixed reference runs (c30's grading, #375/#378): one judged pair per finished
attempt per reference, in one A/B order.

  python -m aa_evals.gdpval.refs plan  --run RUN --pool POOL [--refs R1,R2]
  python -m aa_evals.gdpval.refs judge --run RUN --pool POOL [--judge-arm ARM] [--judge-endpoint SPEC] [--concurrency 16]
  python -m aa_evals.gdpval.refs fit   --pool POOL [--run RUN] [--judge-arm ARM]

This is c30's `aa-evals-coord/c30/ops/gdpval_refs/refs.py` (itself gdpval_pool_20261109's ladder.py), with the run,
the pool, the references and the arm as arguments; the draws are unchanged, so a c30 pool re-planned here is the same.
The default references are the two M3.6 runs every c30 model was placed against (#183).

plan:  for every finished attempt of RUN (pool.finished: status ok, render done), one pair per reference run: the
       reference attempt of the same task is drawn by sha256("ladder-ref|731|<run>|<task>|<repeat>|<ref run>")[:16]
       mod (number of finished reference repeats, sorted). Pair ids are pool.plan's (sides sorted). Each pair gets
       one order, by Stage 1's order hash: sha256("stage-order|731|<pair>")[:16] mod 2, 0 = AB. A reference with no
       finished attempt on the task skips that pair (counted in pool.json). The plan is frozen: plan refuses to
       overwrite pairs.jsonl.
judge: pool.judge_pool on just the planned (pair, order) items (the other order of every pair is marked done in
       memory). Pass 2 retries once every item without a winner (an error row, or no row after an infra exception).
       Retried rows are appended; the last row per (pair, order) is the result, and matches/<arm>.jsonl is rewritten
       that way if a retry happened (the raw log is kept beside it). Re-running judge resumes.
fit:   the run's AAI-open v0.1-v0.3 GDPval Elo: the 1-D MLE of its pool matches against the references held fixed at
       REF_ELO (1426.73 / 731.5), c30's fit and bootstrap (the c30 / c30n leaderboard rows; VERSIONS.md). Prints JSON.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from aa_evals.gdpval import pool as P
from aa_evals.gdpval.run import now

SEED = 731
REFS = ('m36-qwen38-xhigh-gdpval-full', 'm36-lightning-gdpval-full')
ARM = 'qwen38-27b-medium-pin'


def u(*parts) -> int:
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:16], 16)


def order_of(pid: str) -> str:
    return 'AB' if u('stage-order', SEED, pid) % 2 == 0 else 'BA'


def make_pairs(run: str, refs: list[str], fin: dict) -> tuple[list[dict], list[dict]]:
    """(pairs, skipped) from fin = {run id: {task: [finished repeats]}}."""
    pairs, skipped = [], []
    for tid, reps in sorted(fin[run].items()):
        for rep in sorted(reps):
            for ref in refs:
                rr = sorted(fin[ref].get(tid, []))
                if not rr:
                    skipped.append({'task_id': tid, 'repeat': rep, 'ref': ref})
                    continue
                orep = rr[u('ladder-ref', SEED, run, tid, rep, ref) % len(rr)]
                a, b = sorted([(run, rep), (ref, orep)])
                pid = f'{tid}|{a[0]}|{a[1]}|{b[0]}|{b[1]}'
                pairs.append({'pair': pid, 'task_id': tid, 'a': {'run': a[0], 'repeat': a[1]},
                              'b': {'run': b[0], 'repeat': b[1]}, 'order': order_of(pid)})
    assert len({p['pair'] for p in pairs}) == len(pairs)
    return pairs, skipped


def plan(run: str, pool: Path, refs: list[str]) -> dict:
    if (pool / 'pairs.jsonl').exists():
        raise SystemExit(f'{pool}/pairs.jsonl exists (frozen plan)')
    fin = {r: P.finished(r) for r in [run, *refs]}
    pairs, skipped = make_pairs(run, refs, fin)
    pool.mkdir(parents=True, exist_ok=True)
    meta = {'runs': [run, *refs], 'run': run, 'refs': list(refs), 'seed': SEED, 'planned_at': now(),
            'n_run_attempts': sum(map(len, fin[run].values())), 'n_pairs': len(pairs),
            'orders': {o: sum(p['order'] == o for p in pairs) for o in ('AB', 'BA')},
            'pairs_per_ref': {r: sum(r in (p['a']['run'], p['b']['run']) for p in pairs) for r in refs},
            'n_skipped': len(skipped), 'skipped': skipped,
            'ref_hash': 'sha256("ladder-ref|731|<run>|<task>|<repeat>|<ref run>")[:16] mod n finished ref repeats (sorted)',
            'order_hash': 'sha256("stage-order|731|<pair>")[:16] mod 2: 0 = AB, 1 = BA (as Stage 1)',
            'note': 'one order per pair; "order" in pairs.jsonl is the judged order'}
    (pool / 'pool.json').write_text(json.dumps(meta, indent=1) + '\n')   # before pairs.jsonl: that one freezes
    tmp = pool / 'pairs.jsonl.partial'
    tmp.write_text(''.join(json.dumps(p) + '\n' for p in pairs))
    tmp.rename(pool / 'pairs.jsonl')
    print(json.dumps({k: v for k, v in meta.items() if k != 'skipped'}), flush=True)
    return meta


# ------------------------------------------------------------------------------------------------ the fit
# The v0.1-v0.3 slot (the c30 / c30n leaderboard tables, VERSIONS.md's "v0.3 Elo (two refs)"): the run against the two
# references held FIXED at these Elos (AA's values on the 2026-11-10 scale), from its pool matches alone.
REF_ELO = {'m36-qwen38-xhigh-gdpval-full': 1426.73, 'm36-lightning-gdpval-full': 731.5}
PRIOR_MU, PRIOR_VAR = 1000.0, 1000.0 ** 2   # c30's weak normal prior (Elo units)
K = math.log(10) / 400


def fit_1d(r, y, w) -> float:
    """Weighted 1-D MLE of one player's Elo against opponents at fixed Elos r, scores y (1 win, 0.5 tie, 0 loss), with
    the prior N(PRIOR_MU, PRIOR_VAR). c30's fit (aa-evals-coord/status/gdpval_ladder.py `fit`), unchanged."""
    if w.sum() == 0:
        return float('nan')
    e = float(np.average(r, weights=w))
    for _ in range(100):
        p = 1 / (1 + 10 ** ((r - e) / 400))
        g = K * np.sum(w * (y - p)) - (e - PRIOR_MU) / PRIOR_VAR
        h = -K * K * np.sum(w * p * (1 - p)) - 1 / PRIOR_VAR
        step = g / h
        e -= step
        if abs(step) < 1e-6:
            break
    return e


def observations(pool: Path, run: str | None = None, arm: str = ARM,
                 ref_elo: dict[str, float] = REF_ELO) -> tuple[str, list[tuple[str, float, float]], int]:
    """(run, [(task, reference Elo, the run's score)], errors) from the pool's matches: the last row per (pair, order),
    rows with an error or no score_a counted as errors, only run-vs-reference pairs. `run` defaults to pool.json's."""
    if run is None:
        meta = json.loads((pool / 'pool.json').read_text())
        run = meta.get('run') or meta['runs'][0]
    last = {}
    for x in P.read_jsonl(pool / 'matches' / f'{arm}.jsonl'):
        last[(x['pair'], x.get('order'))] = x
    obs, err = [], 0
    for x in last.values():
        if x.get('error') or x.get('score_a') is None:
            err += 1
            continue
        a, b = x['a']['run'], x['b']['run']
        if a == run and b in ref_elo:
            obs.append((x['task_id'], ref_elo[b], float(x['score_a'])))
        elif b == run and a in ref_elo:
            obs.append((x['task_id'], ref_elo[a], 1 - float(x['score_a'])))
    return run, obs, err


def fit(pool: Path, run: str | None = None, arm: str = ARM, n_boot: int = 1000, seed: int = 0,
        ref_elo: dict[str, float] = REF_ELO) -> dict | None:
    """The run's v0.1-v0.3 GDPval Elo: fit_1d on its pool observations, and a task bootstrap (c30's: `n_boot`
    multinomial draws of the tasks, seed 0) for the 95% percentile CI and the SE. None without observations."""
    run, obs, err = observations(pool, run, arm, ref_elo)
    if not obs:
        return None
    tasks = sorted({o[0] for o in obs})
    tix = {t: i for i, t in enumerate(tasks)}
    r = np.array([o[1] for o in obs])
    y = np.array([o[2] for o in obs])
    t = np.array([tix[o[0]] for o in obs])
    est = fit_1d(r, y, np.ones(len(obs)))
    out = {'run': run, 'elo': est, 'ci95': None, 'se_elo': None, 'n_tasks': len(tasks), 'n_judged': len(obs),
           'n_errors': err}
    if n_boot:
        draws = np.random.default_rng(seed).multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), size=n_boot)
        boot = np.array([fit_1d(r, y, d[t].astype(float)) for d in draws])
        out.update(ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                   se_elo=float(boot.std(ddof=1)))
    return out


def judge(pool: Path, arm: str, endpoint: str | None, concurrency: int, images: int, deadline: float = 0.0) -> dict:
    out = pool / 'matches' / f'{arm}.jsonl'
    out.parent.mkdir(exist_ok=True)
    plan_rows = P.read_jsonl(pool / 'pairs.jsonl')
    wanted = {(r['pair'], r['order']) for r in plan_rows}
    other = [{'pair': r['pair'], 'order': 'BA' if r['order'] == 'AB' else 'AB', 'winner': '__not_judged__'}
             for r in plan_rows]
    orig = P.read_jsonl
    state = {'retry': False}

    def read_jsonl(path):
        rows = orig(path)
        if Path(path) == out:
            if state['retry']:   # an item without a winner is not done: judge it once more
                rows = [r for r in rows if r.get('winner')]
            return rows + other
        return rows

    if deadline:
        def stop():
            print(f'deadline {deadline} reached: exiting (budget cap)', flush=True)
            os._exit(3)
        timer = threading.Timer(max(0.0, deadline - time.time()), stop)
        timer.daemon = True
        timer.start()
    print(f'{len(wanted)} (pair, order) items wanted', flush=True)
    P.read_jsonl = read_jsonl
    try:
        asyncio.run(P.judge_pool(pool, arm, endpoint, concurrency, images))
        rows = orig(out)
        ok = {(r['pair'], r['order']) for r in rows if r.get('winner')}
        todo = wanted - ok
        print(now(), f'pass 1: {len(ok & wanted)} with a winner, {len(todo)} to retry', flush=True)
        if todo:
            state['retry'] = True
            asyncio.run(P.judge_pool(pool, arm, endpoint, concurrency, images))
            rows = orig(out)
            last = {}
            for r in rows:
                last[(r['pair'], r['order'])] = r
            if len(last) < len(rows):
                raw = out.with_name(out.stem + '.raw.jsonl')
                raw.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                tmp = out.with_name(out.name + '.partial')
                tmp.write_text(''.join(json.dumps(r) + '\n' for r in last.values()))
                tmp.rename(out)
            ok = {k for k, r in last.items() if r.get('winner')}
    finally:
        P.read_jsonl = orig
    res = {'wanted': len(wanted), 'with_winner': len(ok & wanted), 'failures': len(wanted - ok)}
    print(now(), f"final: {res['with_winner']} of {res['wanted']} with a winner; failures {res['failures']}", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what', choices=['plan', 'judge', 'fit'])
    ap.add_argument('--run', help="the GDPval run to place, e.g. c31-gemma26-gdpval (fit: default pool.json's)")
    ap.add_argument('--pool', required=True, help='pool name under runs/gdpval/_pools, e.g. c31-refs-gemma26')
    ap.add_argument('--refs', default=','.join(REFS), help='reference runs (comma-separated)')
    ap.add_argument('--judge-arm', default=ARM)
    ap.add_argument('--judge-endpoint', default=None, help="default: the arm's server")
    ap.add_argument('--concurrency', type=int, default=16)
    ap.add_argument('--judge-images', type=int, default=1)
    ap.add_argument('--deadline-epoch', type=float, default=0.0)
    ap.add_argument('--min-success', type=float, default=0.0,
                    help='judge: exit 1 if fewer than this share of the planned items have a winner')
    a = ap.parse_args(argv)
    pool = P.POOLS / a.pool
    if a.what == 'fit':
        print(json.dumps(fit(pool, a.run, a.judge_arm)))
        return 0
    if not a.run:
        ap.error('--run is required for plan and judge')
    refs = [r for r in a.refs.split(',') if r]
    if a.run in refs:
        raise SystemExit(f'{a.run} is one of the references')
    if a.what == 'plan':
        plan(a.run, pool, refs)
        return 0
    res = judge(pool, a.judge_arm, a.judge_endpoint, a.concurrency, a.judge_images, a.deadline_epoch)
    if res['wanted'] and res['with_winner'] < a.min_success * res['wanted']:
        raise SystemExit(1)
    return 0


if __name__ == '__main__':
    main()
