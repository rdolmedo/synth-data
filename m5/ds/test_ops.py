"""m5/ds ops: the campaign rules (ops.py), the finishing window (finish.py), resample's parallel scan. Synthetic run
dirs and fakes only: no condor, no servers."""
import argparse
import io
import json
import os
import tarfile
import time
from unittest import mock

import pytest

from m5.ds import finish, ops, resample


def test_rules():
    # workers for the live sessions + ~4 min of admission, within the cap; a tiny run needs one worker
    assert ops.worker_need(cap=800, sessions=300, left=1000, burst=32, slots=24) == 18      # (300 + 128) / 24
    assert ops.worker_need(cap=800, sessions=0, left=1, burst=400, slots=33) == 1
    assert ops.worker_need(cap=100, sessions=300, left=1000, burst=400, slots=24) == 5      # the cap binds
    assert ops.worker_need(cap=800, sessions=0, left=0, burst=400, slots=24) == 0
    assert ops.worker_need(cap=800, sessions=5, left=0, burst=400, slots=0) == 0
    # demand rule at the knee
    assert ops.demand_low(1100, 4, 400) and not ops.demand_low(1300, 4, 400) and not ops.demand_low(10, 1, 400)
    # co-located pair first (both go in one condor_rm), else the least loaded; never the last server
    host = {'c': 'cpu406', 'd': 'cpu406', 'f': 'cpu402', 'g': 'cpu301'}
    load = {'c': 300, 'd': 100, 'f': 50, 'g': 500}
    assert ops.pick_release(['c', 'd', 'f', 'g'], load, host) == ('d', 'c')
    assert ops.pick_release(['c', 'd'], load, host) == ('d', None)       # 2 left: one at a time
    assert ops.pick_release(['f', 'g', 'c'], load, host) == ('f', None)  # no pair
    assert ops.pick_release(['g'], load, host) == (None, None)
    assert ops.rule_30(900, 9500, 1300) and not ops.rule_30(900, 9500, 600) and not ops.rule_30(5000, 9500, 3600)
    assert ops.laggard({'a': 9000, 'b': 8500, 'c': 4000}) == 'c'
    assert ops.laggard({'a': 9000, 'b': 6000, 'c': 4000}) is None     # two slow: missing work, not a bad server
    assert ops.sparse(5, 24, 0.9) and ops.sparse(20, 24, 0.3) and not ops.sparse(20, 24, 0.9) and not ops.sparse(20, 24, None)
    assert ops.units(40, 640, 4) == 136 and ops.units(4, 48) == 4 and ops.units(2, 64) == 4
    assert round(ops.tokens_per_unit(118e6, 390, 0.6)) == round(118e6 / (136 + 234))


def _run(root, bench='m5ds_gdpval', rid='r3-a0', items=('t1 0', 't2 0', 't3 0', 't4 0')):
    run = root / bench / rid
    for d in ('queue/claims', 'queue/done', 'queue/retry', 'workers', 'jobs'):
        (run / d).mkdir(parents=True, exist_ok=True)
    (run / 'queue' / 'items.txt').write_text('\n'.join(items) + '\n')
    (run / 'config.json').write_text(json.dumps({'max_in_flight': 800, 'burst': 32, 'worker': {'slots': 24},
                                                 'code': str(root / 'code' / 'lo-abc123'), 'model_spec': 'serving:m5ds-pi'}))
    return run


def test_run_state(tmp_path):
    run = _run(tmp_path)
    (run / 'queue' / 'claims' / 't1__a0__r0').mkdir()
    (run / 'queue' / 'claims' / 't1__a0__r0' / 'replica.json').write_text(json.dumps({'url': 'http://h1:8000/v1'}))
    (run / 'queue' / 'claims' / 't2__a0__r0').mkdir()
    (run / 'queue' / 'claims' / 't2__a0__r0' / 'replica.json').write_text(json.dumps({'url': 'http://h2:8000'}))
    (run / 'queue' / 'done' / 't3__a0__r0.json').write_text('{}')
    (run / 'queue' / 'retry' / 't3__a0__r1.json').write_text('{}')               # an unclaimed retry counts
    hb = run / 'workers' / '17.0-w.json'
    hb.write_text(json.dumps({'running': ['t1__a0__r0', 't2__a0__r0']}))
    old = run / 'workers' / '18.0-w.json'
    old.write_text(json.dumps({'running': ['t9__a0__r0']}))
    os.utime(old, (time.time() - 900, time.time() - 900))                         # stale: not counted
    assert ops.heartbeats(run) == {'17.0': ['t1__a0__r0', 't2__a0__r0']}
    assert ops.unclaimed(run) == 2 + 1                                            # t3, t4 + the t3 retry
    assert ops.progress(run) == (0, 4)                                            # t3's retry is pending: not resolved
    assert ops.stop_state(run) is None
    (run / 'STOP_WORKERS').write_text('drain dp-1234567890ab\n')
    assert ops.stop_state(run) == ('drain', ['dp-1234567890ab'])
    (run / 'STOP_WORKERS').write_text('stop\n')
    assert ops.stop_state(run) == 'stop'
    (run / 'control.json').write_text(json.dumps({'max_in_flight': 300, 'burst': 400}))
    assert ops.run_limits(run) == (300, 400, 24, 'lo-abc123')
    assert ops.snapshot('-m x --code /data/r/runs/code/lo-abc123/aa_evals/run.py') == 'lo-abc123'
    assert ops.pinned([tmp_path]) == {'http://h1:8000/v1': 1, 'http://h2:8000/v1': 1}
    now = time.time()
    (run / 'jobs' / 'res.17.0.jsonl').write_text('\n'.join(json.dumps({'t': now - 60 * i, 'cores': 2.0}) for i in range(16)))
    assert ops.cpu_use(run, '17.0', 4) == 0.5
    assert ops.cpu_use(run, '17.0', 4, min_rows=50) is None


def test_members_file(tmp_path):
    m = tmp_path / 'members.txt'
    m.write_text('m5ds-c cap=450\nm5ds-d\n# m5ds-e   (released)\nm5ds-f2 drain   # downsize\n')
    assert ops.members(m) == (['m5ds-c', 'm5ds-d'], ['m5ds-f2'], {'m5ds-c': 450})
    ops.set_member(m, 'm5ds-c', drain=True)
    assert ops.members(m) == (['m5ds-d'], ['m5ds-c', 'm5ds-f2'], {'m5ds-c': 450})   # cap kept
    ops.set_member(m, 'm5ds-f2', remove=True)
    assert 'm5ds-f2' not in m.read_text() and '# m5ds-e' in m.read_text()
    f = tmp_path / 'flat.txt'
    f.write_text('m5ds-c 0.75\nm5ds-d 0.75\n')
    ops.comment_out(f, 'm5ds-c', 'drain')
    assert f.read_text().splitlines() == ['# m5ds-c 0.75   (drain)', 'm5ds-d 0.75']


def _args(tmp_path, **kw):
    a = argparse.Namespace(apply=True, runs_root=[tmp_path / 'runs'], members=tmp_path / 'members.txt',
                           flat_members=tmp_path / 'flat.txt', log_dir=tmp_path / 'logs', n_star=400, reason='test',
                           names=[], max_occ=0.25, min_cpu=0.5, code='.', py='python', loop=False, max_drain_min=180)
    vars(a).update(kw)
    (tmp_path / 'logs').mkdir(exist_ok=True)
    return a




@pytest.mark.parametrize('live,expect', [(300, ['m5ds-d', 'm5ds-c']),   # 301 < (3 - 2) x 400: the pair goes
                                         (500, ['m5ds-d'])])            # 501 fits on 2 servers, not on 1: one goes
def test_downsize_demand_rule(tmp_path, live, expect):
    (tmp_path / 'members.txt').write_text('m5ds-c\nm5ds-d\nm5ds-f2\n')
    run = _run(tmp_path / 'runs', items=('t1 0',))
    (run / 'workers' / '17.0-w.json').write_text(json.dumps({'running': [f't{i}__a0__r0' for i in range(live)]}))
    t = [time.time() - 700]

    def fake_metrics(n):
        return {'t': t[0], 'gen': {'m5ds-c': 1e9, 'm5ds-d': 2e9, 'm5ds-f2': 3e9}[n] + (t[0] - 1e9) * 30000,
                'load': {'m5ds-c': 200, 'm5ds-d': 100, 'm5ds-f2': 400}[n], 'job': n, 'healthy_at': 0}
    spawned = []
    a = _args(tmp_path)
    with mock.patch.object(ops, 'metrics', fake_metrics), \
            mock.patch.object(ops, 'host_of', {'m5ds-c': 'cpu406', 'm5ds-d': 'cpu406', 'm5ds-f2': 'cpu402'}.get), \
            mock.patch.object(ops, '_spawn_drain', lambda a, names, why: spawned.append(names)):
        st = {}
        for _ in range(3):
            ops.cmd_downsize(a, st)
            t[0] += 600
    # demand (live + 1 unclaimed) < (3 - 1) x 400: low on ticks 1 and 2 -> one release (the counter restarts)
    assert spawned == [expect]


def test_drain_release_waits_for_every_server_then_one_condor_rm(tmp_path):
    (tmp_path / 'members.txt').write_text('m5ds-c\nm5ds-d\nm5ds-g\n')
    (tmp_path / 'flat.txt').write_text('m5ds-c 0.75\nm5ds-d 0.75\n')
    polls = {'m5ds-c': [(3, 5), (0, 0), (0, 0), (0, 0)], 'm5ds-d': [(0, 0), (1, 0), (0, 0), (0, 0)]}
    seen = []

    def fake_sessions(n, roots):
        return polls[n].pop(0) if polls[n] else (0, 0)

    def fake_release(names, reason, root):
        seen.append((list(names), (tmp_path / 'members.txt').read_text()))
        return [{'name': n, 'action': 'removed'} for n in names]
    a = _args(tmp_path, names=['m5ds-c', 'm5ds-d'])
    (tmp_path / 'logs' / 'release_now.m5ds-c').write_text('stale')            # from an earlier drain: ignored
    with mock.patch.object(ops, 'sessions_on', fake_sessions), mock.patch('time.sleep'), \
            mock.patch('tbshared.serving.release_together', fake_release), \
            mock.patch('tbshared.serving.state', lambda n, root: {'state': 'ready'}):
        ops.cmd_drain_release(a, {})
    names, members_at_release = seen[0]
    assert names == ['m5ds-c', 'm5ds-d'] and len(seen) == 1
    assert 'm5ds-c drain' in members_at_release and 'm5ds-d drain' in members_at_release   # drained in place first
    assert ops.members(tmp_path / 'members.txt')[0] == ['m5ds-g']
    assert (tmp_path / 'flat.txt').read_text().startswith('# m5ds-c 0.75')
    assert not list((tmp_path / 'logs').glob('drain_release.*.pid'))
    assert len(polls['m5ds-c']) == 0                                          # it waited for c's real drain


def test_drain_release_keeps_a_server_whose_release_failed_and_gives_up_on_timeout(tmp_path):
    (tmp_path / 'members.txt').write_text('m5ds-c\nm5ds-d\n')
    a = _args(tmp_path, names=['m5ds-c', 'm5ds-d'])
    calls = []

    def half(names, reason, root):
        calls.append(list(names))
        return [{'name': n, 'action': 'removed' if n == 'm5ds-c' else 'none', 'why': '' if n == 'm5ds-c' else 'condor_rm failed'}
                for n in names]
    with mock.patch.object(ops, 'sessions_on', lambda n, r: (0, 0)), mock.patch('time.sleep'), \
            mock.patch('tbshared.serving.release_together', half), \
            mock.patch('tbshared.serving.state', lambda n, root: {'state': 'ready'}):
        assert ops.cmd_drain_release(a, {}) == ['m5ds-c']
    assert calls == [['m5ds-c', 'm5ds-d'], ['m5ds-d'], ['m5ds-d']]
    assert ops.members(tmp_path / 'members.txt')[:2] == ([], ['m5ds-d'])          # still listed, still draining
    (tmp_path / 'members.txt').write_text('m5ds-e\n')
    a = _args(tmp_path, names=['m5ds-e'], max_drain_min=0)
    rel = []
    with mock.patch.object(ops, 'sessions_on', lambda n, r: (4, 9)), mock.patch('time.sleep'), \
            mock.patch('tbshared.serving.release_together', lambda *x: rel.append(x)), \
            mock.patch('tbshared.serving.state', lambda n, root: {'state': 'ready'}):
        assert ops.cmd_drain_release(a, {}) == []
    assert rel == [] and ops.members(tmp_path / 'members.txt')[1] == ['m5ds-e']   # gave up: nothing released


def test_workers_never_removes_on_stale_heartbeats_and_cut_tail_scope(tmp_path):
    run = _run(tmp_path / 'runs', items=tuple(f't{i} 0' for i in range(4)))
    for i in range(4):
        (run / 'queue' / 'claims' / f't{i}__a0__r0').mkdir()
    snap = '-x /r/code/lo-abc123/aa_evals/run.py'
    js = {('m5ds_gdpval', 'r3-a0'): [{'id': f'{i}.0', 'JobStatus': '2', 'RequestCpus': '2', 'RequestMemory': '32768',
                                       'Args': snap} for i in (1, 2, 3)],
          ('m5ds_gdpval', 'other'): [{'id': '9.0', 'JobStatus': '2', 'RequestCpus': '2', 'Args': snap}],
          ('m5ds_gdpval_fin', 'r4-a0'): [{'id': '8.0', 'JobStatus': '2', 'RequestCpus': '2', 'Args': snap}]}
    (run / 'workers' / '1.0-w.json').write_text(json.dumps({'running': ['t0__a0__r0', 't1__a0__r0']}))
    (run / 'workers' / '2.0-w.json').write_text(json.dumps({'running': []}))                  # idle
    stale = run / 'workers' / '3.0-w.json'
    stale.write_text(json.dumps({'running': ['t2__a0__r0', 't3__a0__r0']}))
    os.utime(stale, (time.time() - 900, time.time() - 900))
    removed = []
    a = _args(tmp_path)
    with mock.patch.object(ops, 'worker_jobs', lambda: js), \
            mock.patch.object(ops, 'condor_rm', lambda ids, log=None: removed.extend(ids)):
        ops.cmd_workers(a, {})
        assert removed == []                    # a stale heartbeat: no trustworthy count, nothing removed
        os.utime(stale, None)
        ops.cmd_workers(a, {})
        assert removed == ['2.0']               # 4 sessions need 1 worker of 24 slots: the idle one goes, busy ones stay
        removed.clear()
        ops.cmd_cut_tail(a, {})
    assert removed == ['1.0', '2.0', '3.0']     # only runs under --runs-root, never *_fin
    assert (run / 'STOP_WORKERS').read_text() == 'stop\n'


def test_progress_waits_for_pending_retries(tmp_path):
    run = _run(tmp_path, items=('t1 0', 't2 0'))
    for k in ('t1__a0__r0', 't2__a0__r0'):
        (run / 'queue' / 'claims' / k).mkdir()
        (run / 'queue' / 'done' / f'{k}.json').write_text('{}')
    assert ops.run_complete(run)
    (run / 'queue' / 'retry' / 't2__a0__r1.json').write_text('{}')            # t2 failed on infrastructure: retry queued
    assert ops.progress(run) == (1, 2) and not ops.run_complete(run)
    (run / 'queue' / 'claims' / 't2__a0__r1').mkdir()                          # claimed, running
    assert not ops.run_complete(run)
    (run / 'queue' / 'done' / 't2__a0__r1.json').write_text('{}')
    assert ops.run_complete(run)


def _trial(path, natural):
    path.parent.mkdir(parents=True, exist_ok=True)
    fin = {'finish_reason': 'stop', 'message': {}} if natural else {'finish_reason': 'length', 'message': {}}
    body = (json.dumps({'turn': 1, 'response': {'choices': [fin]}}) + '\n').encode()
    with tarfile.open(path, 'w:gz') as t:
        info = tarfile.TarInfo('x/agent/pi-cont16k/response-budget-wire.jsonl')
        info.size = len(body)
        t.addfile(info, io.BytesIO(body))


def test_remaining_parallel_equals_serial_and_finish_rounds(tmp_path):
    fin = tmp_path / 'fin'
    (fin / 'gdpval').mkdir(parents=True)
    tasks = [f'gdpval:t{i}' for i in range(100)]
    (fin / 'gdpval' / 'replay_index.a0.json').write_text(json.dumps({t: {} for t in tasks}))
    (fin / 'gdpval' / 'inputs.json').write_text('{}')
    base = fin / 'gdpval' / 'runs' / 'm5ds_gdpval_fin'
    for i, t in enumerate(tasks):   # round 2: every third finishes naturally
        _trial(base / 'r2-a0' / 'attempts' / f'{t}__a0__r0' / 'trial.tar.gz', natural=i % 3 == 0)
    with mock.patch.object(resample, 'FIN', fin), mock.patch.dict(resample._LEFT, clear=True):
        par = resample.remaining('gdpval', '0', 3, workers=4)
        resample._LEFT.clear()
        ser = resample.remaining('gdpval', '0', 3, workers=1)
        assert par == ser and len(par) == 66 and 'gdpval:t1' in par and 'gdpval:t0' not in par
        assert resample.remaining('gdpval', '0', 2) == sorted(tasks)          # round 2: every trace
        # finish: round 2 done, 66 left for round 3
        q = base / 'r2-a0' / 'queue'
        (q / 'done').mkdir(parents=True)
        (q / 'items.txt').write_text('\n'.join(f'{t} 0' for t in tasks) + '\n')
        for t in tasks:
            (q / 'done' / f'{t}__a0__r0.json').write_text('{}')
        launched = []

        def fake_launch(ns):
            launched.append((ns.round, ns.burst))
            r = base / f'r{ns.round}-a0' / 'queue'
            (r / 'done').mkdir(parents=True)
            (r / 'items.txt').write_text('gdpval:t1 0\n')
            (r / 'done' / 'gdpval:t1__a0__r0.json').write_text('{}')
            _trial(base / f'r{ns.round}-a0' / 'attempts' / 'gdpval:t1__a0__r0' / 'trial.tar.gz', natural=True)
        logs = []
        a = argparse.Namespace(suites=['gdpval'], registry='m5ds-g2', max_round=4, min_traces=70, max_in_flight=800,
                               burst=400, scan_workers=2, dry_run=False)
        with mock.patch.object(resample, 'launch', fake_launch):
            state = {}
            assert finish.step(a, state, logs.append) is False                 # round 2 done: confirmed next tick
            assert finish.step(a, state, logs.append) is True
    # round 3 would have 66 < --min-traces 70 traces: skipped (no tails; round 2, the first, always runs)
    assert launched == [] and 'SKIPPED' in state['gdpval']['through'] and '66 traces' in state['gdpval']['through']


def test_finish_launches_the_next_round_when_enough_traces(tmp_path):
    fin = tmp_path / 'fin'
    (fin / 'tb').mkdir(parents=True)
    (fin / 'tb' / 'replay_index.a0.json').write_text(json.dumps({'tb:x': {}, 'tb:y': {}}))
    launched = []

    def fake_launch(ns):
        launched.append((ns.suite, ns.round, ns.burst, ns.max_in_flight))
        q = fin / 'tb' / 'runs' / 'm5ds_tb_fin' / f'r{ns.round}-a0' / 'queue'
        (q / 'done').mkdir(parents=True)
        (q / 'items.txt').write_text('tb:x 0\ntb:y 0\n')
    a = argparse.Namespace(suites=['tb'], registry='m5ds-g2', max_round=3, min_traces=0, max_in_flight=800, burst=400,
                           scan_workers=1, dry_run=False)
    with mock.patch.object(resample, 'FIN', fin), mock.patch.dict(resample._LEFT, clear=True), \
            mock.patch.object(resample, 'launch', fake_launch):
        st = {}
        assert finish.step(a, st, print) is False and launched == [('tb', 2, 400, 800)]
        assert finish.step(a, st, print) is False and len(launched) == 1          # round 2 still running
        q = fin / 'tb' / 'runs' / 'm5ds_tb_fin' / 'r2-a0' / 'queue' / 'done'
        for t in ('tb:x', 'tb:y'):
            (q / f'{t}__a0__r0.json').write_text('{}')
        resample._LEFT.clear()
        assert finish.step(a, st, print) is False and len(launched) == 1             # done once: look again
        assert finish.step(a, st, print) is False and launched[-1][:2] == ('tb', 3)  # no natural finish: both again
        for t in ('tb:x', 'tb:y'):
            (fin / 'tb' / 'runs' / 'm5ds_tb_fin' / 'r3-a0' / 'queue' / 'done' / f'{t}__a0__r0.json').write_text('{}')
        assert finish.step(a, st, print) is False
        assert finish.step(a, st, print) is True and 'max 3' in st['tb']['through']


def test_aggregate_session_caps(tmp_path):
    """'NAME cap=N': a server with N live pinned attempts is listed but closed to new ones; others stay open."""
    from m5.ds import aggregate
    serving, runs_root = tmp_path / 'serving', tmp_path / 'runs'
    for r in ('m5ds-x', 'm5ds-z'):
        (serving / r).mkdir(parents=True)
        (serving / r / 'endpoints.json').write_text(json.dumps({'served_name': 'ds', 'urls': [f'http://{r[-1]}:1/v1']}))
    mem = tmp_path / 'members.txt'
    mem.write_text('m5ds-x cap=2\nm5ds-z cap=5\n')
    run = _run(runs_root, bench='m5ds_critpt', rid='r3')
    keys = []
    for i, u in enumerate(['http://x:1/v1', 'http://x:1', 'http://z:1/v1']):
        k = f't{i}__a0__r0'
        (run / 'queue' / 'claims' / k).mkdir()
        (run / 'queue' / 'claims' / k / 'replica.json').write_text(json.dumps({'url': u}))
        keys.append(k)
    (run / 'workers' / '1.0-w.json').write_text(json.dumps({'running': keys}))
    with mock.patch.object(aggregate, 'SERVING', serving), mock.patch.object(aggregate, 'load', lambda u: 1.0), \
            mock.patch.dict(aggregate.LAST, clear=True), mock.patch.dict(aggregate.STALL), \
            mock.patch.dict(aggregate._URL, clear=True):
        a = argparse.Namespace(name='m5ds-pi', members=str(mem), max_load=0, admit_limit=0, runs=runs_root)
        aggregate.once(a, {})
        rec = json.loads((serving / 'm5ds-pi' / 'endpoints.json').read_text())
    assert rec['urls'] == ['http://x:1/v1', 'http://z:1/v1'] and rec['open'] == ['http://z:1/v1']
    assert rec['session_caps'] == {'http://x:1/v1': {'cap': 2, 'live': 2}, 'http://z:1/v1': {'cap': 5, 'live': 1}}


def test_finish_exits_nonzero_when_its_server_was_not_released(tmp_path):
    fin = tmp_path / 'fin'
    (fin / 'tb').mkdir(parents=True)
    (fin / 'tb' / 'inputs.json').write_text('{}')
    (fin / 'tb' / 'replay_index.a0.json').write_text('{}')                    # nothing to finish
    removed = []
    with mock.patch.object(resample, 'FIN', fin), mock.patch.dict(resample._LEFT, clear=True), \
            mock.patch.object(ops, 'worker_jobs', lambda: {('m5ds_tb_fin', 'r2-a0'): [{'id': '5.0'}],
                                                           ('m5ds_gdpval_fin', 'r2-a0'): [{'id': '6.0'}]}), \
            mock.patch.object(ops, 'condor_rm', lambda ids, log=None: removed.extend(ids)), \
            mock.patch.object(ops, 'cmd_drain_release', lambda a, st: []):        # the drain gave up
        with pytest.raises(SystemExit) as e:
            finish.main(['--registry', 'm5ds-g2', '--suites', 'tb', '--release', '--log-dir', str(tmp_path)])
    assert e.value.code == 2 and removed == ['5.0']                            # only the given suite's workers


def test_finish_passes_the_traces_bundle(tmp_path):   # ds-e50: the extra GDPval tasks are finished from their own bundle
    fin = tmp_path / 'fin'
    (fin / 'gdpval').mkdir(parents=True)
    (fin / 'gdpval' / 'replay_index.a0.json').write_text(json.dumps({'gdpval:x': {}}))
    got = []
    for extra, want in (({}, ''), ({'bundle': '/b/w2.tar'}, '/b/w2.tar')):
        a = argparse.Namespace(suites=['gdpval'], registry='m5ds-x', max_round=4, min_traces=0, max_in_flight=8,
                               burst=4, scan_workers=1, dry_run=False, **extra)
        with mock.patch.object(resample, 'FIN', fin), mock.patch.dict(resample._LEFT, clear=True), \
                mock.patch.object(resample, 'launch', lambda ns: got.append(ns.bundle)):
            finish.step(a, {}, print)
        assert got[-1] == want
