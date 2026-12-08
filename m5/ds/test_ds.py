"""Unit tests of the m5ds campaign code (no servers, no /data writes)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest

from m5.ds import common, launch_pi
from m5.ds.records import parse_att


class TestDS(unittest.TestCase):
    def test_parse_att(self):
        self.assertEqual(parse_att('cp-22150b9f35__a0__r0'), ('cp-22150b9f35', 0, 0))
        self.assertEqual(parse_att('tasksynth-s1180565-02961__a1__r2'), ('tasksynth-s1180565-02961', 1, 2))
        self.assertEqual(parse_att('x__y__a1'), ('x__y', 1, 0))

    def test_strip_dsml(self):
        from m5.ds.records import strip_dsml
        rec = {'cut_spans': [1], 'messages': [{'role': 'user', 'content': 'q'},
               {'role': 'assistant', 'content': 'I will run it.\n<\uff5cDSML\uff5c calls>\n<\uff5cDSML\uff5c invoke name="bash"'}]}
        self.assertEqual(strip_dsml(rec), 1)
        self.assertEqual(rec['messages'][1]['content'], 'I will run it.')

    def test_aggregate_registry(self):
        import os
        import shutil
        import tempfile
        import time
        from unittest import mock
        from m5.ds import aggregate
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        for r, u in (('m5ds-x', 'http://x:1/v1'), ('m5ds-y', 'http://y:1/v1'), ('m5ds-s', 'http://s:1/v1')):
            (root / r).mkdir()
            (root / r / 'endpoints.json').write_text(json.dumps({'served_name': 'ds', 'urls': [u], 'request': {'o': 1},
                                                                 'job_id': r, 'numerics_sha256': r[-1]}))
        old = time.time() - aggregate.FRESH_SEC - 60
        os.utime(root / 'm5ds-s' / 'endpoints.json', (old, old))   # stale member: skipped
        (root / 'm5ds-n').mkdir()
        (root / 'm5ds-n' / 'endpoints.json').write_text(json.dumps({'served_name': 'ds'}))   # no urls: skipped
        mem = root / 'members.txt'
        mem.write_text('m5ds-x\nm5ds-y 0.5\nm5ds-s\nm5ds-n\n# m5ds-z\n')
        loads = {'http://x:1/v1': 5.0}

        def fake_load(u):
            if u not in loads:
                raise OSError('metrics timeout')
            return loads[u]
        rd = lambda: json.loads((root / 'm5ds-pi' / 'endpoints.json').read_text())
        with mock.patch.object(aggregate, 'SERVING', root), mock.patch.object(aggregate, 'load', fake_load), \
                mock.patch.dict(aggregate.LAST, clear=True):
            a = argparse.Namespace(name='m5ds-pi', members=str(mem), max_load=0)
            fails = {}
            for i in range(3):
                aggregate.once(a, fails)
                rec = rd()
                if i < 2:   # y's /metrics fails: kept for a few polls, avoided at 1e9
                    self.assertEqual(rec['urls'], ['http://x:1/v1', 'http://y:1/v1'])
                    self.assertEqual(rec['load']['http://y:1/v1'], aggregate.FAILED)
            self.assertEqual(rec['urls'], ['http://x:1/v1'])   # dropped after 3 failed polls
            del loads['http://x:1/v1']   # x slow once after a good poll: keeps its last good load, stays open
            aggregate.once(a, fails)
            self.assertEqual(rd()['load']['http://x:1/v1'], 5.0)
            loads['http://x:1/v1'] = 5.0
            self.assertEqual((rec['served_name'], rec['request'], rec['load']['http://x:1/v1']), ('ds', {'o': 1}, 5.0))
            self.assertEqual(rec['url_info']['http://x:1/v1'], {'registry': 'm5ds-x', 'job_id': 'm5ds-x',
                                                                'numerics_sha256': 'x'})
            loads['http://y:1/v1'] = 2000.0   # y recovers: rejoins; over the ceiling it is listed but not open
            a.max_load = 1500
            aggregate.once(a, fails)
            rec = rd()
            self.assertEqual((rec['urls'], rec['open']), (['http://x:1/v1', 'http://y:1/v1'], ['http://x:1/v1']))
            mem.unlink()   # unreadable members file: once raises, main's loop survives and keeps the last file
            with self.assertRaises(OSError):
                aggregate.once(a, fails)
            with mock.patch.object(sys, 'argv', ['aggregate', '--members', str(mem), '--name', 'm5ds-pi', '--once']):
                aggregate.main()
            self.assertEqual(rd()['urls'], ['http://x:1/v1', 'http://y:1/v1'])

    def test_aggregate_pool_drains_departed_caps_sessions_and_holds_waiting(self):
        import os
        import shutil
        import tempfile
        import time
        from unittest import mock
        from m5.ds import aggregate
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        serving, runs = root / 'serving', root / 'runs'
        for r in ('ds-a', 'ds-b', 'ds-c'):
            (serving / r).mkdir(parents=True)
            (serving / r / 'endpoints.json').write_text(json.dumps({'served_name': 'ds', 'urls': [f'http://{r[-1]}:1/v1']}))
        pool = root / 'ds-pool.json'
        pool.write_text(json.dumps({'names': ['ds-a', 'ds-b']}))
        loads = {'http://a:1/v1': 5.0, 'http://b:1/v1': 1.0, 'http://c:1/v1': 2.0}
        waiting = {}

        def fake_load(u):
            aggregate.WAITING[u] = waiting.get(u, 0.0)
            return loads[u]
        # one live attempt of ours on b (a fresh worker heartbeat + its claim's replica.json); another run's is not counted
        for run, key in (('tb21/ev2tb21-ds-tb21', 'k1'), ('tb21/other-run', 'k2')):
            (runs / run / 'workers').mkdir(parents=True)
            (runs / run / 'workers' / 'w0.json').write_text(json.dumps({'running': [key]}))
            (runs / run / 'queue' / 'claims' / key).mkdir(parents=True)
            (runs / run / 'queue' / 'claims' / key / 'replica.json').write_text(json.dumps({'url': 'http://b:1/v1'}))
        rd = lambda: json.loads((serving / 'ev2-ds' / 'endpoints.json').read_text())
        a = argparse.Namespace(name='ev2-ds', pool=str(pool), members=None, max_load=0, session_cap=1, wait_hold=60,
                               runs=runs, runs_glob='tb21/ev2tb21-*')
        with mock.patch.object(aggregate, 'SERVING', serving), mock.patch.object(aggregate, 'load', fake_load), \
                mock.patch.dict(aggregate.LAST, clear=True), mock.patch.dict(aggregate.WAITING, clear=True), \
                mock.patch.dict(aggregate.WAIT_SINCE, clear=True), mock.patch.dict(aggregate._URL, clear=True), \
                mock.patch.dict(aggregate.RATE, clear=True):
            fails = {}
            aggregate.once(a, fails)
            rec = rd()
            self.assertEqual(rec['members'], ['ds-a', 'ds-b'])
            # b carries our one allowed session: listed, closed; c is not in the pool
            self.assertEqual((rec['urls'], rec['open']), (['http://a:1/v1', 'http://b:1/v1'], ['http://a:1/v1']))
            self.assertEqual(rec['session_caps']['http://b:1/v1'], {'cap': 1, 'live': 1})
            # ds retires a (it leaves the list) and adds c: a drains (listed, never open), c opens
            pool.write_text(json.dumps({'names': ['ds-b', 'ds-c']}))
            aggregate.once(a, fails)
            rec = rd()
            self.assertEqual(rec['urls'], ['http://b:1/v1', 'http://c:1/v1', 'http://a:1/v1'])
            self.assertEqual((rec['draining'], rec['open']), (['http://a:1/v1'], ['http://c:1/v1']))
            # a restart of the aggregate keeps draining a (its own last record names it)
            aggregate.once(a, fails)
            self.assertEqual(rd()['draining'], ['http://a:1/v1'])
            # a's server stops: its endpoints.json goes stale and it leaves the aggregate
            old = time.time() - aggregate.FRESH_SEC - 60
            os.utime(serving / 'ds-a' / 'endpoints.json', (old, old))
            aggregate.once(a, fails)
            rec = rd()
            self.assertEqual((rec['urls'], rec['members']), (['http://b:1/v1', 'http://c:1/v1'], ['ds-b', 'ds-c']))
            # c's queue is non-empty: open until it has been so for 60 s, then held until a poll sees it empty
            waiting['http://c:1/v1'] = 3.0
            aggregate.once(a, fails)
            self.assertEqual(rd()['open'], ['http://c:1/v1'])
            aggregate.WAIT_SINCE['http://c:1/v1'] -= 61
            aggregate.once(a, fails)
            rec = rd()
            self.assertEqual((rec['open'], rec['waiting_held']), ([], ['http://c:1/v1']))
            waiting['http://c:1/v1'] = 0.0
            aggregate.once(a, fails)
            self.assertEqual(rd()['open'], ['http://c:1/v1'])
            # --min-tps 120: c decodes 100 tok/s per running request over the last 60 s (6,000 tok/s, 60 running): held
            a.min_tps = 120
            now = time.time()
            aggregate.RATE['http://c:1/v1'] = [(now - 60, 0.0, 60.0), (now, 360000.0, 60.0)]
            aggregate.RATE['http://b:1/v1'] = [(now - 60, 0.0, 2.0), (now, 30000.0, 2.0)]   # 250 per running
            with mock.patch.object(aggregate, 'record_rate', lambda *x: None):
                aggregate.once(a, fails)
            rec = rd()
            self.assertEqual((rec['open'], rec['tps_held']), ([], ['http://c:1/v1']))
            self.assertEqual(rec['tps_per_running'], {'http://b:1/v1': 250.0, 'http://c:1/v1': 100.0})
            # recovered (200 tok/s per running), or too short a window to judge: open
            aggregate.RATE['http://c:1/v1'] = [(now - 60, 0.0, 30.0), (now, 360000.0, 30.0)]
            with mock.patch.object(aggregate, 'record_rate', lambda *x: None):
                aggregate.once(a, fails)
            self.assertEqual(rd()['open'], ['http://c:1/v1'])

    def test_pool_read_error_keeps_the_last_good_names(self):
        import shutil
        import tempfile
        from unittest import mock
        from m5.ds import aggregate
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        pool = root / 'ds-pool.json'
        a = argparse.Namespace(name='ev2-ds', pool=str(pool), session_cap=0)
        with mock.patch.object(aggregate, 'SERVING', root / 'serving'), mock.patch.dict(aggregate.POOL_LAST, clear=True):
            pool.write_text('{"names": ["ds-a"')   # truncated, and no good read yet: the cycle fails as before
            with self.assertRaises(ValueError):
                aggregate.pool_members(a)
            pool.write_text(json.dumps({'names': ['ds-a', 'ds-b']}))
            self.assertEqual(aggregate.pool_members(a), (['ds-a', 'ds-b'], []))
            for bad in ('{"names": ["ds-a"', '[]'):   # mid-rewrite, then not a table
                pool.write_text(bad)
                self.assertEqual(aggregate.pool_members(a), (['ds-a', 'ds-b'], []))
            pool.unlink()   # gone for a moment
            self.assertEqual(aggregate.pool_members(a), (['ds-a', 'ds-b'], []))
            pool.write_text(json.dumps({'names': ['ds-b']}))   # a real change still takes effect
            self.assertEqual(aggregate.pool_members(a)[0], ['ds-b'])

    def test_rate_window(self):
        from unittest import mock
        from m5.ds import aggregate
        with mock.patch.dict(aggregate.RATE, clear=True):
            u = 'http://x:1/v1'
            aggregate.record_rate(u, 0.0, 1000.0, 10.0)
            self.assertIsNone(aggregate.tps_per_running(u))   # one sample
            aggregate.record_rate(u, 30.0, 4000.0, 10.0)
            self.assertIsNone(aggregate.tps_per_running(u))   # 30 s < RATE_MIN_SPAN
            aggregate.record_rate(u, 60.0, 7000.0, 10.0)
            self.assertAlmostEqual(aggregate.tps_per_running(u), 10.0)   # 6,000 tokens / 60 s / 10 running
            aggregate.record_rate(u, 200.0, 8000.0, 0.0)   # older samples leave the window
            self.assertEqual(len(aggregate.RATE[u]), 1)
            aggregate.record_rate(u, 210.0, 50.0, 0.5)   # a restarted server: its counter starts over
            self.assertEqual(aggregate.RATE[u], [(210.0, 50.0, 0.5)])
            aggregate.record_rate(u, 260.0, 50.0, 0.5)
            self.assertIsNone(aggregate.tps_per_running(u))   # under one running on average
            aggregate.record_rate(u, 270.0, 50.0, 8.0)
            self.assertEqual(aggregate.tps_per_running(u), 0.0)   # running, but nothing decoded: held under any floor

    def test_aggregate_closes_draining_failed_and_surging_servers(self):
        import os
        import shutil
        import tempfile
        import time
        from unittest import mock
        from m5.ds import aggregate
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        serving, runs = root / 'serving', root / 'runs'
        for r in ('m5ds-x', 'm5ds-y', 'm5ds-z'):
            (serving / r).mkdir(parents=True)
            (serving / r / 'endpoints.json').write_text(json.dumps({'served_name': 'ds', 'urls': [f'http://{r[-1]}:1/v1']}))
        mem = root / 'members.txt'
        mem.write_text('m5ds-x\nm5ds-y drain   # restart\nm5ds-z\n')
        loads = {'http://x:1/v1': 5.0, 'http://y:1/v1': 1.0, 'http://z:1/v1': 9.0}

        def fake_load(u):
            if u not in loads:
                raise OSError('timeout')
            return loads[u]
        claims = runs / 'm5ds_critpt' / 'r3' / 'queue' / 'claims'
        for i in range(6):   # 6 fresh pins on z
            (claims / f't{i}__a0__r0').mkdir(parents=True)
            (claims / f't{i}__a0__r0' / 'replica.json').write_text(json.dumps({'url': 'http://z:1/v1'}))
        rd = lambda: json.loads((serving / 'm5ds-pi' / 'endpoints.json').read_text())
        with mock.patch.object(aggregate, 'SERVING', serving), mock.patch.object(aggregate, 'load', fake_load), \
                mock.patch.dict(aggregate.LAST, clear=True), mock.patch.dict(aggregate.STALL):
            a = argparse.Namespace(name='m5ds-pi', members=str(mem), max_load=0, admit_limit=0, runs=runs)
            aggregate.once(a, {})
            rec = rd()
            self.assertEqual(rec['urls'], ['http://x:1/v1', 'http://y:1/v1', 'http://z:1/v1'])   # y listed: its attempts stay
            self.assertEqual(rec['open'], ['http://x:1/v1', 'http://z:1/v1'])                    # draining y: never open
            self.assertIsNone(rec['admit'])
            a.admit_limit = 10
            aggregate.STALL['until'] = time.time() + 60    # ramp: limit 5, z has 6 fresh pins -> closed
            aggregate.once(a, {})
            self.assertEqual((rd()['open'], rd()['admit']['limit'], rd()['admit']['recent']),
                             (['http://x:1/v1'], 5, {'http://z:1/v1': 6}))
            aggregate.STALL['until'] = 0                   # after the ramp: limit 10 -> z open again
            aggregate.once(a, {})
            self.assertEqual(rd()['open'], ['http://x:1/v1', 'http://z:1/v1'])
            del loads['http://x:1/v1']                     # x's poll fails: listed at its last load, closed
            aggregate.once(a, {})
            self.assertEqual((rd()['open'], rd()['poll_failed'], rd()['load']['http://x:1/v1']),
                             (['http://z:1/v1'], ['http://x:1/v1'], 5.0))
            loads.clear()                                  # every poll fails: all non-draining stay open
            aggregate.once(a, {})
            self.assertEqual(rd()['open'], ['http://x:1/v1', 'http://z:1/v1'])
            loads['http://y:1/v1'] = 1.0                   # only the DRAINING server answers: still not a global hold
            aggregate.once(a, {})
            self.assertEqual(rd()['open'], ['http://x:1/v1', 'http://z:1/v1'])
            loads.update({'http://x:1/v1': 5.0, 'http://z:1/v1': 9.0})
            old = time.time() - 300                        # aged pins do not count
            for i in range(3):
                os.utime(claims / f't{i}__a0__r0' / 'replica.json', (old, old))
                os.utime(claims / f't{i}__a0__r0', (old, old))
            (claims / 'u__a0__r0').mkdir()                 # an un-normalized URL counts under its /v1 form
            (claims / 'u__a0__r0' / 'replica.json').write_text(json.dumps({'url': 'http://z:1'}))
            aggregate.once(a, {})
            self.assertEqual(rd()['admit']['recent'], {'http://z:1/v1': 4})
            a.admit_limit = 1                              # a ramp never closes everything: limit >= 1
            aggregate.STALL['until'] = time.time() + 60
            aggregate.once(a, {})
            self.assertEqual(rd()['admit']['limit'], 1)
            a.admit_limit = 10                             # a slow cycle (> STALL_GAP since the last write) ramps
            aggregate.STALL.update(until=0, last_write=time.time() - aggregate.STALL_GAP - 5)
            aggregate.once(a, {})
            self.assertEqual(rd()['admit']['limit'], 5)

    def test_relaunch_trace_numbering(self):
        from m5.ds.records import run_trace
        self.assertEqual([run_trace('p0of2', 0), run_trace('p0of2', 1)], [1, 2])
        self.assertEqual([run_trace('r2p0of2.t2', 0), run_trace('r2p0of2.t1', 0)], [2, 1])

    def test_shape_keys_exist(self):   # launch_pi --shape-key must name a pipeline.json entry
        shapes = json.loads((Path(__file__).resolve().parents[2] / 'aa_evals' / 'pipeline.json').read_text())['worker_shapes']
        self.assertEqual({k for k in launch_pi.SHAPE_KEY.values() if k not in shapes}, set())

    def test_relaunch_plan(self):   # prod.traces_done / plan_missing on a synthetic suite (review of #583)
        import os
        import tempfile
        import time
        from m5.ds import prod
        root = Path(tempfile.mkdtemp())

        def att(run, name, infra=False, tar=True):
            d = root / run / 'attempts' / name
            d.mkdir(parents=True)
            (d / 'outcome.json').write_text(json.dumps({'infrastructure_failure': infra}))
            if tar:
                (d / 'trial.tar.gz').write_text('x')

        def claim(run, name, age=0):
            d = root / run / 'queue' / 'claims' / name
            d.mkdir(parents=True)
            (d / 'claim.json').write_text('{}')
            t = time.time() - age
            for x in (d / 'claim.json', d):
                os.utime(x, (t, t))
        for run in ('p0', 'r2.t2'):
            (root / run / 'queue' / 'done').mkdir(parents=True)
        att('p0', 'A__a0__r0'); att('p0', 'A__a1__r0')                         # A: both done
        att('p0', 'B__a0__r0'); att('p0', 'B__a1__r0', infra=True)             # B: trace 2 infra -> needs 2
        att('p0', 'C__a0__r0', infra=True); att('p0', 'C__a0__r1')             # C: trace 1 done on a retry
        claim('p0', 'C__a1__r0')                                               #    trace 2 in flight
        claim('p0', 'D__a0__r0', age=prod.STALE_SEC + 60)                      # D: orphaned claim -> both
        claim('p0', 'E__a0__r0')                                               # E: trace 1 in flight -> trace 2
        att('r2.t2', 'F__a0__r0'); att('p0', 'F__a0__r0', infra=True)          # F: trace 2 from a .t2 run -> 1
        (root / 'p0' / 'queue' / 'claims' / 'F__a0__r0').mkdir(parents=True)  #    finished claim (outcome) not live
        done, active = prod.traces_done('x', runs_root=root)
        self.assertEqual({t: sorted(v) for t, v in done.items()}, {'A': [1, 2], 'B': [1], 'C': [1], 'F': [2]})
        self.assertEqual({t: sorted(v) for t, v in active.items()}, {'C': [2], 'E': [1]})
        both, one1, one2 = prod.plan_missing(list('ABCDEFG'), done, active)
        self.assertEqual((both, one1, one2), (['D', 'G'], ['F'], ['B', 'E']))

    def test_relaunch_refuses_live_runs_and_taken_ids(self):
        import tempfile
        from unittest import mock
        from m5.ds import prod
        root = Path(tempfile.mkdtemp())
        (root / 'runs' / 'm5ds_critpt' / 'p0' / 'queue').mkdir(parents=True)
        (root / 'runs' / 'm5ds_critpt' / 'p0' / 'queue' / 'items.txt').write_text('A 0\nA 1\n')
        (root / 'runs' / 'm5ds_critpt' / 'other' / 'queue').mkdir(parents=True)   # live, other tasks: no refusal
        (root / 'runs' / 'm5ds_critpt' / 'other' / 'queue' / 'items.txt').write_text('Z 0\n')
        (root / 'tasks').mkdir()
        (root / 'tasks' / 'critpt.txt').write_text('A\nB\n')
        a = argparse.Namespace(suite='critpt', part='0/1', missing=True, run_id='r2', max_in_flight=10, burst=8,
                               registry='m5ds-x', slots=0, dry_run=True)
        with mock.patch.object(prod, 'ROOT', root), mock.patch.object(prod, 'TASKS', root / 'tasks'):
            with self.assertRaises(SystemExit) as e:
                prod.pi(a)
            self.assertIn('still claim', str(e.exception))
            self.assertIn(': p0;', str(e.exception))   # only the run that shares tasks
            (root / 'runs' / 'm5ds_critpt' / 'p0' / 'STOP_WORKERS').write_text('')
            (root / 'runs' / 'm5ds_critpt' / 'r2.t1').mkdir()
            with self.assertRaises(SystemExit) as e:
                prod.pi(a)
            self.assertIn('r2.t1', str(e.exception))

    def test_order_is_assemble_order(self):   # m5/ladder_sft/assemble.py: sha256(f'{seed}:{group}')
        g = 'hle:b003-1003-000176'
        self.assertEqual(common.order_key(g), hashlib.sha256(f'0:{g}'.encode()).hexdigest())

    def test_budgets_are_the_super_campaigns(self):
        self.assertEqual(set(common.TRAIN_CAP), set(common.SOURCES))
        self.assertEqual((common.TRAIN_CAP['tb'], common.ALLOW['tb']), (57414, 17000))
        self.assertEqual((common.TRAIN_CAP['scicode'], common.ALLOW['scicode']), (14794, 7000))

    def test_pi_command(self):
        a = argparse.Namespace(suite='critpt', run_id='t', registry='m5ds-x', tasks='/dev/null', attempts=2,
                               max_in_flight=10, burst=8, workers=0, bundle='', wall_cap=launch_pi.WALL_CAP)
        cmd, n, budget = launch_pi.command(a)
        self.assertEqual(budget, {'warn_after_response_tokens': 58674, 'finish_response_tokens': 23000,
                                  'total_response_tokens': 81674, 'token_counting': 'super', 'teacher_headroom': 1.15})
        self.assertEqual(cmd[cmd.index('--attempts') + 1], '2')
        self.assertEqual(cmd[cmd.index('--reasoning-effort') + 1], 'max')
        self.assertEqual(cmd[cmd.index('--agent-cap-sec') + 1], '7200')
        self.assertEqual(cmd[cmd.index('--agent-wall-cap-sec') + 1], '43200')
        env = [cmd[i + 1] for i, x in enumerate(cmd) if x == '--harbor-env']
        self.assertIn('PI_RESPONSE_BUDGET=' + json.dumps(budget), env)

    def test_pi_command_overrides(self):   # ds-e75: refit warning + effort 75; the allowance stays the suite's
        a = argparse.Namespace(suite='gdpval', run_id='t', registry='m5ds-x', tasks='/dev/null', attempts=2,
                               max_in_flight=10, burst=8, workers=0, bundle='', wall_cap=launch_pi.WALL_CAP,
                               warn=123456, effort='high')
        cmd, _, budget = launch_pi.command(a)
        self.assertEqual((budget['warn_after_response_tokens'], budget['finish_response_tokens'],
                          budget['total_response_tokens']), (123456, 17000, 140456))
        self.assertEqual(cmd[cmd.index('--reasoning-effort') + 1], 'high')

    def test_resample_runs_at_the_traces_warning_and_effort(self):   # ds-e75: inputs.json records them
        from unittest import mock
        import tempfile
        from m5.ds import resample
        with tempfile.TemporaryDirectory() as d, mock.patch.object(resample, 'FIN', Path(d)):
            (Path(d) / 'gdpval').mkdir()
            (Path(d) / 'gdpval' / 'inputs.json').write_text(json.dumps({'warn': [99999], 'effort': 'high'}))
            a = argparse.Namespace(suite='gdpval', registry='m5ds-x', round=2, max_in_flight=4, burst=400, dry_run=True)
            resample.launch_one(a, Path(d) / 'idx.json', '0', 'r2-a0', ['t1'], '', Path(d) / 'runs', 4)
            cmd = json.loads((Path(d) / 'gdpval' / 'r2-a0.command.json').read_text())
            self.assertEqual(cmd[cmd.index('--reasoning-effort') + 1], 'high')
            env = [cmd[k + 1] for k, x in enumerate(cmd) if x == '--harbor-env']
            budget = json.loads(next(e for e in env if e.startswith('PI_RESPONSE_BUDGET=')).split('=', 1)[1])
            self.assertEqual((budget['warn_after_response_tokens'], budget['total_response_tokens']), (99999, 116999))
            self.assertEqual(cmd[cmd.index('--bench') + 1], 'm5ds_gdpval_fin')
            for bad in ({'warn': 81894}, {'effort': 'max'}):   # an explicit flag that disagrees with the traces
                with self.assertRaises(AssertionError):
                    resample.launch_one(argparse.Namespace(**{**vars(a), **bad}), Path(d) / 'idx.json', '0', 'r2-a0',
                                        ['t1'], '', Path(d) / 'runs', 4)
            (Path(d) / 'gdpval' / 'inputs.json').write_text(json.dumps({'inputs': {}}))   # m5ds inputs: the defaults
            resample.launch_one(a, Path(d) / 'idx.json', '0', 'r2-a0', ['t1'], '', Path(d) / 'runs', 4)
            cmd = json.loads((Path(d) / 'gdpval' / 'r2-a0.command.json').read_text())
            self.assertEqual(cmd[cmd.index('--reasoning-effort') + 1], common.EFFORT)
            self.assertIn('"warn_after_response_tokens": 81894', ' '.join(cmd))

    def test_error_ended_sessions_are_dropped(self):   # ds-e75 11-25: Pi gave up after 504s; pi_eval said finished
        import io, tarfile, tempfile
        from m5.ds import records
        def trial(d, name, last):
            lines = [{'type': 'session'}, {'type': 'message', 'message': {'role': 'user', 'content': 'x'}},
                     {'type': 'message', 'message': {'role': 'assistant', 'content': [], 'stopReason': 'toolUse'}},
                     {'type': 'message', 'message': {'role': 'assistant', 'content': [], **last}}]
            body = '\n'.join(json.dumps(x) for x in lines).encode()
            p = Path(d) / f'{name}.tar.gz'
            with tarfile.open(p, 'w:gz') as tf:
                ti = tarfile.TarInfo(f'{name}/{name}/x__abc/agent/pi/sessions/2026-11-25_s.jsonl')
                ti.size = len(body)
                tf.addfile(ti, io.BytesIO(body))
            return str(p)
        with tempfile.TemporaryDirectory() as d:
            bad = trial(d, 'a', {'stopReason': 'error', 'errorMessage': '504 status code (no body)'})
            good = trial(d, 'b', {'stopReason': 'stop'})
            self.assertEqual(records.error_ended(bad), (True, '504 status code (no body)'))
            self.assertEqual(records.error_ended(good), (False, ''))
            self.assertEqual(records.error_ended(str(Path(d) / 'missing.tar.gz')), (False, ''))
            # an error mid-session (Pi retried and went on) followed by a clean final message is a real trajectory
            mid = trial(d, 'c', {'stopReason': 'stop'})
            with tarfile.open(mid) as tf:
                body = tf.extractfile(tf.getmembers()[0]).read().decode().splitlines()
            body.insert(2, json.dumps({'type': 'message', 'message': {'role': 'assistant', 'content': [], 'stopReason': 'error',
                                                                      'errorMessage': '502'}}))
            data = '\n'.join(body).encode()
            with tarfile.open(mid, 'w:gz') as tf:
                ti = tarfile.TarInfo('c/c/x__abc/agent/pi/sessions/2026-11-25_s.jsonl'); ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            self.assertEqual(records.error_ended(mid), (False, ''))

    def test_parse_line(self):
        self.assertEqual(common.parse_line('{"id": "a#ds1", "x": 1}\n'), {'id': 'a#ds1', 'x': 1})
        self.assertEqual(common.parse_line('{"id": "a#ds1", "x": [1, 2{"id": "b#ds2", "x": 3}\n'), {'id': 'b#ds2', 'x': 3})
        self.assertIsNone(common.parse_line('{"id": "a#ds1", "x": [1, 2\n'))

    def test_limiter_routes_at_admission_and_counts_live_servers(self):
        import asyncio
        from m5.ds import gen_flat

        class Eng:
            urls = ['u1']

            def get(self):
                return {'urls': self.urls, 'capacity': float(len(self.urls)), 'served_name': 'm'}

            def pick(self, key):   # deterministic (str hashes vary with PYTHONHASHSEED)
                return self.urls[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(self.urls)], 'm'

        async def run():
            e = Eng()
            lim = gen_flat.Limiter(e, 1000, per_server=2)
            seen, gate = [], asyncio.Event()

            async def one(i):
                async with lim.slot(f'k{i}') as (url, _):
                    seen.append(url)
                    await gate.wait()
            tasks = [asyncio.create_task(one(i)) for i in range(6)]
            await asyncio.sleep(0.05)
            assert sorted(seen) == ['u1', 'u1'] and sum(lim.inflight.values()) == 2   # cap 2 x 1 server
            e.urls = ['u1', 'u2', 'u3']                     # two servers join: the waiters go to all three
            for t in range(3):                              # their 60 s re-check, sped up: wake the waiters
                async with lim.cv:
                    lim.cv.notify_all()
                await asyncio.sleep(0.01)
            assert len(seen) == 6 and {'u2', 'u3'} & set(seen[2:])
            e.urls = ['u2']                                 # u1 and u3 leave: their requests no longer count
            assert lim.room()[0] is (lim.inflight['u2'] < 2)
            gate.set()
            await asyncio.gather(*tasks)
            assert sum(lim.inflight.values()) == 0
            fixed = gen_flat.Limiter(e, 3)
            async with fixed.slot('a'), fixed.slot('b'), fixed.slot('c'):
                assert not fixed.room()[0]
        asyncio.run(run())

    def test_registry_file(self):
        import tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
            f.write('m5ds-a\n# m5ds-b (Pi)\nm5ds-h 0,5\nm5ds-i nan\nm5ds-c 0.5  # 2xB200\n')
        self.assertEqual(common.Engines([f'file:{f.name}', 'm5ds-x']).names(),
                         [('m5ds-a', 1.0), ('m5ds-c', 0.5), ('m5ds-x', 1.0)])   # bad lines skipped, not the rest
        e = common.Engines(['file:/nonexistent/registries.txt'])
        self.assertIsNone(e.names())                                       # unreadable: keep the last set
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as g:
            g.write('# m5ds-a (moved to Pi)\n')
        e2 = common.Engines([f'file:{g.name}'])
        e2.ep, e2.t = {'urls': ['old'], 'weights': [1.0], 'capacity': 1.0, 'served_name': 'm'}, 0
        with self.assertRaises(RuntimeError):                              # nothing live now: wait, not the old set
            e2.get()

    def test_clip_in_super_tokens(self):
        try:
            from m5.ds import gen_flat
            from tb_agents import response_budget as B
            B.super_tokenizer()
        except Exception as e:   # noqa: BLE001  (the Super tokenizer lives on /data)
            self.skipTest(f'no tokenizer: {e}')
        res = {'choices': [{'finish_reason': 'stop', 'message': {'reasoning_content': 'word ' * 400, 'content': 'answer'}}]}
        msg, fr, n, cut = gen_flat.clipped(res, 100)
        self.assertTrue(cut)
        self.assertEqual((fr, n), ('length', 100))
        msg, fr, n, cut = gen_flat.clipped(res, 100000)
        self.assertFalse(cut)
        self.assertEqual(fr, 'stop')
        self.assertEqual(msg['content'], 'answer')


if __name__ == '__main__':
    unittest.main()
