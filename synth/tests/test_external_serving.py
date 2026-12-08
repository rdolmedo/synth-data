"""[serving] external: a campaign on shared servers of the task-synthesis registry (synth/external.py)."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from synth import condor, external
from synth import controller as controller_module
from synth.config import ADMISSION_DEFAULTS, PROTOCOL_DEFAULTS, Campaign, load_teacher

TEACHER = load_teacher('deepseek-v41-flash-1017')


def server(root, name, url, dp=4, max_len=132000, age=5, request=None, served=None, healthy=True):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {'served_name': served or TEACHER['served_name'], 'urls': [url] if isinstance(url, str) else url,
           'healthy_at': time.time() - 600 if healthy else None, 'updated_at': time.time() - age,
           'job_id': f'{abs(hash(name)) % 10 ** 6}.0', 'weights_revision': TEACHER['revision'],
           'request': request if request is not None else TEACHER['request']}
    (d / 'endpoints.json').write_text(json.dumps(rec))
    argv = ['vllm', 'serve', '--max-model-len', str(max_len), '--data-parallel-size', str(dp)]
    (d / 'launch.json').write_text(json.dumps({'argv': argv}))


def config(ext):
    return {'teacher': TEACHER, 'serving': {'external': ext}}


class Backends(unittest.TestCase):
    def test_fresh_matching_dp_server_is_one_backend_with_its_ranks(self):
        with tempfile.TemporaryDirectory() as root:
            server(root, 'a', 'http://h1:1/v1')
            ready, notes = external.backends(config(['a']), PROTOCOL_DEFAULTS, {}, root=root)
            self.assertEqual(list(ready), ['x0r0'])
            self.assertEqual(ready['x0r0']['dp_size'], 4)
            self.assertEqual(ready['x0r0']['url'], 'http://h1:1/v1')
            self.assertEqual(notes, {})

    def test_left_out_stale_starting_missing_or_different(self):
        with tempfile.TemporaryDirectory() as root:
            server(root, 'stale', 'http://h1:1/v1', age=500)
            server(root, 'starting', 'http://h2:1/v1', healthy=False)
            server(root, 'other_req', 'http://h3:1/v1', request={**TEACHER['request'], 'pi_thinking': 'high'})
            server(root, 'short', 'http://h4:1/v1', max_len=65536)
            server(root, 'other_model', 'http://h5:1/v1', served='glm')
            names = ['stale', 'starting', 'other_req', 'short', 'other_model', 'gone']
            ready, notes = external.backends(config(names), PROTOCOL_DEFAULTS, {}, root=root)
            self.assertEqual(ready, {})
            self.assertEqual(sorted(notes), sorted(names))
            self.assertIn('max-model-len', notes['short'])
            # attempts already on a stale server keep it
            ready, _ = external.backends(config(names), PROTOCOL_DEFAULTS, {}, include_stale=True, root=root)
            self.assertEqual([b['external'] for b in ready.values()], ['stale'])

    def test_replica_urls_are_backends_without_ranks(self):
        with tempfile.TemporaryDirectory() as root:
            server(root, 'r', ['http://h1:1/v1', 'http://h1:2/v1'])
            ready, _ = external.backends(config(['r']), PROTOCOL_DEFAULTS, {}, root=root)
            self.assertEqual({k: v['dp_size'] for k, v in ready.items()}, {'x0r0': 1, 'x0r1': 1})

    def test_pool_file_rotation_keeps_backend_names(self):
        with tempfile.TemporaryDirectory() as root:
            pool = Path(root) / 'pool.json'
            for n, h in (('a', 'h1'), ('b', 'h2'), ('c', 'h3')):
                server(root, n, f'http://{h}:1/v1')
            ids = {}
            pool.write_text(json.dumps({'names': ['a', 'b']}))
            ready, _ = external.backends(config(str(pool)), PROTOCOL_DEFAULTS, ids, root=root)
            self.assertEqual({k: v['external'] for k, v in ready.items()}, {'x0r0': 'a', 'x1r0': 'b'})
            pool.write_text(json.dumps({'names': ['b', 'c']}))   # a retires, c replaces it
            ready, _ = external.backends(config(str(pool)), PROTOCOL_DEFAULTS, ids, root=root)
            self.assertEqual({k: v['external'] for k, v in ready.items()}, {'x1r0': 'b', 'x2r0': 'c'})
            # a still runs: attempts on it continue (include_stale view), no new ones go there
            ready, _ = external.backends(config(str(pool)), PROTOCOL_DEFAULTS, ids, include_stale=True, root=root)
            self.assertEqual({k: v['external'] for k, v in ready.items()}, {'x0r0': 'a', 'x1r0': 'b', 'x2r0': 'c'})
            (Path(root) / 'a' / 'endpoints.json').unlink()   # a stopped
            ready, _ = external.backends(config(str(pool)), PROTOCOL_DEFAULTS, ids, include_stale=True, root=root)
            self.assertNotIn('x0r0', ready)
            pool.write_text('{broken')
            self.assertEqual(external.names(config(str(pool))), [])

    def test_pool_file_names_its_registry(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as elsewhere:
            server(root, 'a', 'http://h1:1/v1')
            pool = Path(elsewhere) / 'pool.json'
            pool.write_text(json.dumps({'names': ['a'], 'registry': root}))
            ready, _ = external.backends(config(str(pool)), PROTOCOL_DEFAULTS, {})
            self.assertEqual(list(ready), ['x0r0'])


class ControllerOnExternal(unittest.TestCase):
    def make(self, d, root, ext):
        campaign = Campaign({'id': 'ext', 'root': d, 'teacher': TEACHER, 'protocol': dict(PROTOCOL_DEFAULTS),
                             'admission': {**ADMISSION_DEFAULTS, 'period_seconds': 0}, 'eval': {'enabled': False},
                             'smoke': {'attempts': []}, 'workers': {'count': 1, 'slots': 64},
                             'serving': {'jobs': 1, 'gpus_per_job': 4, 'external': ext, 'external_max_agents': 6},
                             'train': {'mode': 'per_task', 'trajectories_per_task': 1,
                                       'task_list': [f't{i}' for i in range(12)]}})
        campaign.ops.mkdir(parents=True)
        condor._RECEIPTS.clear()
        condor._LISTINGS.clear()
        return controller_module.Controller(campaign)

    def test_no_serving_jobs_ranks_balanced_and_admission(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as root, \
                mock.patch.dict(os.environ, {'TASKSYNTH_SERVING_ROOT': root}):
            server(root, 'a', 'http://h1:1/v1')
            c = self.make(d, root, ['a'])
            with mock.patch.object(condor, 'submit_serving') as submit:
                c.ensure_serving({})
                submit.assert_not_called()
            self.assertIsNone(c.autoscale_params())
            ready = c.backends({})
            self.assertEqual(list(ready), ['x0r0'])
            for i in range(8):
                c.assign('train', f't{i}', 0, 0, ready['x0r0'], publish=False)
            ranks = sorted(i['dp_rank'] for i in c.active())
            self.assertEqual(ranks, [0, 0, 1, 1, 2, 2, 3, 3])
            sample = {'timestamp': time.time(), 'raw': {'wait': 0, 'kv': 0.1, 'run': 3}}
            with mock.patch.object(c, 'backend_sample', return_value=sample):
                st = c.admission(ready)['x0r0']
            self.assertEqual((st['limit'], st['room'], st['paused']), (6, 0, False))   # 8 active > cap 6
            # a queue on the server: hold new attempts only after 60 s of waiting
            for i in range(8):
                c.s['items'].pop(f'{c.c.slug}-{c.c.id}-train-t{i}-a0-r0')
            busy = {'timestamp': time.time(), 'raw': {'wait': 5}}
            with mock.patch.object(c, 'backend_sample', return_value=busy):
                self.assertEqual(c.admission(ready)['x0r0']['room'], 6)
                c.s['backends']['x0r0']['waiting_since'] = time.time() - 61
                st = c.admission(ready)['x0r0']
            self.assertEqual((st['room'], st['paused'], st['causes']), (0, True, ['server_queue']))
            with mock.patch.object(c, 'backend_sample', return_value=sample):
                self.assertEqual(c.admission(ready)['x0r0']['room'], 6)

    def test_pool_manager_load_and_rate_caps(self):
        """external_max_server_load (running + waiting of every client) and external_min_tok_s_per_running are off
        unless set; set, the first pauses at once, the second after external_wait_hold_sec."""
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as root, \
                mock.patch.dict(os.environ, {'TASKSYNTH_SERVING_ROOT': root}):
            server(root, 'a', 'http://h1:1/v1')
            c = self.make(d, root, ['a'])
            ready = c.backends({})
            full = {'timestamp': time.time(), 'raw': {'wait': 0, 'run': 180}, 'srv_gen_tok_s': 9000}   # 50 tok/s each
            with mock.patch.object(c, 'backend_sample', return_value=full):
                self.assertEqual(c.admission(ready)['x0r0']['causes'], [])
                c.c.config['admission'].update(external_max_server_load=175, external_min_tok_s_per_running=120)
                st = c.admission(ready)['x0r0']
                self.assertEqual((st['room'], st['causes']), (0, ['server_load']))
                c.s['backends']['x0r0']['slow_since'] = time.time() - 61
                self.assertEqual(c.admission(ready)['x0r0']['causes'], ['server_load', 'server_slow'])
            fast = {'timestamp': time.time(), 'raw': {'wait': 0, 'run': 100}, 'srv_gen_tok_s': 18000}
            with mock.patch.object(c, 'backend_sample', return_value=fast):
                st = c.admission(ready)['x0r0']
            self.assertEqual((st['room'], st['causes']), (6, []))
            self.assertNotIn('slow_since', c.s['backends']['x0r0'])

    def test_attempt_without_endpoint_file_is_interrupted_after_90s(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as root, \
                mock.patch.dict(os.environ, {'TASKSYNTH_SERVING_ROOT': root}):
            server(root, 'a', 'http://h1:1/v1')
            server(root, 'b', 'http://h2:1/v1')
            c = self.make(d, root, ['a', 'b'])
            ready = c.backends({})
            c.assign('train', 't0', 0, 0, ready['x0r0'], publish=False)
            c.active()[0].pop('endpoint_file')   # started before endpoint files (an older worker): not movable
            (Path(root) / 'a' / 'endpoints.json').unlink()
            view = c.backends({}, include_stale=True)
            self.assertEqual(list(view), ['x1r0'])
            c.check_backends(view)
            self.assertFalse(c.active()[0].get('infrastructure_failure'))
            c.s['backend_missing_since'] = {k: time.time() - 91 for k in c.s['backend_missing_since']}
            c.check_backends(view)
            self.assertEqual(c.active()[0].get('infrastructure_failure'), 'OwnedBackendRestart')

    def test_gone_server_moves_its_attempts_to_the_listed_server_with_room(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as root, \
                mock.patch.dict(os.environ, {'TASKSYNTH_SERVING_ROOT': root}):
            server(root, 'a', 'http://h1:1/v1')
            server(root, 'b', 'http://h2:1/v1')
            server(root, 'c', 'http://h3:1/v1')
            pool = Path(root) / 'pool.json'
            pool.write_text(json.dumps({'names': ['a', 'b', 'c']}))
            c = self.make(d, root, str(pool))
            ready = c.backends({})
            for i in range(4):
                c.assign('train', f't{i}', 0, 0, ready['x0r0'], publish=False)
            c.assign('train', 't9', 0, 0, ready['x1r0'], publish=False)   # b has less room than c
            self.assertTrue(all(i['endpoint_file'] for i in c.active()))
            pool.write_text(json.dumps({'names': ['b', 'c']}))   # a retires: its attempts stay while it runs
            c.check_backends(c.backends({}, include_stale=True))
            self.assertEqual(sorted(i['backend'] for i in c.active()), ['x0r0'] * 4 + ['x1r0'])
            (Path(root) / 'a' / 'endpoints.json').unlink()      # a stopped: they move, nothing is interrupted
            c.check_backends(c.backends({}, include_stale=True))
            moved = [i['backend'] for i in c.active() if i['task'] != 't9']
            self.assertEqual(sorted(moved), ['x1r0', 'x2r0', 'x2r0', 'x2r0'])   # most room first: c 6, b 5 of cap 6
            for item in c.active():
                self.assertFalse(item.get('infrastructure_failure'))
                url = {'x1r0': 'http://h2:1/v1', 'x2r0': 'http://h3:1/v1'}[item['backend']]
                self.assertEqual(item['endpoint'], url)
                if item['task'] != 't9':
                    self.assertEqual((c.raw(item) / 'endpoint.txt').read_text(), url + '\n')
                    self.assertEqual(item['moves'][0]['from'], 'x0r0')
            sample = {'timestamp': time.time(), 'raw': {'wait': 0, 'kv': 0.1, 'run': 3}}
            with mock.patch.object(c, 'backend_sample', return_value=sample):
                st = c.admission(c.backends({}))
            self.assertEqual(st['x1r0']['active'] + st['x2r0']['active'], 5)   # moved attempts count where they run

    def test_stale_server_moves_after_5_min_and_no_target_waits_then_interrupts(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as root, \
                mock.patch.dict(os.environ, {'TASKSYNTH_SERVING_ROOT': root}):
            server(root, 'a', 'http://h1:1/v1')
            server(root, 'b', 'http://h2:1/v1')
            c = self.make(d, root, ['a', 'b'])
            ready = c.backends({})
            c.assign('train', 't0', 0, 0, ready['x0r0'], publish=False)
            rec = json.loads((Path(root) / 'a' / 'endpoints.json').read_text())   # its publisher died: stale, same
            rec['updated_at'] = time.time() - 500                                  # server (it might still answer)
            (Path(root) / 'a' / 'endpoints.json').write_text(json.dumps(rec))
            c.check_backends(c.backends({}, include_stale=True))
            self.assertEqual(c.active()[0]['backend'], 'x0r0')
            c.s['backend_missing_since'] = {k: time.time() - 301 for k in c.s['backend_missing_since']}
            c.check_backends(c.backends({}, include_stale=True))
            self.assertEqual(c.active()[0]['backend'], 'x1r0')
            (Path(root) / 'b' / 'endpoints.json').unlink()   # now no listed server at all
            (Path(root) / 'a' / 'endpoints.json').unlink()
            c.check_backends(c.backends({}, include_stale=True))
            self.assertFalse(c.active()[0].get('infrastructure_failure'))   # the guard holds its request meanwhile
            c.s['backend_missing_since'] = {k: time.time() - 1501 for k in c.s['backend_missing_since']}
            c.check_backends(c.backends({}, include_stale=True))
            self.assertEqual(c.active()[0].get('infrastructure_failure'), 'ExternalServerGone')


class WholeCampaignOnExternal(unittest.TestCase):
    def test_runs_to_completion_without_serving_jobs(self):
        from synth.common import read
        from synth.tests.test_controller_sim import FakeCluster, simulate

        class WorkersOnly(FakeCluster):
            def publish(self):   # no serving jobs: only worker heartbeats (and the shared server stays fresh)
                server(root, 'a', 'http://h1:1/v1')
                for receipt in condor.receipts(self.c):
                    if receipt['role'] == 'worker' and receipt['job_id'] in self.jobs:
                        from synth.common import atomic
                        atomic(self.c.ops / 'workers' / str(receipt['index']) / 'heartbeat.json',
                               {'updated_at': time.time(), 'job_id': receipt['job_id'], 'active': []})

        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as root, \
                mock.patch.dict(os.environ, {'TASKSYNTH_SERVING_ROOT': root}):
            server(root, 'a', 'http://h1:1/v1')
            pool = Path(root) / 'pool.json'
            pool.write_text(json.dumps({'names': ['a']}))
            campaign = Campaign({'id': 'extsim', 'root': d, 'teacher': TEACHER, 'protocol': dict(PROTOCOL_DEFAULTS),
                                 'admission': {**ADMISSION_DEFAULTS, 'period_seconds': 0}, 'eval': {'enabled': False},
                                 'smoke': {'attempts': []}, 'workers': {'count': 2, 'slots': 4},
                                 'serving': {'external': str(pool)},   # no jobs / gpus_per_job at all
                                 'train': {'mode': 'per_task', 'trajectories_per_task': 1,
                                           'max_extra_attempts_per_task': 2, 'baseline_manifests': [],
                                           'task_list': ['a', 'b', 'c', 'd']}})
            campaign.ops.mkdir(parents=True)
            cluster = WorkersOnly(campaign)
            sample = {'timestamp': time.time() + 10 ** 6, 'raw': {'wait': 0, 'kv': 0.1, 'run': 1}}
            with mock.patch.object(controller_module.Controller, 'backend_sample', return_value=sample):
                c, _ = simulate(self, campaign, cluster, {})
            self.assertEqual([r for r in condor.receipts(campaign) if r['role'] == 'serving'], [])
            items = [i for i in c.s['items'].values() if i['kind'] == 'train']
            self.assertTrue(items and all(i['backend'] == 'x0r0' and i.get('dp_rank') in range(4) for i in items))
            self.assertEqual(read(campaign.ops / 'admission.json')['mode'], 'external')


if __name__ == '__main__':
    unittest.main()
