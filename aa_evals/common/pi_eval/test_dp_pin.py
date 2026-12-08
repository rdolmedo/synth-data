"""DP-rank pinning on task-synthesis dp_internal registries (m5ds #578): detection from launch.json, the run config,
and the attempt env (PI_DP_RANK from THIS attempt's server size, then the Pi proxy's --dp-rank)."""
import json
import types

from aa_evals.common.pi_eval import dp, run
from aa_evals.common.pi_eval import worker as W

import common as q35common   # eval_q35/common.py (on sys.path via the worker import)


def reg(root, name, pipeline, size, urls=('http://h:1/v1',), **extra):
    d = root / name
    d.mkdir()
    (d / 'endpoints.json').write_text(json.dumps({'served_name': 'ds', 'urls': list(urls), **extra}))
    argv = ['vllm', 'serve', 'm'] + (['--data-parallel-size', str(size)] if size else [])
    (d / 'launch.json').write_text(json.dumps({'pipeline': pipeline, 'argv': argv}))
    return {'registry': str(d / 'endpoints.json'), 'urls': list(urls), **extra}


def test_flag_default_detects():
    assert run.build_parser().parse_args(['--bench', 'tb21', '--run-id', 'x']).data_parallel_size is None
    assert run.build_parser().parse_args(['--bench', 'tb21', '--run-id', 'x', '--data-parallel-size', '4']).data_parallel_size == 4


def test_detect(tmp_path):
    assert run.detect_dp_size(reg(tmp_path, 'synth', 'task-synthesis', 4)) == 4
    assert run.detect_dp_size(reg(tmp_path, 'evalsrv', 'aa-serving', 4)) == 1          # evals unchanged
    assert run.detect_dp_size(reg(tmp_path, 'nodp', 'task-synthesis', 0)) == 1
    assert run.detect_dp_size({'urls': ['http://x/v1']}) == 1                             # url: spec
    reg(tmp_path, 'two', 'task-synthesis', 2)
    agg = reg(tmp_path, 'm5ds-pi', 'task-synthesis', 0, aggregate=True,
              url_info={'http://h:1/v1': {'registry': 'synth'}, 'http://h:2/v1': {'registry': 'two'}})
    assert run.detect_dp_size(agg) == 4                                                   # on; each URL: its own size
    assert run.detect_dp_size({**agg, 'url_info': {'http://h:1/v1': {}}}) == 1            # unknown member: off
    assert run.detect_dp_size({**agg, 'url_info': {}}) == 1
    hy = tmp_path / 'hybrid'; hy.mkdir()
    (hy / 'launch.json').write_text(json.dumps({'pipeline': 'task-synthesis', 'argv': ['--data-parallel-size=4', '--data-parallel-hybrid-lb']}))
    assert dp.launch_dp_size(hy) == 1
    eq = tmp_path / 'eq'; eq.mkdir()
    (eq / 'launch.json').write_text(json.dumps({'pipeline': 'task-synthesis', 'argv': ['--data-parallel-size=4']}))
    assert dp.launch_dp_size(eq) == 4


def worker(tmp_path, config, url, url_info=None, monkeypatch=None):
    monkeypatch.setattr(W.q35.Worker, 'env', lambda *a: {'PI_DP_RANK': 'from-super'})
    w = object.__new__(W.PiEvalWorker)
    w.config = {'benchmark': 'm5ds_critpt', **config}
    w.run = tmp_path
    w.pinned = {}
    w.urls = [url]
    w.url_info = url_info or {}
    return w


def test_env_pins_to_the_attempts_server_size(tmp_path, monkeypatch):
    reg(tmp_path, 'synth', 'task-synthesis', 4)
    reg(tmp_path, 'two', 'task-synthesis', 2)
    agg_dir = str(tmp_path / 'm5ds-pi')
    info = {'http://h:1/v1': {'registry': 'synth', 'job_id': '1.0'}, 'http://h:2/v1': {'registry': 'two', 'job_id': '2.0'}}
    keys = [f't{i}__a0__r0' for i in range(64)]
    for url, size in (('http://h:1/v1', 4), ('http://h:2/v1', 2)):
        w = worker(tmp_path, {'data_parallel_size': 4, 'registry_dir': agg_dir}, url, info, monkeypatch)
        for k in keys:
            w.pinned[k] = url
            assert w.env(k, k.split('__')[0], 0)['PI_DP_RANK'] == str(q35common.dp_rank(k, size))
    w = worker(tmp_path, {'data_parallel_size': 4, 'registry_dir': agg_dir}, 'http://h:9/v1', info, monkeypatch)
    w.pinned['t__a0__r0'] = 'http://h:9/v1'   # not in url_info: no pin rather than an out-of-range rank
    assert 'PI_DP_RANK' not in w.env('t__a0__r0', 't', 0)
    w = worker(tmp_path, {'data_parallel_size': 4}, 'http://single/v1', None, monkeypatch)   # one registry: the run's size
    w.pinned['t__a0__r0'] = 'http://single/v1'
    assert w.env('t__a0__r0', 't', 0)['PI_DP_RANK'] == str(q35common.dp_rank('t__a0__r0', 4))


def test_unpinned_run_keeps_supers_env(tmp_path, monkeypatch):
    w = worker(tmp_path, {}, 'http://single/v1', None, monkeypatch)
    assert w.env('t__a0__r0', 't', 0)['PI_DP_RANK'] == 'from-super'   # no data_parallel_size: untouched


def test_proxy_gets_dp_rank():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('pi_cont16k', Path(W.__file__).resolve().parents[3] / 'gen' / 'pi_cont16k.py')
    src = Path(spec.origin).read_text()
    assert "if env.get('PI_DP_RANK'):" in src and "args += ['--dp-rank', env['PI_DP_RANK']]" in src


# ------------------------------------------------------------------------- --dp-rank-choice least_loaded
def ll_worker(tmp_path, url='http://r/v1', choice='least_loaded', monkeypatch=None, agent='pi'):
    w = worker(tmp_path, {'data_parallel_size': 4, 'dp_rank_choice': choice, 'agent': agent}, url, None, monkeypatch)
    w.state = W.q35.State(tmp_path)
    return w


def live(tmp_path, k, url='http://r/v1', rank=None, n=4, phase='agent', done=False):
    """An attempt of the run: its claim dir (with a recorded DP rank), phase marker and, when finished, its outcome."""
    d = tmp_path / 'queue' / 'claims' / k
    d.mkdir(parents=True, exist_ok=True)
    if rank is not None:
        (d / 'dp_rank.json').write_text(json.dumps({'url': url, 'n': n, 'rank': rank}))
    a = tmp_path / 'attempts' / k
    a.mkdir(parents=True, exist_ok=True)
    (a / 'phase.json').write_text(json.dumps({'phase': phase}))
    if done:
        (tmp_path / 'queue' / 'done').mkdir(parents=True, exist_ok=True)
        (tmp_path / 'queue' / 'done' / f'{k}.json').write_text('{}')


def claim(w, tmp_path, k, url='http://r/v1'):
    """What replica_claim does after State.claim: the claim dir exists, then pin and claim_dp_rank run."""
    live(tmp_path, k, url)
    w.pinned[k] = url
    w.claim_dp_rank(k)


def rec(tmp_path, k):
    return json.loads((tmp_path / 'queue' / 'claims' / k / 'dp_rank.json').read_text())


def test_least_loaded_picks_the_emptiest_rank_at_claim_and_env_uses_it(tmp_path, monkeypatch):
    w = ll_worker(tmp_path, monkeypatch=monkeypatch)
    for i, r in enumerate([0, 0, 1, 1, 2, 2, 3]):
        live(tmp_path, f'busy{i}__a0__r0', rank=r)
    live(tmp_path, 'old__a0__r0', rank=3, done=True)                      # finished: not load
    live(tmp_path, 'ended__a0__r0', rank=3, phase='verifier')             # agent loop over: no more turns
    live(tmp_path, 'other__a0__r0', url='http://s/v1', rank=3)            # another server's rank 3
    live(tmp_path, 'small__a0__r0', rank=1, n=2)                          # another size
    claim(w, tmp_path, 'new__a0__r0')
    r = rec(tmp_path, 'new__a0__r0')
    assert (r['rank'], r['n'], r['url'], r['why'], r['load']) == (3, 4, 'http://r/v1', 'least_loaded', [2, 2, 2, 1])
    assert not (tmp_path / 'queue' / 'dp_pin.lock').exists()               # released
    for i in range(3):                                                    # rank 3 fills up meanwhile
        live(tmp_path, f'late{i}__a0__r0', rank=3)
    assert w.env('new__a0__r0', 'new', 0)['PI_DP_RANK'] == '3'          # the recorded rank


def test_env_does_no_scan_and_falls_back_to_the_hash(tmp_path, monkeypatch):
    w = ll_worker(tmp_path, monkeypatch=monkeypatch)
    live(tmp_path, 'k__a0__r0')
    w.pinned['k__a0__r0'] = 'http://r/v1'
    monkeypatch.setattr(w, 'pin_dp_rank', lambda *a: (_ for _ in ()).throw(AssertionError('scan on the loop')),
                        raising=False)
    assert w.env('k__a0__r0', 'k', 0)['PI_DP_RANK'] == str(q35common.dp_rank('k__a0__r0', 4))   # no record
    w.claim_dp_rank('k__a0__r0')                                          # a failing pin never raises
    assert w.env('k__a0__r0', 'k', 0)['PI_DP_RANK'] == str(q35common.dp_rank('k__a0__r0', 4))


def test_least_loaded_spreads_new_attempts_evenly(tmp_path, monkeypatch):
    import collections
    import random
    random.seed(3)
    w = ll_worker(tmp_path, monkeypatch=monkeypatch)
    keys = [f't{i}__a0__r0' for i in range(203)]
    for k in keys:
        claim(w, tmp_path, k)
    got = collections.Counter(rec(tmp_path, k)['rank'] for k in keys)
    assert sorted(got) == [0, 1, 2, 3] and max(got.values()) - min(got.values()) <= 1
    hashed = collections.Counter(q35common.dp_rank(k, 4) for k in keys)
    assert max(hashed.values()) - min(hashed.values()) > 1                # what the default hash gives these keys
    assert [int(w.env(k, k.split('__')[0], 0)['PI_DP_RANK']) for k in keys] == [rec(tmp_path, k)['rank'] for k in keys]


def test_a_stale_pin_lock_is_taken_over_and_a_live_one_is_never_removed(tmp_path, monkeypatch):
    import os
    w = ll_worker(tmp_path, monkeypatch=monkeypatch)
    lock = tmp_path / 'queue' / 'dp_pin.lock'
    lock.mkdir(parents=True)
    (lock / 'owner').write_text('dead')
    os.utime(lock, (0, 0))                                                # a dead holder's lock
    claim(w, tmp_path, 'a__a0__r0')
    assert rec(tmp_path, 'a__a0__r0')['why'] == 'least_loaded' and not lock.exists()
    assert not list((tmp_path / 'queue').glob('dp_pin.lock.stale.*'))
    lock.mkdir()
    (lock / 'owner').write_text('alive')                                  # another worker holds it right now
    monkeypatch.setattr(W, 'DP_PIN_WAIT_S', 0.3)
    claim(w, tmp_path, 'b__a0__r0')                                       # gives up waiting, pins unlocked
    assert rec(tmp_path, 'b__a0__r0')['why'] == 'least_loaded'
    assert (lock / 'owner').read_text() == 'alive'                        # and leaves the holder's lock alone


def test_the_real_claim_wrapper_pins_once(tmp_path, monkeypatch):
    w = ll_worker(tmp_path, monkeypatch=monkeypatch)
    w.held_urls = frozenset()
    w.pin = types.MethodType(W.PiEvalWorker.pin, w)

    def inner(worker, tasks_available):                                   # State.claim: the claim dir, then the key
        live(tmp_path, 'c__a0__r0')
        return 'c__a0__r0'
    assert w.replica_claim(inner)('w', {'c'}) == 'c__a0__r0'
    first = rec(tmp_path, 'c__a0__r0')
    monkeypatch.setattr(w, 'pin_dp_rank', lambda *a: (_ for _ in ()).throw(AssertionError('pinned twice')),
                        raising=False)
    w.claim_dp_rank('c__a0__r0')                                          # tbsched's wrapper after the old rules
    assert rec(tmp_path, 'c__a0__r0') == first and w.env('c__a0__r0', 'c', 0)['PI_DP_RANK'] == str(first['rank'])


def test_hash_stays_the_default_and_oracle_runs_do_not_pin(tmp_path, monkeypatch):
    for choice in ('hash', None):
        w = ll_worker(tmp_path, choice=choice, monkeypatch=monkeypatch)
        claim(w, tmp_path, 'k__a0__r0')
        assert w.env('k__a0__r0', 'k', 0)['PI_DP_RANK'] == str(q35common.dp_rank('k__a0__r0', 4))
        assert not (tmp_path / 'queue' / 'claims' / 'k__a0__r0' / 'dp_rank.json').exists()
    w = ll_worker(tmp_path, agent='oracle', monkeypatch=monkeypatch)
    claim(w, tmp_path, 'o__a0__r0')
    assert not (tmp_path / 'queue' / 'claims' / 'o__a0__r0' / 'dp_rank.json').exists()
    assert run.build_parser().parse_args(['--bench', 'tb21', '--run-id', 'x']).dp_rank_choice is None


def test_least_loaded_warns_without_dp_ranks(capsys):
    run.check_dp_rank_choice('least_loaded', 4)
    run.check_dp_rank_choice('hash', 1)
    assert capsys.readouterr().err == ''
    run.check_dp_rank_choice('least_loaded', 1)
    assert 'no effect' in capsys.readouterr().err
