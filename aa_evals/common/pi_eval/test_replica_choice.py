"""--replica-choice least_loaded (m5ds #578): a new attempt is pinned to the less loaded of two random registry URLs
(power of two choices), by the registry's load plus this worker's own pins since its last refresh; recorded in the claim
dir; the default 'hash' is unchanged."""
import collections
import json
import random
import types

from aa_evals.common.pi_eval import worker as W


def fake(tmp_path, urls, loads, choice='least_loaded', held=(), open_urls=None, url_info=None):
    w = types.SimpleNamespace(run=tmp_path, config={'replica_choice': choice}, urls=list(urls), held_urls=frozenset(held),
                              loads=dict(loads), pinned={}, pinned_since={}, url_info=url_info or {},
                              open_urls=list(urls) if open_urls is None else open_urls)
    w.pin_least_loaded = types.MethodType(W.PiEvalWorker.pin_least_loaded, w)
    w.pin = types.MethodType(W.PiEvalWorker.pin, w)
    return w


def key(i):
    return f'task{i}__a0__r0'


def test_least_loaded_prefers_the_idle_server_and_records_it(tmp_path):
    random.seed(0)
    w = fake(tmp_path, ['http://a/v1', 'http://b/v1'], {'http://a/v1': 900, 'http://b/v1': 10})
    url = w.pin(key(1))
    assert url == 'http://b/v1' and w.pinned[key(1)] == url
    rec = json.loads((tmp_path / 'queue' / 'claims' / key(1) / 'replica.json').read_text())
    assert rec['url'] == url and rec['why'] == 'least_loaded'


def test_spread_without_herding(tmp_path):
    random.seed(1)
    urls = [f'http://s{i}/v1' for i in range(6)]
    w = fake(tmp_path, urls, {u: 0 for u in urls})
    c = collections.Counter(w.pin(key(i)) for i in range(600))   # one refresh window: own pins count as load
    assert set(c) == set(urls) and max(c.values()) - min(c.values()) <= 30


def test_hash_default_is_unchanged(tmp_path):
    w = fake(tmp_path, ['http://a/v1', 'http://b/v1'], {}, choice='hash')
    assert w.pin(key(1)) is None and not w.pinned   # no gate holds: the hashed replica (url_for), as before


def test_open_and_held_urls_and_provenance(tmp_path):
    random.seed(2)
    urls = ['http://a/v1', 'http://b/v1', 'http://c/v1']
    info = {'http://c/v1': {'registry': 'm5ds-c', 'job_id': '1.0', 'numerics_sha256': 'n'}}
    w = fake(tmp_path, urls, {}, held=['http://a/v1'], open_urls=['http://a/v1', 'http://c/v1'], url_info=info)
    for i in range(20):   # a is held, b is over the ceiling: only c remains (a single candidate, no sample error)
        assert w.pin(key(i)) == 'http://c/v1'
    rec = json.loads((tmp_path / 'queue' / 'claims' / key(0) / 'replica.json').read_text())
    assert rec['server'] == info['http://c/v1']


def test_pin_never_raises_without_a_config(tmp_path):   # test_replica_gate's fakes carry no config
    w = fake(tmp_path, ['http://a/v1', 'http://b/v1'], {}, choice='hash')
    del w.config
    assert w.pin(key(1)) is None


def test_aggregate_keys_normalized_like_urls(tmp_path, monkeypatch):
    from aa_evals.common.harbor_mswea import endpoint
    reg = tmp_path / 'm5ds-pi'
    reg.mkdir()
    (reg / 'endpoints.json').write_text(json.dumps({'served_name': 'ds', 'urls': ['http://a:1/', 'http://b:1/v1'],
                                                    'open': ['http://a:1/'], 'load': {'http://a:1/': 3},
                                                    'url_info': {'http://a:1': {'registry': 'm5ds-a'}}, 'aggregate': True}))
    monkeypatch.setattr(endpoint, 'SERVING_ROOT', str(tmp_path))
    r = endpoint.resolve('serving:m5ds-pi')
    assert r['urls'] == ['http://a:1/v1', 'http://b:1/v1'] and r['open'] == ['http://a:1/v1'] and r['aggregate']
    assert r['load'] == {'http://a:1/v1': 3} and r['url_info'] == {'http://a:1/v1': {'registry': 'm5ds-a'}}
