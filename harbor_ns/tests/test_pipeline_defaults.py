"""Defaults that differ between pipelines on main (#480): aa-evals/eval keep their own unless the synth variables are
set (synth/worker.py).

  PYTHONPATH=/opt/aai/venvs/testdeps:$PWD \
    /opt/aai/venvs/harbor/bin/python -m pytest -q harbor_ns/tests/test_pipeline_defaults.py
"""
import pytest

from harbor_ns.environment import service_proxy_env


# Image eviction is one rule for every pipeline since #451 lesson 7: tests/test_scratch_recovery.py.


def _rootfs(tmp_path):
    r = tmp_path / 'rootfs'
    (r / 'etc').mkdir(parents=True)
    (r / 'etc' / 'hosts').write_text('127.0.0.10 api.lab.internal\n10.1.2.3 db.example\n')
    return r


@pytest.fixture
def proxy(monkeypatch):
    from harbor_ns import sandbox
    for k in ('HARBOR_NS_OFFLINE_PROXY_HOSTS', 'HARBOR_NS_NO_PROXY'):   # read from the process env, not `env`
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sandbox, '_PROXY_URL', 'http://proxy.internal:8080', raising=False)
    monkeypatch.setattr(sandbox, 'proxy_url', lambda: 'http://proxy.internal:8080')


def test_offline_service_keeps_online_no_proxy_by_default(tmp_path, proxy):
    """aa-evals/eval: a service started without internet gets the same no_proxy as an online one."""
    r = _rootfs(tmp_path)
    off = service_proxy_env({'main': '10.0.0.2'}, r, internet=False, env={})
    on = service_proxy_env({'main': '10.0.0.2'}, r, internet=True, env={})
    assert off == on and 'api.lab.internal' not in off['no_proxy'] and '.internal' not in off['no_proxy']


def test_offline_service_bypass_with_synth_flag(tmp_path, proxy):
    r = _rootfs(tmp_path)
    px = service_proxy_env({'main': '10.0.0.2'}, r, internet=False, env={'HARBOR_NS_OFFLINE_BYPASS': '1'})
    no = px['no_proxy'].split(',')
    assert 'api.lab.internal' in no and 'db.example' in no and '.internal' in no and '10.0.0.0/8' in no
    # online services never get the offline additions
    on = service_proxy_env({'main': '10.0.0.2'}, r, internet=True, env={'HARBOR_NS_OFFLINE_BYPASS': '1'})
    assert '.internal' not in on['no_proxy'].split(',')


def test_offline_package_proxy_and_bare(tmp_path, proxy):
    r = _rootfs(tmp_path)
    px = service_proxy_env({}, r, internet=False, env={'HARBOR_NS_OFFLINE_PROXY_URL': 'http://127.0.0.1:3128',
                                                       'HARBOR_NS_OFFLINE_PIP_INDEX': 'http://127.0.0.1:3128/pypi/simple/'})
    assert px['http_proxy'] == 'http://127.0.0.1:3128' and 'api.lab.internal' in px['no_proxy']
    assert px['PIP_INDEX_URL'].endswith('/pypi/simple/') and px['PIP_TRUSTED_HOST'] == '127.0.0.1'
    assert service_proxy_env({}, r, internet=False, env={'HARBOR_NS_OFFLINE_NO_PROXY': '1'}) == {}


class _Box:
    """The part of Sandbox that _apply_network_policy uses."""

    def __init__(self, env):
        self.base_env, self.internet = dict(env), True

    async def set_internet(self, on):
        self.internet = on

    async def replace_env(self, old, new, own):
        from harbor_ns.sandbox import swap_env
        swap_env(self.base_env, old, new, own)


def _policy_switch(tmp_path, monkeypatch, flags):
    """A service started online (no network mode in [environment]), then a no-network phase and back."""
    import asyncio
    from types import SimpleNamespace

    from harbor.models.task.config import NetworkMode, NetworkPolicy

    from harbor_ns.builder import ImageMeta
    from harbor_ns.environment import NsEnvironment, Service
    for k in ('HARBOR_NS_OFFLINE_NO_PROXY', 'HARBOR_NS_OFFLINE_BYPASS', 'HARBOR_NS_OFFLINE_PROXY_URL'):
        monkeypatch.delenv(k, raising=False)
    for k, v in flags.items():
        monkeypatch.setenv(k, v)
    tmp_path.mkdir(exist_ok=True)
    s = Service(name='main', rootfs=_rootfs(tmp_path), meta=ImageMeta(env={'PATH': '/bin', 'MAVEN_OPTS': '-Xmx1g'}))
    s.proxy = NsEnvironment._service_proxy(s, {}, True)
    s.box = _Box({**s.meta.env, **s.proxy})
    env = SimpleNamespace(_services={'main': s}, _service_proxy=NsEnvironment._service_proxy)
    phases = []
    for mode in (NetworkMode.NO_NETWORK, NetworkMode.PUBLIC):
        asyncio.run(NsEnvironment._apply_network_policy(env, NetworkPolicy(network_mode=mode)))
        phases.append(dict(s.box.base_env))
    return phases


def test_no_network_phase_drops_the_proxy_with_offline_no_proxy(tmp_path, monkeypatch, proxy):
    """ev2-deepswe: DeepSWE v1.1 sandboxes start online and go offline per phase; with HARBOR_NS_OFFLINE_NO_PROXY=1
    the no-network phase must see no proxy variables (as a service started offline, and as Docker), and get them
    back online. Its own MAVEN_OPTS comes back without the proxy's JVM options."""
    off, on = _policy_switch(tmp_path, monkeypatch, {'HARBOR_NS_OFFLINE_NO_PROXY': '1'})
    assert not any(k.lower().endswith('_proxy') for k in off) and 'UPCC_FLAGS' not in off
    assert off['MAVEN_OPTS'] == '-Xmx1g' and off['PATH'] == '/bin'
    assert on['http_proxy'] == 'http://proxy.internal:8080' and on['MAVEN_OPTS'].startswith('-Xmx1g -Dhttp.proxyHost=proxy')


def test_no_network_phase_follows_the_offline_rules(tmp_path, monkeypatch, proxy):
    """Without flags an offline service keeps the online variables (aa-evals, eval): nothing changes at the switch.
    With HARBOR_NS_OFFLINE_BYPASS=1 (synth) the no-network phase gets the offline no_proxy, as at an offline start."""
    off, on = _policy_switch(tmp_path / 'plain', monkeypatch, {})
    assert off == on and off['http_proxy'] == 'http://proxy.internal:8080'
    off, on = _policy_switch(tmp_path / 'synth', monkeypatch, {'HARBOR_NS_OFFLINE_BYPASS': '1'})
    assert '.internal' in off['no_proxy'].split(',') and '.internal' not in on['no_proxy'].split(',')


def test_strip_proxy_lines(tmp_path):
    from harbor_ns.sandbox import strip_proxy_lines
    f = tmp_path / 'environment'
    f.write_text('LANG=C.UTF-8\nhttp_proxy="http://proxy.internal:8080"\nNO_PROXY="localhost"\n')
    strip_proxy_lines(f)
    assert f.read_text() == 'LANG=C.UTF-8\n'
    strip_proxy_lines(tmp_path / 'missing')   # no file: nothing to do
