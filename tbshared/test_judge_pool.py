"""tbshared.judge_pool: pool reading, affinity, pool-file edits and request retries (fake registry, local fake server)."""
import asyncio
import json
import time

import pytest

from tbshared import judge_pool as jp


def member(root, name, urls, teacher='qwen38-27b-eval-fast', age=5, healthy=True, served='qwen38'):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {'served_name': served, 'teacher': teacher, 'urls': urls, 'updated_at': time.time() - age}
    if healthy:
        rec['healthy_at'] = time.time() - 600
    (d / 'endpoints.json').write_text(json.dumps(rec))


def pool_file(tmp_path, names, teacher='qwen38-27b-eval-fast'):
    p = tmp_path / 'judge-pool.json'
    p.write_text(json.dumps({'names': names, 'registry': str(tmp_path / 'reg'), 'owners': {}, 'teacher': teacher}))
    return p


def test_members_fresh_healthy_teacher(tmp_path):
    reg = tmp_path / 'reg'
    member(reg, 'a', ['http://h1:1/v1/', 'http://h1:2/v1'])
    member(reg, 'stale', ['http://h2:1/v1'], age=500)
    member(reg, 'starting', ['http://h3:1/v1'], healthy=False)
    member(reg, 'other', ['http://h4:1/v1'], teacher='glm53-flash')
    p = pool_file(tmp_path, ['a', 'stale', 'starting', 'other', 'missing'])
    live, notes = jp.members(jp.read_pool(p))
    assert [m['url'] for m in live] == ['http://h1:1/v1', 'http://h1:2/v1']
    assert set(notes) == {'stale', 'starting', 'other', 'missing'}
    assert 'glm53-flash' in notes['other']


def test_unreadable_pool_has_no_members(tmp_path):
    p = tmp_path / 'judge-pool.json'
    p.write_text('{not json')
    assert jp.JudgePool(p).url('k') is None


def test_rendezvous_moves_only_keys_of_removed_url():
    urls = [f'http://h{i}:1/v1' for i in range(4)]
    keys = [f'item-{i}' for i in range(2000)]
    before = {k: jp.rendezvous(k, urls) for k in keys}
    after = {k: jp.rendezvous(k, urls[:3]) for k in keys}
    moved = [k for k in keys if before[k] != after[k]]
    assert moved and all(before[k] == urls[3] for k in moved)
    share = sum(1 for k in keys if before[k] == urls[0]) / len(keys)
    assert 0.18 < share < 0.32


def test_url_affinity_bad_url_and_least_inflight(tmp_path):
    reg = tmp_path / 'reg'
    member(reg, 'a', ['http://h1:1/v1'])
    member(reg, 'b', ['http://h2:1/v1'])
    p = pool_file(tmp_path, ['a', 'b'])
    pool = jp.JudgePool(p, client='healthbench')
    u = pool.url('item-1')
    assert pool.url('item-1') == u
    pool.mark_bad(u)
    other = pool.url('item-1')
    assert other != u
    pool.mark_bad(other)          # every URL bad: still answers (all of them)
    assert pool.url('item-1') == u
    pool.bad.clear()
    pool.inflight['http://h1:1/v1'] = 3
    assert pool.url() == 'http://h2:1/v1'
    assert pool.headers('k') == {'X-Gate-Client': 'healthbench', 'X-Affinity-Key': 'k'}


def test_refresh_interval(tmp_path, monkeypatch):
    reg = tmp_path / 'reg'
    member(reg, 'a', ['http://h1:1/v1'])
    p = pool_file(tmp_path, ['a'])
    now = [1000.0]
    real = jp.serving.endpoint
    monkeypatch.setattr(jp.serving, 'endpoint', lambda name, root=None, now=None, stale_sec=120: real(name, root=root))
    pool = jp.JudgePool(p, clock=lambda: now[0], refresh_sec=60)
    assert pool.urls() == ['http://h1:1/v1']
    member(reg, 'b', ['http://h2:1/v1'])
    jp.edit(p, jp._add('b', 'me'))
    now[0] += 30
    assert pool.urls() == ['http://h1:1/v1']          # cached
    now[0] += 31
    assert pool.urls() == ['http://h1:1/v1', 'http://h2:1/v1']


def test_edit_add_remove_keeps_other_fields(tmp_path):
    p = pool_file(tmp_path, ['a'])
    jp.edit(p, jp._add('b', 'ev2-healthb'))
    jp.edit(p, jp._add('b', 'ev2-healthb'))
    d = json.loads(p.read_text())
    assert d['names'] == ['a', 'b'] and d['owners'] == {'b': 'ev2-healthb'}
    assert d['teacher'] == 'qwen38-27b-eval-fast' and 'updated_at' in d
    jp.edit(p, jp._remove('b'))
    d = json.loads(p.read_text())
    assert d['names'] == ['a'] and d['owners'] == {}
    assert not (tmp_path / 'judge-pool.json.lock').exists()


def test_edit_breaks_stale_lock(tmp_path):
    p = pool_file(tmp_path, ['a'])
    lock = tmp_path / 'judge-pool.json.lock'
    lock.write_text('1 0\n')
    import os
    os.utime(lock, (time.time() - 1000, time.time() - 1000))
    jp.edit(p, jp._add('b', 'x'))
    assert json.loads(p.read_text())['names'] == ['a', 'b']


@pytest.fixture
def no_proxy(monkeypatch):
    for k in ('no_proxy', 'NO_PROXY'):
        monkeypatch.setenv(k, '127.0.0.1,localhost')
    for k in ('http_proxy', 'HTTP_PROXY', 'https_proxy', 'HTTPS_PROXY'):
        monkeypatch.delenv(k, raising=False)


def test_chat_retries_backpressure_and_failover(tmp_path, no_proxy):
    aiohttp = pytest.importorskip('aiohttp')
    from aiohttp import web

    seen = []

    async def scenario():
        async def ok(request):
            body = await request.json()
            seen.append(('ok', request.headers.get('X-Gate-Client'), request.headers.get('X-Affinity-Key'),
                         body['model']))
            if sum(1 for x in seen if x[0] == 'ok') == 1:      # first call it gets: gate backpressure
                return web.Response(status=503, headers={'Retry-After': '0.01'}, text='busy')
            return web.json_response({'choices': [{'message': {'content': 'hi'}}]})

        async def broken(request):
            seen.append(('broken',))
            return web.Response(status=500, text='boom')

        apps = []
        ports = []
        for handler in (ok, broken):
            app = web.Application()
            app.router.add_post('/v1/chat/completions', handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, '127.0.0.1', 0)
            await site.start()
            apps.append(runner)
            ports.append(site._server.sockets[0].getsockname()[1])
        reg = tmp_path / 'reg'
        member(reg, 'good', [f'http://127.0.0.1:{ports[0]}/v1'])
        member(reg, 'bad', [f'http://127.0.0.1:{ports[1]}/v1'])
        p = pool_file(tmp_path, ['good', 'bad'])
        pool = jp.JudgePool(p, client='healthbench')

        async def fast_sleep(s):
            await asyncio.sleep(0)

        try:
            async with aiohttp.ClientSession(trust_env=False) as sess:
                outs = []
                for i in range(6):
                    outs.append(await pool.chat(sess, {'messages': []}, key=f'k{i}', sleep=fast_sleep))
                return outs, pool
        finally:
            for r in apps:
                await r.cleanup()

    outs, pool = asyncio.run(scenario())
    assert all(o['choices'][0]['message']['content'] == 'hi' for o in outs)
    oks = [s for s in seen if s[0] == 'ok']
    assert all(s[1] == 'healthbench' and s[3] == 'qwen38' for s in oks)
    assert pool.stats['backpressure'] == 1
    assert pool.stats['ok'] == 6


def test_chat_raises_on_client_error(tmp_path, no_proxy):
    aiohttp = pytest.importorskip('aiohttp')
    from aiohttp import web

    async def scenario():
        async def bad_request(request):
            return web.Response(status=400, text='bad')
        app = web.Application()
        app.router.add_post('/v1/chat/completions', bad_request)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        member(tmp_path / 'reg', 'a', [f'http://127.0.0.1:{port}/v1'])
        pool = jp.JudgePool(pool_file(tmp_path, ['a']))
        try:
            async with aiohttp.ClientSession(trust_env=False) as sess:
                with pytest.raises(RuntimeError, match='HTTP 400'):
                    await pool.chat(sess, {'messages': []})
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_cli_status(tmp_path, capsys):
    member(tmp_path / 'reg', 'a', ['http://h1:1/v1'])
    p = pool_file(tmp_path, ['a', 'gone'])
    assert jp.main(['add', 'b', '--owner', 'ev2-healthb', '--pool', str(p)]) == 0
    out = capsys.readouterr().out
    assert 'live  a' in out and 'down  gone' in out and 'down  b' in out


def test_teachers_list(tmp_path):
    reg = tmp_path / 'reg'
    member(reg, 'b200', ['http://h1:1/v1'], teacher='qwen38-27b-eval-fast')
    member(reg, 'h100', ['http://h2:1/v1'], teacher='qwen38-27b-eval-h100')
    member(reg, 'other', ['http://h3:1/v1'], teacher='glm53-flash')
    p = tmp_path / 'judge-pool.json'
    p.write_text(json.dumps({'names': ['b200', 'h100', 'other'], 'registry': str(reg),
                             'teachers': ['qwen38-27b-eval-fast', 'qwen38-27b-eval-h100']}))
    live, notes = jp.members(jp.read_pool(p))
    assert [m['name'] for m in live] == ['b200', 'h100'] and set(notes) == {'other'}


def test_per_url_cap_falls_back_then_waits(tmp_path):
    reg = tmp_path / 'reg'
    member(reg, 'a', ['http://h1:1/v1'])
    member(reg, 'b', ['http://h2:1/v1'])
    p = pool_file(tmp_path, ['a', 'b'])
    pool = jp.JudgePool(p, max_inflight_per_url=2)
    key = 'item-7'
    home = pool.url(key)
    other = ({'http://h1:1/v1', 'http://h2:1/v1'} - {home}).pop()
    pool.inflight[home] = 2
    assert pool.url(key) == other and pool.stats['cap_fallback'] == 1      # the key's URL is full: least loaded
    pool.inflight[other] = 2
    assert pool.url(key) is None and pool.why_none == 'full'
    pool.inflight[home] = 1
    assert pool.url(key) == home                                              # room again: back home
    assert jp.JudgePool(p, max_inflight_per_url=None).url(key) == home


def test_chat_waits_while_full(tmp_path):
    reg = tmp_path / 'reg'
    member(reg, 'a', ['http://h1:1/v1'])
    pool = jp.JudgePool(pool_file(tmp_path, ['a']), max_inflight_per_url=1)
    pool.inflight['http://h1:1/v1'] = 1
    sleeps = []

    async def fake_sleep(d):
        sleeps.append(d)
        if len(sleeps) == 3:
            pool.inflight['http://h1:1/v1'] = 0
            raise asyncio.CancelledError     # stop here: it waited, not failed

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(pool.chat(None, {}, key='k', sleep=fake_sleep))
    assert len(sleeps) == 3 and all(d < 2 for d in sleeps) and pool.stats['wait_full'] == 3
