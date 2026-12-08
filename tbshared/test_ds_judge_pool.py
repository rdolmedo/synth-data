"""tbshared.ds_judge_pool: metrics parsing, backfill admission, engine choice and requests (fake registry, local fake
server)."""
import asyncio
import json
import time

import pytest

from tbshared import ds_judge_pool as dj


def metrics_page(ranks, gen=0.0):
    """A vLLM /metrics page with per-engine labels: ranks = [(running, waiting), ...]."""
    lines = ['# HELP vllm:num_requests_running x', '# TYPE vllm:num_requests_running gauge']
    for i, (run, wait) in enumerate(ranks):
        lab = f'{{engine="{i}",model_name="deepseek-v41-flash-1017"}}'
        lines += [f'vllm:num_requests_running{lab} {float(run)}', f'vllm:num_requests_waiting{lab} {float(wait)}',
                  f'vllm:generation_tokens_total{lab} {gen / len(ranks)}']
    lines.append('vllm:num_requests_running_other{engine="0"} 999')
    return '\n'.join(lines) + '\n'


def member(reg, name, urls, dp=4, age=5, served=dj.SERVED):
    d = reg / name
    d.mkdir(parents=True, exist_ok=True)
    (d / 'endpoints.json').write_text(json.dumps({'served_name': served, 'urls': urls, 'updated_at': time.time() - age,
                                                  'healthy_at': time.time() - 600}))
    (d / 'launch.json').write_text(json.dumps({'argv': ['vllm', 'serve', '--data-parallel-size', str(dp)]}))


def pool_file(tmp_path, names, **extra):
    p = tmp_path / 'ds-pool.json'
    p.write_text(json.dumps({'names': names, 'registry': str(tmp_path / 'reg'), **extra}))
    return p


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_parse_metrics_per_engine():
    per = dj.parse_metrics(metrics_page([(3, 1), (5, 0)], gen=100))
    assert per['0'] == {'running': 3.0, 'waiting': 1.0, 'gen': 50.0}
    assert per['1']['running'] == 5.0 and set(per) == {'0', '1'}


def test_members_dp_and_served_name(tmp_path):
    reg = tmp_path / 'reg'
    member(reg, 'e', ['http://h1:1/v1/'])
    member(reg, 'q', ['http://h2:1/v1'], served='qwen38')
    member(reg, 'old', ['http://h3:1/v1'], age=500)
    p = dj.DsJudgePool(pool_file(tmp_path, ['e', 'q', 'old', 'missing']))
    b = p.refresh()
    assert list(b) == ['http://h1:1/v1'] and b['http://h1:1/v1']['dp'] == 4
    assert set(p.notes) == {'q', 'old', 'missing'} and 'qwen38' in p.notes['q']


def admitted_pool(tmp_path, **extra):
    member(tmp_path / 'reg', 'e', ['http://h1:1/v1'])
    clock = Clock()
    p = dj.DsJudgePool(pool_file(tmp_path, ['e'], **extra), clock=clock)
    p.refresh()
    return p, clock, 'http://h1:1/v1'


def test_backfill_admission_rules(tmp_path):
    p, clock, u = admitted_pool(tmp_path)
    assert p.blocked(u) == 'stale'                                   # no poll yet
    p.record(u, metrics_page([(10, 0)] * 4, gen=0))
    assert p.blocked(u) == 'waiting'                                 # one zero-waiting poll is not enough
    clock.t += 15
    p.record(u, metrics_page([(10, 0)] * 4, gen=15 * 40 * 200))     # 40 running, 200 tok/s each
    assert p.blocked(u) is None and p.metrics[u]['budget'] == 15     # (100 - 40) * 0.25
    p.started[u] += 15                                               # our own starts count before the next poll
    assert p.blocked(u) == 'budget'
    p.started[u] += 50
    assert p.blocked(u) == 'load'                                    # 40 + 65 >= 100
    clock.t += 15
    p.record(u, metrics_page([(10, 1)] + [(10, 0)] * 3, gen=15 * 40 * 200 + 15 * 40 * 50))
    assert p.blocked(u) == 'waiting'                                 # a request waiting resets the streak
    clock.t += 15
    p.record(u, metrics_page([(10, 0)] * 4, gen=15 * 40 * 200 + 30 * 40 * 50))
    clock.t += 15
    p.record(u, metrics_page([(10, 0)] * 4, gen=15 * 40 * 200 + 45 * 40 * 50))
    assert p.blocked(u) == 'tps'                                     # 50 tok/s per running < 120
    clock.t += 15
    p.record(u, metrics_page([(4, 0)] * 4, gen=15 * 40 * 200 + 45 * 40 * 50 + 15 * 16 * 10))
    assert p.blocked(u) is None                                      # 16 running: below the floor's threshold
    clock.t += dj.STALE_SEC + 1
    assert p.blocked(u) == 'stale'


def test_tier_override_from_pool_file(tmp_path):
    p, clock, u = admitted_pool(tmp_path, judge_tiers={'backfill': {'max_load': 30, 'bogus': 1}})
    assert p.rules['max_load'] == 30 and 'bogus' not in p.rules
    for _ in range(2):
        p.record(u, metrics_page([(8, 0)] * 4))
        clock.t += 15
    clock.t -= 15
    assert p.blocked(u) == 'load'


def test_pick_keyed_affinity_and_hot_fallback(tmp_path):
    p, clock, u = admitted_pool(tmp_path)
    for _ in range(2):
        p.record(u, metrics_page([(5, 0)] * 4))
    picks = {f'item-{i}': p.pick(f'item-{i}') for i in range(200)}
    assert all(x[0] == u and x[2] is None for x in picks.values())
    assert {x[1] for x in picks.values()} == {0, 1, 2, 3}           # keys spread over the engines
    assert all(p.pick(k) == v for k, v in picks.items())            # stable
    key = next(k for k, v in picks.items() if v[1] == 2)
    ranks = [(5, 0)] * 4
    ranks[2] = (40, 0)
    p.record(u, metrics_page(ranks))                                 # engine 2 hot: 40 > 2 * 5 + 8
    url, rank, _ = p.pick(key)
    assert rank != 2 and p.stats['hot_rank_fallback'] == 1
    p.started_rank[(u, 0)] += 3
    assert p.pick(None)[1] in (1, 3)                                 # unkeyed: least-loaded engine


def test_no_member(tmp_path):
    p = dj.DsJudgePool(pool_file(tmp_path, []))
    assert p.pick('k') == (None, None, 'no_member')


@pytest.fixture
def no_proxy(monkeypatch):
    for k in ('no_proxy', 'NO_PROXY'):
        monkeypatch.setenv(k, '127.0.0.1,localhost')
    for k in ('http_proxy', 'HTTP_PROXY', 'https_proxy', 'HTTPS_PROXY'):
        monkeypatch.delenv(k, raising=False)


def test_chat_waits_for_admission_pins_rank_and_retries(tmp_path, no_proxy):
    aiohttp = pytest.importorskip('aiohttp')
    from aiohttp import web

    seen = []
    state = {'polls': 0, 'posts': 0}

    async def scenario():
        async def metrics(request):
            state['polls'] += 1
            wait = 1 if state['polls'] == 1 else 0                   # first poll: a request waiting -> hold
            return web.Response(text=metrics_page([(2, wait), (1, 0)], gen=10.0 * state['polls']))

        async def chat(request):
            body = await request.json()
            state['posts'] += 1
            seen.append((request.headers.get('X-data-parallel-rank'), request.headers.get('X-Gate-Client'),
                         body['model']))
            if state['posts'] == 1:
                return web.Response(status=500, text='engine died')
            if body.get('bad'):
                return web.Response(status=400, text='bad request')
            return web.json_response({'choices': [{'message': {'content': 'ok'}}]})

        app = web.Application()
        app.router.add_get('/metrics', metrics)
        app.router.add_post('/v1/chat/completions', chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        member(tmp_path / 'reg', 'e', [f'http://127.0.0.1:{port}/v1'], dp=2)
        pool = dj.DsJudgePool(pool_file(tmp_path, ['e']), client='imopb', poll_sec=0)

        async def fast_sleep(s):
            await asyncio.sleep(0)

        try:
            async with aiohttp.ClientSession(trust_env=False) as sess:
                out = await pool.chat(sess, {'messages': []}, key='PB-Basic-001', sleep=fast_sleep)
                with pytest.raises(RuntimeError, match='HTTP 400'):
                    await pool.chat(sess, {'messages': [], 'bad': True}, sleep=fast_sleep)
                return out, pool
        finally:
            await runner.cleanup()

    out, pool = asyncio.run(scenario())
    assert out['choices'][0]['message']['content'] == 'ok'
    assert pool.stats['wait_waiting'] >= 1 and pool.stats['retry'] == 1 and pool.stats['ok'] == 1
    assert all(r in ('0', '1') and c == 'imopb' and m == dj.SERVED for r, c, m in seen)
    assert seen[0][0] == seen[1][0]                                  # the key keeps its engine across the retry
