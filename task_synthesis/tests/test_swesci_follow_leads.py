"""swesci survey --follow-leads: derive passes run on their own task, not behind an agentic batch."""
import asyncio, json, types
from pathlib import Path
import task_synthesis.swesci.survey as sv


def test_derives_run_while_an_agentic_batch_is_in_flight(tmp_path, monkeypatch):
    d = tmp_path / 's3'
    specs = [{'repo': 'o/a', 'sha': 'a1', 'work': 'a1'}, {'repo': 'o/b', 'sha': 'b1', 'work': 'b1'}]
    (d / 'work' / 'a1').mkdir(parents=True)
    (d / 'work' / 'a1' / 'derive.json').write_text('{}')   # a1: derive failed -> agentic
    parents = {'n': 0}
    monkeypatch.setattr(sv, 'good_parents', lambda: {'o/b': [1]} if parents['n'] else {})
    monkeypatch.setattr(sv, 'nearest_parent', lambda ps, s: (ps.get(s['repo']) or [None])[0])
    monkeypatch.setattr(sv, 'round_done', lambda r: False)
    monkeypatch.setattr(sv, 'ROUNDS', tmp_path)
    log = []
    real_wait_for = asyncio.wait_for

    async def fast_wait_for(aw, timeout):   # deriver's 5-min pause -> 0.05 s
        return await real_wait_for(aw, 0.05)
    monkeypatch.setattr(sv.asyncio, 'wait_for', fast_wait_for)

    async def derive_one(spec, ps=None):
        if sv.nearest_parent(ps, spec) is None:
            return False
        log.append(('derive', spec['sha']))
        w = d / 'work' / spec['work']
        w.mkdir(parents=True, exist_ok=True)
        (w / 'record.json').write_text('{"status": "good"}')
        return True

    async def run_queue(items, work_of, one, *args, **kw):
        log.append(('batch start', [s['sha'] for s in items]))
        parents['n'] = 1                    # a new lead lands while the batch runs
        for _ in range(100):                # the batch lasts until the derive has happened
            if ('derive', 'b1') in log:
                break
            await asyncio.sleep(0.01)
        for s in items:
            (Path(work_of(s)) / 'record.json').write_text('{"status": "good"}')
        log.append(('batch end', None))
    monkeypatch.setattr(sv, 'run_queue', run_queue)

    a = types.SimpleNamespace(follow_leads='s2', concurrency=4, run_id='r', shard=0, shard_offset=0)
    asyncio.run(asyncio.wait_for(sv.follow_leads(a, d, specs, derive_one, None, None), 5))
    assert log.index(('derive', 'b1')) < log.index(('batch end', None)), log
