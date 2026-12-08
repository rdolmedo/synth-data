"""Sharded queue (#708): atomic claims keep shards disjoint; an earlier run's claims are taken over."""
import asyncio
import json

from task_synthesis.deepswe import common


class OpenAdmission:
    async def wait(self):
        return


def test_shards_disjoint_and_stale_takeover(tmp_path):
    specs = [{'id': i} for i in range(20)]
    work = lambda s: tmp_path / str(s['id'])   # noqa: E731
    done = []

    async def run_one(spec):
        await asyncio.sleep(0.001)
        done.append(spec['id'])
        (work(spec) / 'record.json').write_text('{}')

    # a stale claim from an earlier run on spec 3, with leftovers
    (tmp_path / '3').mkdir()
    (tmp_path / '3' / 'claim.json').write_text(json.dumps({'run': 'old'}))
    (tmp_path / '3' / 'live.jsonl').write_text('x\n')

    async def main():
        await asyncio.gather(*(common.run_queue(specs, work, run_one, 4, OpenAdmission(), 'new', shard=k)
                               for k in range(3)))
    asyncio.run(main())
    assert sorted(done) == list(range(20))                     # each spec exactly once across 3 shards
    assert not (tmp_path / '3' / 'live.jsonl').exists()        # the stale run's leftovers were cleared


def test_claim_same_run_refused(tmp_path):
    assert common.claim(tmp_path / 'a', 'r1') is True
    assert common.claim(tmp_path / 'a', 'r1') is False
    assert common.claim(tmp_path / 'a', 'r2') is True          # a new run takes over


def test_affinity_own_groups_first(tmp_path):
    import zlib
    specs = [{'id': i, 'repo': f'r{i % 6}'} for i in range(24)]
    order = []

    async def run_one(spec):
        order.append(spec['repo'])
        (tmp_path / str(spec['id']) / 'record.json').write_text('{}')

    asyncio.run(common.run_queue(specs, lambda s: tmp_path / str(s['id']), run_one, 1, OpenAdmission(), 'r',
                                 shard=1, group_of=lambda s: s['repo'], shards=3))
    mine = {f'r{k}' for k in range(6) if zlib.crc32(f'r{k}'.encode()) % 3 == 1}
    n = sum(1 for s in specs if s['repo'] in mine)
    assert set(order[:n]) == mine and len(order) == 24          # own repos first, then work-stealing the rest
