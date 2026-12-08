"""ImageStore with delta images (#704): persist, unpack on another node, fallbacks, migration of flat images.

Dockerfiles here only COPY/ENV/WORKDIR, so the real ImageStore._build runs without a sandbox."""
import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest

from harbor_ns import builder, layers, migrate_delta
from harbor_ns.builder import BuildError, ImageMeta, ImageStore
from harbor_ns.sandbox import RuntimeConfig
from harbor_ns.tests.test_layers import OWNER, make_base, pytestmark, put  # noqa: F401  (pytestmark: needs the tools)

REF = 'local/testbase:1'


def publish_base(shared: Path, work: Path, ref: str = REF, extra: bytes | None = None) -> Path:
    tree = make_base(work / f'tree-{os.getpid()}-{len(list(work.glob("tree-*")))}')
    if extra is not None:
        put(tree, 'etc/extra', extra)
    sq = shared / 'bases' / f'{builder._safe_name(ref)}.sqfs'
    sq.parent.mkdir(parents=True, exist_ok=True)
    tmp = sq.with_name(sq.name + '.tmp')
    tmp.unlink(missing_ok=True)
    subprocess.run(['mksquashfs', str(tree), str(tmp), '-comp', 'zstd', '-quiet', '-no-progress'], check=True)
    os.replace(tmp, sq)
    meta = ImageMeta(base=ref, oci=True, env={'PATH': builder.DEFAULT_PATH}, cmd=['/bin/sh'])
    sq.with_suffix('.json').write_text(json.dumps(meta.to_json()))
    layers.remove_tree(tree)
    return sq


def new_store(tmp_path: Path, name: str) -> ImageStore:
    rt = RuntimeConfig(nsinit=tmp_path / 'nsinit', work_root=tmp_path / name / 'boxes', nsfake=tmp_path / 'nsfake.so')
    return ImageStore(local_root=tmp_path / name / 'local', shared_root=tmp_path / 'shared', rt=rt, nsfake=rt.nsfake,
                      network_rebuilds=0)


def context(tmp_path: Path, dockerfile: str, name: str = 'ctx') -> Path:
    ctx = tmp_path / name
    put(ctx, 'app/main.py', b'print("task")\n' * 50)
    put(ctx, 'app/data/table.csv', b'a,b\n1,2\n' * 100)
    (ctx / 'Dockerfile').write_text(dockerfile)
    return ctx


DOCKERFILE = f'FROM {REF}\nENV TASK=1\nCOPY app/ /app/\nWORKDIR /app\n'


@pytest.fixture
def shared(tmp_path, monkeypatch):
    monkeypatch.delenv(layers.LAYOUT_ENV, raising=False)
    monkeypatch.delenv('HARBOR_NS_MULTIUID', raising=False)
    publish_base(tmp_path / 'shared', tmp_path)
    return tmp_path / 'shared'


def no_rebuild(monkeypatch):
    async def _build(self, *a, **k):
        raise AssertionError('the image was rebuilt instead of unpacked')
    monkeypatch.setattr(ImageStore, '_build', _build)


def persisted(store, key):
    flat, delta, js = store._shared_image(key)
    return flat.exists(), delta.exists(), json.loads(js.read_text())


def test_delta_is_the_default_and_unpacks_on_another_node(shared, tmp_path, monkeypatch):
    ctx = context(tmp_path, DOCKERFILE)
    s1 = new_store(tmp_path, 'node1')
    key, root1, meta1 = asyncio.run(s1.build(ctx, label='t'))
    has_flat, has_delta, rec = persisted(s1, key)
    assert has_delta and not has_flat
    lay = rec['layout']
    assert lay['format'] == layers.FORMAT and lay['base'] == REF and lay['file'] == f'{key}.delta.sqfs'
    assert lay['base_sha256'] == layers.sqfs_sha256(shared / 'bases' / 'local_testbase_1.sqfs')
    assert lay['bytes'] < (shared / 'bases' / 'local_testbase_1.sqfs').stat().st_size
    assert json.loads((s1.image_dir(key) / 'persist.json').read_text())['layout'] == layers.FORMAT
    assert (shared / 'bases' / 'local_testbase_1.sqfs.sha256').exists()
    assert not (s1.image_dir(key) / '.delta-work').exists()
    no_rebuild(monkeypatch)
    s2 = new_store(tmp_path, 'node2')
    key2, root2, meta2 = asyncio.run(s2.build(ctx, label='t'))
    assert key2 == key and layers.compare(layers.scan(root1), layers.scan(root2)) == []
    assert (meta2.env, meta2.workdir, meta2.cmd) == (meta1.env, '/app', ['/bin/sh'])
    log = (s2.image_dir(key) / 'unpack.log').read_text()
    assert 'delta image on local/testbase:1' in log
    # a node without the base unpacks the shared base straight into the image (no local base copy is made)
    assert f"base from {shared / 'bases' / 'local_testbase_1.sqfs'}" in log
    assert not (s2.local_root / 'bases' / 'local_testbase_1').exists()
    assert 'layout' not in json.loads((s2.image_dir(key) / 'meta.json').read_text())
    assert json.loads((s2.image_dir(key) / 'layout.json').read_text())['format'] == layers.FORMAT
    assert not (s2.image_dir(key) / 'delta.sqfs').exists()
    # a node that has the base (it builds on it) copies its local rootfs instead
    s3 = new_store(tmp_path, 'node3')
    base_root, _ = asyncio.run(s3.ensure_base(REF))
    _, root3, _ = asyncio.run(s3.build(ctx, label='t'))
    assert f'base from {base_root}' in (s3.image_dir(key) / 'unpack.log').read_text()
    assert layers.compare(layers.scan(root1), layers.scan(root3)) == []
    assert not list((base_root.parent / '.inuse').iterdir())   # unpinned again


def test_flat_layout_switch_and_old_flat_images(shared, tmp_path, monkeypatch):
    monkeypatch.setenv(layers.LAYOUT_ENV, 'flat')
    ctx = context(tmp_path, DOCKERFILE)
    s1 = new_store(tmp_path, 'node1')
    key, root1, _ = asyncio.run(s1.build(ctx, label='t'))
    has_flat, has_delta, rec = persisted(s1, key)
    assert has_flat and not has_delta and 'layout' not in rec   # exactly what builders before #704 wrote
    monkeypatch.delenv(layers.LAYOUT_ENV)
    no_rebuild(monkeypatch)
    s2 = new_store(tmp_path, 'node2')
    _, root2, _ = asyncio.run(s2.build(ctx, label='t'))       # delta mode still reads flat images
    assert layers.compare(layers.scan(root1), layers.scan(root2)) == []
    assert not (s2.image_dir(key) / 'layout.json').exists()


def test_changed_base_rebuilds_and_replaces_the_delta(shared, tmp_path, monkeypatch):
    ctx = context(tmp_path, DOCKERFILE)
    s1 = new_store(tmp_path, 'node1')
    key, _, _ = asyncio.run(s1.build(ctx, label='t'))
    old = persisted(s1, key)[2]['layout']
    publish_base(shared, tmp_path, extra=b'a different base\n')   # the base squashfs was replaced
    s2 = new_store(tmp_path, 'node2')
    key2, root2, _ = asyncio.run(s2.build(ctx, label='t'))
    log = (s2.image_dir(key) / 'build.log').read_text()
    assert "can't be unpacked (its base local/testbase:1 changed" in log
    has_flat, has_delta, rec = persisted(s2, key)
    assert has_delta and not has_flat and rec['layout']['base_sha256'] != old['base_sha256']
    assert (root2 / 'etc/extra').read_bytes() == b'a different base\n'
    no_rebuild(monkeypatch)
    s3 = new_store(tmp_path, 'node3')
    _, root3, _ = asyncio.run(s3.build(ctx, label='t'))
    assert layers.compare(layers.scan(root2), layers.scan(root3)) == []


def test_missing_base_rebuilds_and_replaces_with_flat(shared, tmp_path, monkeypatch):
    ctx = context(tmp_path, DOCKERFILE)
    s1 = new_store(tmp_path, 'node1')
    key, _, _ = asyncio.run(s1.build(ctx, label='t'))
    (shared / 'bases' / 'local_testbase_1.sqfs').unlink()
    calls = []

    async def _build(self, ctx, dockerfile, d, log, ensure_tmux=False):   # a registry base would be pulled again
        calls.append(d)
        put(d / 'rootfs', 'app/main.py', b'rebuilt\n')
        return ImageMeta(workdir='/app')
    monkeypatch.setattr(ImageStore, '_build', _build)
    s2 = new_store(tmp_path, 'node2')
    asyncio.run(s2.build(ctx, label='t'))
    assert len(calls) == 1
    has_flat, has_delta, rec = persisted(s2, key)
    assert has_flat and not has_delta and rec['layout']['format'] == 'flat'
    assert 'not FROM a base image' in rec['layout']['reason']


def test_a_local_base_that_is_gone_fails_like_before(shared, tmp_path):
    ctx = context(tmp_path, DOCKERFILE)
    key, _, _ = asyncio.run(new_store(tmp_path, 'node1').build(ctx, label='t'))
    for f in (shared / 'bases').iterdir():
        f.unlink()
    with pytest.raises(BuildError, match='not published'):
        asyncio.run(new_store(tmp_path, 'node2').build(ctx, label='t'))


def test_failed_verification_persists_flat(shared, tmp_path, monkeypatch):
    real = layers.apply_delta

    def loses_a_file(root, delta, layout, log=None):   # an unpack that goes wrong: the verification must catch it
        real(root, delta, layout, log)
        os.unlink(Path(root) / 'app/main.py')
    monkeypatch.setattr(layers, 'apply_delta', loses_a_file)
    ctx = context(tmp_path, DOCKERFILE)
    s1 = new_store(tmp_path, 'node1')
    key, root1, _ = asyncio.run(s1.build(ctx, label='t'))
    has_flat, has_delta, rec = persisted(s1, key)
    assert has_flat and not has_delta
    assert rec['layout']['format'] == 'flat' and 'reconstruction differs' in rec['layout']['reason']
    note = json.loads((s1.image_dir(key) / 'persist.json').read_text())
    assert note['layout'] == 'flat' and note['written'] is True
    monkeypatch.undo()
    no_rebuild(monkeypatch)
    _, root2, _ = asyncio.run(new_store(tmp_path, 'node2').build(ctx, label='t'))
    assert layers.compare(layers.scan(root1), layers.scan(root2)) == []


def test_from_scratch_is_flat(shared, tmp_path):
    ctx = context(tmp_path, 'FROM scratch\nCOPY app/ /app/\n')
    s1 = new_store(tmp_path, 'node1')
    key, _, _ = asyncio.run(s1.build(ctx, label='t'))
    has_flat, has_delta, rec = persisted(s1, key)
    assert has_flat and not has_delta and 'not FROM a base image' in rec['layout']['reason']


def test_multi_stage_final_stage_from_a_stage_is_a_delta_on_the_root_base(shared, tmp_path, monkeypatch):
    ctx = context(tmp_path, f'FROM {REF} AS build\nCOPY app/main.py /opt/main.py\n'
                            f'FROM build\nCOPY app/ /app/\nWORKDIR /app\n')
    s1 = new_store(tmp_path, 'node1')
    key, root1, _ = asyncio.run(s1.build(ctx, label='t'))
    has_flat, has_delta, rec = persisted(s1, key)
    assert has_delta and rec['layout']['base'] == REF
    no_rebuild(monkeypatch)
    _, root2, _ = asyncio.run(new_store(tmp_path, 'node2').build(ctx, label='t'))
    assert layers.compare(layers.scan(root1), layers.scan(root2)) == []
    assert (root2 / 'opt/main.py').exists()


def test_owner_records_survive_the_delta(shared, tmp_path, monkeypatch):
    real = ImageStore._build

    async def _build(self, ctx, dockerfile, d, log, ensure_tmux=False):
        meta = await real(self, ctx, dockerfile, d, log, ensure_tmux)
        os.setxattr(d / 'rootfs/app/main.py', OWNER, b'1000:1000')     # as nsfake records a chown
        os.setxattr(d / 'rootfs/etc/hosts', OWNER, b'0:1000')          # on a base file: owner-only change
        return meta
    monkeypatch.setattr(ImageStore, '_build', _build)
    ctx = context(tmp_path, DOCKERFILE)
    key, _, _ = asyncio.run(new_store(tmp_path, 'node1').build(ctx, label='t'))
    assert persisted(new_store(tmp_path, 'node1'), key)[1]
    monkeypatch.setenv('HARBOR_NS_MULTIUID', '1')
    no_rebuild(monkeypatch)
    s2 = new_store(tmp_path, 'node2')
    asyncio.run(s2.build(ctx, label='t'))
    got = [tuple(x) for x in json.loads((s2.image_dir(key) / 'owners.json').read_text())]
    assert got == [('/app/main.py', 1000, 1000), ('/etc/hosts', 0, 1000)]
    # an image unpacked before owners.json existed gets it later (_ensure_owners), from the delta too
    (s2.image_dir(key) / 'owners.json').unlink()
    asyncio.run(s2.build(ctx, label='t'))
    assert [tuple(x) for x in json.loads((s2.image_dir(key) / 'owners.json').read_text())] == got


def test_local_base_without_a_source_record_is_checked_once(shared, tmp_path):
    s1 = new_store(tmp_path, 'node1')
    asyncio.run(s1.ensure_base(REF))
    bdir = s1.local_root / 'bases' / builder._safe_name(REF)
    (bdir / 'source.json').unlink()                     # unpacked by a builder from before #704
    key, _, _ = asyncio.run(s1.build(context(tmp_path, DOCKERFILE), label='t'))
    assert persisted(s1, key)[1]
    assert json.loads((bdir / 'source.json').read_text())['verified'] is True
    # a local base that differs from the shared one gives a flat image
    (bdir / 'source.json').unlink()
    os.chmod(bdir / 'rootfs/etc', 0o755)
    put(bdir / 'rootfs', 'etc/local-only', b'pulled at another time\n')
    key2, _, _ = asyncio.run(s1.build(context(tmp_path, DOCKERFILE.replace('TASK=1', 'TASK=2'), 'ctx2'), label='t2'))
    has_flat, has_delta, rec = persisted(s1, key2)
    assert has_flat and not has_delta and 'is not the tree of' in rec['layout']['reason']


def test_migrate_flat_images_to_deltas(shared, tmp_path, monkeypatch):
    real = ImageStore._build

    async def _build(self, ctx, dockerfile, d, log, ensure_tmux=False):
        meta = await real(self, ctx, dockerfile, d, log, ensure_tmux)
        os.setxattr(d / 'rootfs/app/main.py', OWNER, b'1000:1000')
        return meta
    monkeypatch.setattr(ImageStore, '_build', _build)
    monkeypatch.setenv(layers.LAYOUT_ENV, 'flat')     # images persisted before #704
    s1 = new_store(tmp_path, 'node1')
    keys = [asyncio.run(s1.build(context(tmp_path, DOCKERFILE.replace('TASK=1', f'TASK={i}'), f'c{i}'),
                                 label=f't{i}'))[0] for i in range(2)]
    monkeypatch.delenv(layers.LAYOUT_ENV)
    before = {k: persisted(s1, k) for k in keys}
    man = tmp_path / 'dry.jsonl'
    migrate_delta.main(['--shared', str(shared), '--scratch', str(tmp_path / 'mig'), '--manifest', str(man)])
    recs = [json.loads(x) for x in man.read_text().splitlines()]
    assert sorted(r['key'] for r in recs if r.get('status') == 'would-convert') == sorted(keys)
    assert {k: persisted(s1, k) for k in keys} == before                     # a dry run writes nothing
    assert not (shared / 'bases' / 'local_testbase_1.sqfs.sha256').exists()
    assert recs[-1]['summary'] and recs[-1]['bases_referenced'] == [REF]
    man = tmp_path / 'apply.jsonl'
    migrate_delta.main(['--shared', str(shared), '--scratch', str(tmp_path / 'mig'), '--manifest', str(man),
                        '--apply'])
    for k in keys:
        has_flat, has_delta, rec = persisted(s1, k)
        assert has_delta and not has_flat and rec['layout']['format'] == layers.FORMAT
        assert {x: y for x, y in rec.items() if x != 'layout'} == before[k][2]
    monkeypatch.setenv('HARBOR_NS_MULTIUID', '1')
    monkeypatch.setattr(ImageStore, '_build', real)
    no_rebuild(monkeypatch)
    s2 = new_store(tmp_path, 'node2')
    for k, i in zip(keys, range(2)):
        _, root2, _ = asyncio.run(s2.build(context(tmp_path, DOCKERFILE.replace('TASK=1', f'TASK={i}'), f'c{i}'),
                                           label=f't{i}'))
        # an unpacked tree has no xattrs on disk (flat or delta): its owner records are in owners.json
        built = {p: (*e[:layers.XATTRS], (), e[layers.LINK]) for p, e in layers.scan(s1.image_dir(k) / 'rootfs').items()}
        assert layers.compare(built, layers.scan(root2)) == []
        assert json.loads((s2.image_dir(k) / 'owners.json').read_text()) == [['/app/main.py', 1000, 1000]]
    # a second run finds nothing left to convert
    man = tmp_path / 'again.jsonl'
    migrate_delta.main(['--shared', str(shared), '--scratch', str(tmp_path / 'mig'), '--manifest', str(man)])
    assert all(r.get('status') != 'would-convert' for r in map(json.loads, man.read_text().splitlines()))


def test_image_converted_while_it_is_read_is_read_again(shared, tmp_path, monkeypatch):
    """A builder reads the json (flat), then migrate_delta converts the image before unsquashfs opens <key>.sqfs:
    the failed unpack sees the new layout and unpacks the delta instead of rebuilding."""
    monkeypatch.setenv(layers.LAYOUT_ENV, 'flat')
    ctx = context(tmp_path, DOCKERFILE)
    s1 = new_store(tmp_path, 'node1')
    key, root1, _ = asyncio.run(s1.build(ctx, label='t'))
    monkeypatch.delenv(layers.LAYOUT_ENV)
    real_run = ImageStore._run
    converted = []

    async def _run(self, argv, log, env=None, timeout=3600):
        if argv[0] == 'unsquashfs' and argv[-1].endswith(f'{key}.sqfs') and not converted:
            converted.append(migrate_delta.main(['--shared', str(shared), '--scratch', str(tmp_path / 'mig'),
                                                 '--manifest', str(tmp_path / 'm.jsonl'), '--apply']))
        return await real_run(self, argv, log, env, timeout)
    monkeypatch.setattr(ImageStore, '_run', _run)
    no_rebuild(monkeypatch)
    s2 = new_store(tmp_path, 'node2')
    _, root2, _ = asyncio.run(s2.build(ctx, label='t'))
    assert converted and persisted(s2, key)[1]
    assert layers.compare(layers.scan(root1), layers.scan(root2)) == []
    assert (s2.image_dir(key) / 'layout.json').exists()


def test_image_converted_between_unpack_and_owner_records_is_read_again(shared, tmp_path, monkeypatch):
    """A multi-uid builder unsquashes the flat image, then migrate_delta converts it (removing <key>.sqfs) before the
    squashfuse mount that reads the owner records: the unpack is redone from the delta, never left without
    owners.json."""
    from harbor_ns import owners
    real_build = ImageStore._build

    async def _build(self, ctx, dockerfile, d, log, ensure_tmux=False):
        meta = await real_build(self, ctx, dockerfile, d, log, ensure_tmux)
        os.setxattr(d / 'rootfs/app/main.py', OWNER, b'1000:1000')
        return meta
    monkeypatch.setattr(ImageStore, '_build', _build)
    monkeypatch.setenv(layers.LAYOUT_ENV, 'flat')
    ctx = context(tmp_path, DOCKERFILE)
    key, _, _ = asyncio.run(new_store(tmp_path, 'node1').build(ctx, label='t'))
    monkeypatch.delenv(layers.LAYOUT_ENV)
    monkeypatch.setenv('HARBOR_NS_MULTIUID', '1')
    real_owners = owners.owners_from_sqfs
    converted = []

    def owners_from_sqfs(sqfs, out, log=None):
        if not converted:
            converted.append(migrate_delta.main(['--shared', str(shared), '--scratch', str(tmp_path / 'mig'),
                                                 '--manifest', str(tmp_path / 'm.jsonl'), '--apply']))
        return real_owners(sqfs, out, log)
    monkeypatch.setattr(owners, 'owners_from_sqfs', owners_from_sqfs)
    no_rebuild(monkeypatch)
    s2 = new_store(tmp_path, 'node2')
    asyncio.run(s2.build(ctx, label='t'))
    assert converted and persisted(s2, key)[1] and not persisted(s2, key)[0]
    assert (s2.image_dir(key) / 'layout.json').exists()
    assert json.loads((s2.image_dir(key) / 'owners.json').read_text()) == [['/app/main.py', 1000, 1000]]
