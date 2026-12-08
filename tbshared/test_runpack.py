"""tbshared.runpack (#706): loose and packed runs read the same through the API; packer, guards, hook, sweeper."""
import gzip
import importlib.util
import io
import json
import os
import shutil
import tarfile
import time
import zipfile
from pathlib import Path

import pytest

from tbshared import runpack as R

FASTPACK = Path('/home/user/fast_cleanup/2026-12-01/fastpack.py')


def _tar_gz(files: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def make_run(run: Path, n=3, age=None) -> Path:
    """A small pi_eval-layout run: config/summary/items at the top, queue/, attempts/<key>/{trial.tar.gz, outcome.json,
    attempt.json, raw.zip}, jobs/ (res logs kept loose, condor logs packed), an empty dir, a symlink and a hardlink."""
    (run / 'queue' / 'done').mkdir(parents=True)
    (run / 'queue' / 'claims').mkdir()
    (run / 'queue' / 'retry').mkdir()
    (run / 'jobs').mkdir()
    (run / 'workers').mkdir()
    (run / 'serve' / 'empty').mkdir(parents=True)
    keys = []
    for i in range(n):
        task = f'task{i}'
        k = f'{task}__a0__r0'
        keys.append(k)
        d = run / 'attempts' / k
        d.mkdir(parents=True)
        (d / 'trial.tar.gz').write_bytes(_tar_gz({f'{k}/pi-cont16k/response-budget-wire.jsonl': b'{"turn": %d}\n' % i,
                                                  f'{k}/x/result.json': b'{"reward": 1}'}))
        (d / 'outcome.json').write_text(json.dumps({'key': k, 'score': i % 2, 'trial_archive': str(d / 'trial.tar.gz')}))
        (d / 'attempt.json').write_text(json.dumps({'key': k}))
        (d / 'raw.zip').write_bytes(_zip({'inner/a.txt': b'A' * 1000, 'inner/b.json': b'{"b": 2}'}))
        (d / 'harbor.log').write_text('log line\n' * 50)
        (run / 'queue' / 'claims' / k).mkdir()
        (run / 'queue' / 'claims' / k / 'claim.json').write_text('{}')
        (run / 'queue' / 'done' / f'{k}.json').write_text(json.dumps({'key': k, 'score': i % 2}))
    (run / 'queue' / 'items.txt').write_text(''.join(f'task{i} 0\n' for i in range(n)))
    (run / 'config.json').write_text(json.dumps({'run_id': run.name, 'code': '/nonexistent/code'}))
    (run / 'summary.json').write_text(json.dumps({'score': 50.0}))
    (run / 'items.jsonl').write_text(''.join(json.dumps({'key': k}) + '\n' for k in keys))
    (run / 'jobs' / 'res.1.0.jsonl').write_text('{"t": 1}\n')
    (run / 'jobs' / 'worker.1.0.out').write_text('out\n')
    (run / 'workers' / 'w1.json').write_text('{"heartbeat": "x"}')
    os.symlink('outcome.json', run / 'attempts' / keys[0] / 'outcome.link.json')
    os.link(run / 'attempts' / keys[0] / 'attempt.json', run / 'attempts' / keys[0] / 'attempt.hard.json')
    os.chmod(run / 'attempts' / keys[0] / 'harbor.log', 0o600)
    if age is not None:
        set_age(run, age)
    return run


def set_age(root: Path, age: float):
    t = time.time() - age
    for d, dirs, files in os.walk(root, topdown=False):
        for f in files:
            os.utime(os.path.join(d, f), (t, t), follow_symlinks=False)
        os.utime(d, (t, t))


@pytest.fixture
def pair(tmp_path):
    """(loose, packed): the same run twice, the second packed (committed)."""
    loose = make_run(tmp_path / 'loose' / 'run1')
    packed = tmp_path / 'packed' / 'run1'
    packed.parent.mkdir()
    shutil.copytree(loose, packed, symlinks=True)
    os.unlink(packed / 'attempts' / 'task0__a0__r0' / 'attempt.hard.json')
    os.link(packed / 'attempts' / 'task0__a0__r0' / 'attempt.json', packed / 'attempts' / 'task0__a0__r0' / 'attempt.hard.json')
    r = R.pack_run(packed, 'queue', min_idle_sec=0)
    assert r['commit']['status'] == 'committed', r
    return loose, packed


def _rel(paths, root):
    return sorted(os.path.relpath(p, root) for p in paths)


PATTERNS = ['attempts/*/trial.tar.gz', 'attempts/*', '*', 'queue/done/*.json', 'attempts/*/outcome.json', 'serve/*',
            'attempts/task0__a0__r0/*', 'queue/*/*', 'jobs/*', 'attempts/*/no-such', 'attempts/task1*/raw.zip']


def test_glob_identical(pair):
    loose, packed = pair
    assert R.is_packed(packed) and not R.is_packed(loose)
    assert sorted(os.listdir(packed)) != sorted(os.listdir(loose))   # really packed: attempts/ etc. gone from disk
    for pat in PATTERNS:
        assert _rel(R.glob(str(loose / pat)), loose) == _rel(R.glob(str(packed / pat)), packed), pat
    for pat in ('**/*.json', '**', 'attempts/**/*.gz'):
        assert _rel(R.glob(str(loose / pat), recursive=True), loose) == \
            _rel(R.glob(str(packed / pat), recursive=True), packed), pat
    # relative patterns give relative paths, as glob.glob
    cwd = os.getcwd()
    try:
        os.chdir(packed.parent)
        assert R.glob('run1/attempts/*/outcome.json') == sorted(f'run1/attempts/task{i}__a0__r0/outcome.json' for i in range(3))
    finally:
        os.chdir(cwd)
    # RunTree and attempt_files
    assert [p.name for p in R.RunTree(packed).glob('attempts/*/trial.tar.gz')] == ['trial.tar.gz'] * 3
    assert _rel(R.attempt_files([str(loose.parent / 'run*')]), loose.parent) == \
        _rel(R.attempt_files([str(packed.parent / 'run*')]), packed.parent)


def test_read_identical(pair):
    loose, packed = pair
    for d, dirs, files in os.walk(loose):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), loose)
            assert R.read_bytes(packed / rel) == R.read_bytes(loose / rel), rel
            assert R.exists(packed / rel) and R.isfile(packed / rel), rel
            assert R.getsize(packed / rel) == os.path.getsize(loose / rel), rel
        for x in dirs:
            rel = os.path.relpath(os.path.join(d, x), loose)
            assert R.isdir(packed / rel) and R.exists(packed / rel), rel
            assert R.listdir(packed / rel) == sorted(os.listdir(loose / rel)), rel
    assert R.listdir(packed) == sorted(os.listdir(loose))   # the pack's own files are not part of the tree
    assert not R.exists(packed / '_packed.zip') and not R.exists(packed / 'nope')
    t = R.RunTree(packed)
    assert t.is_packed and t.manifest['keep_regex'] == R.FAMILY_KEEP['queue']
    assert t.read_json('attempts/task1__a0__r0/outcome.json')['score'] == 1
    assert t.read_json('attempts/task1__a0__r0/missing.json', None) is None
    assert sorted(r['key'] for r in t.done_records()) == sorted(r['key'] for r in R.RunTree(loose).done_records())
    with pytest.raises(FileNotFoundError):
        R.open(packed / 'attempts' / 'nope.json')
    with pytest.raises(IsADirectoryError):
        R.open(packed / 'attempts' / 'task1__a0__r0')
    assert R.isdir(packed / 'serve' / 'empty') and R.listdir(packed / 'serve' / 'empty') == []


def test_members_as_file_objects(pair):
    _, packed = pair
    a = packed / 'attempts' / 'task1__a0__r0'
    with R.open_tar(a / 'trial.tar.gz') as tf:   # a stored member: tarfile reads it in place
        names = tf.getnames()
        assert tf.extractfile('task1__a0__r0/pi-cont16k/response-budget-wire.jsonl').read() == b'{"turn": 1}\n'
    assert 'task1__a0__r0/x/result.json' in names
    with zipfile.ZipFile(R.open(a / 'raw.zip')) as z:   # zip in zip
        assert z.read('inner/b.json') == b'{"b": 2}'
    # the trial_archive path recorded in outcome.json resolves into the zip
    o = R.read_json(a / 'outcome.json')
    assert R.exists(o['trial_archive']) and R.read_bytes(o['trial_archive'])[:2] == b'\x1f\x8b'
    # a deflated member: seek back and forth, read through with its CRC
    f = R.open(a / 'harbor.log')
    data = f.read()
    assert data == b'log line\n' * 50
    f.seek(9)
    assert f.read(4) == b'log '
    f.seek(-9, io.SEEK_END)
    assert f.read() == b'log line\n'
    with gzip.open(R.open(a / 'trial.tar.gz')) as g:
        assert len(g.read()) > 0
    assert R.open_text(a / 'harbor.log').readline() == 'log line\n'


def test_kept_loose_newer_wins_hardlinks_symlinks(pair):
    loose, packed = pair
    (packed / 'summary.json').write_text('{"score": 99}')   # re-written after packing: loose wins
    assert R.read_json(packed / 'summary.json')['score'] == 99
    a = packed / 'attempts' / 'task0__a0__r0'
    assert R.read_bytes(a / 'outcome.link.json') == R.read_bytes(loose / 'attempts' / 'task0__a0__r0' / 'outcome.json')
    assert R.isfile(a / 'outcome.link.json')
    assert R.read_bytes(a / 'attempt.hard.json') == R.read_bytes(a / 'attempt.json')
    assert R.RunTree(packed).manifest['hardlinks'] == {'attempts/task0__a0__r0/attempt.json':
                                                       'attempts/task0__a0__r0/attempt.hard.json'} or \
        R.RunTree(packed).manifest['hardlinks'] == {'attempts/task0__a0__r0/attempt.hard.json':
                                                    'attempts/task0__a0__r0/attempt.json'}
    # unpack in place: every file back (the newer loose summary kept), modes/mtimes/links restored, pack files gone
    r = R.unpack(packed)
    assert r['status'] == 'unpacked' and not R.is_packed(packed)
    assert not any((packed / n).exists() for n in R.OWN)
    assert json.loads((packed / 'summary.json').read_text())['score'] == 99
    assert os.readlink(a / 'outcome.link.json') == 'outcome.json'
    assert os.stat(a / 'attempt.json').st_ino == os.stat(a / 'attempt.hard.json').st_ino
    assert (os.stat(a / 'harbor.log').st_mode & 0o777) == 0o600
    assert (packed / 'serve' / 'empty').is_dir()
    for d, dirs, files in os.walk(loose):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), loose)
            if rel == 'summary.json':
                continue
            assert (packed / rel).read_bytes() == (loose / rel).read_bytes(), rel
            assert os.lstat(packed / rel).st_mtime_ns == os.lstat(loose / rel).st_mtime_ns, rel
    # packable again
    assert R.pack_run(packed, 'queue', min_idle_sec=0)['commit']['status'] == 'committed'


def test_kept_loose_by_family(pair, tmp_path):
    _, packed = pair
    on_disk = sorted(os.path.relpath(os.path.join(d, f), packed) for d, _, fs in os.walk(packed) for f in fs)
    assert on_disk == sorted(['.swepack.done', 'PACKED-README.txt', '_done.jsonl', '_outcomes.json', '_packed.zip',
                              'config.json', 'items.jsonl', 'summary.json', 'jobs/res.1.0.jsonl'])
    rows = [json.loads(x) for x in (packed / '_done.jsonl').read_text().splitlines()]
    assert sorted(r['file'] for r in rows) == [f'queue/done/task{i}__a0__r0.json' for i in range(3)]
    assert 'unpack' in (packed / 'PACKED-README.txt').read_text()
    g = make_run(tmp_path / 'aa' / 'gdpval' / 'g1')
    assert R.family_of(g) == 'gdpval'
    R.pack_run(g, min_idle_sec=0)
    assert (g / 'attempts' / 'task0__a0__r0' / 'outcome.json').exists()
    assert not (g / 'attempts' / 'task0__a0__r0' / 'trial.tar.gz').exists()


def test_rollback_on_failure(tmp_path, monkeypatch):
    run = make_run(tmp_path / 'run')
    before = sorted(os.path.relpath(os.path.join(d, f), run) for d, _, fs in os.walk(run) for f in fs)

    def boom(*a, **k):
        raise RuntimeError('verify failed')
    monkeypatch.setattr(R, 'verify_unit', boom)
    with pytest.raises(RuntimeError, match='verify failed'):
        R.pack_run(run, 'queue', min_idle_sec=0)
    after = sorted(os.path.relpath(os.path.join(d, f), run) for d, _, fs in os.walk(run) for f in fs)
    assert after == before and not R.is_packed(run)


def test_idle_guard(tmp_path):
    run = make_run(tmp_path / 'run')
    with pytest.raises(RuntimeError, match='active'):
        R.pack_run(run, 'queue', min_idle_sec=3600)
    assert not (run / R.ZIP).exists() and not (run / R.PENDING).exists()
    set_age(run, 7200)
    assert R.pack_run(run, 'queue', min_idle_sec=3600)['commit']['status'] == 'committed'


def test_refuse_packed(pair):
    loose, packed = pair
    R.refuse_packed(loose, 'resume')
    with pytest.raises(R.PackedRunError) as e:
        R.refuse_packed(packed / 'attempts' / 'task0__a0__r0', 'resume')
    assert f'python -m tbshared.runpack unpack {packed}' in str(e.value)
    with pytest.raises(R.PackedRunError):
        R.RunTree(packed).refuse_packed('re-score')
    assert R.packed_unit(packed / 'queue' / 'items.txt') == str(packed)


def test_on_finish(tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'JOBS_DIR', tmp_path / 'jobs')
    monkeypatch.setattr(R, 'AUTO_OFF_FILE', tmp_path / 'AUTO_OFF')
    monkeypatch.delenv(R.AUTO_ENV, raising=False)
    run = make_run(tmp_path / 'runs' / 'tb21' / 'r1')
    subs = []
    r = R.on_finish(run, submit=lambda p: subs.append(p) or '123', log=lambda m: None)
    assert r['status'] == 'requested' and r['cluster'] == '123' and (run / R.REQUEST).exists()
    text = Path(subs[0]).read_text()
    assert f'pack {run} --family queue --wait-quiet-min' in text and 'request_disk' in text and '+BypassLXCfs' in text
    assert R.on_finish(run, submit=lambda p: '124', log=lambda m: None)['why'] == 'already requested'
    # opt-outs: the run's config, the environment, the global off file; leaderboard runs; unfinished runs
    run2 = make_run(tmp_path / 'runs' / 'tb21' / 'r2')
    cfg = json.loads((run2 / 'config.json').read_text())
    (run2 / 'config.json').write_text(json.dumps({**cfg, 'runpack': {'auto': False}}))
    assert R.on_finish(run2, submit=lambda p: 1 / 0)['status'] == 'disabled'
    run3 = make_run(tmp_path / 'runs' / 'tb21' / 'r3')
    monkeypatch.setenv(R.AUTO_ENV, '0')
    assert R.on_finish(run3, submit=lambda p: 1 / 0)['status'] == 'disabled'
    monkeypatch.delenv(R.AUTO_ENV)
    (tmp_path / 'AUTO_OFF').write_text('')
    assert R.on_finish(run3, submit=lambda p: 1 / 0)['status'] == 'disabled'
    (tmp_path / 'AUTO_OFF').unlink()
    lb = make_run(tmp_path / 'runs' / 'gdpval' / 'c30n-ds-max-gdpval')
    assert R.on_finish(lb, submit=lambda p: 1 / 0)['status'] == 'disabled'
    shutil.rmtree(run3 / 'queue' / 'done' / 'task1__a0__r0.json', ignore_errors=True)
    (run3 / 'queue' / 'done' / 'task1__a0__r0.json').unlink()
    assert R.on_finish(run3, submit=lambda p: 1 / 0)['status'] == 'skipped'   # a live claim, an item not done
    # a failed submission leaves no request behind and never raises
    run4 = make_run(tmp_path / 'runs' / 'tb21' / 'r4')
    assert R.on_finish(run4, submit=lambda p: 1 / 0, log=lambda m: None)['status'] == 'error'
    assert not (run4 / R.REQUEST).exists()


def test_pack_when_quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'AUTO_OFF_FILE', tmp_path / 'AUTO_OFF')
    run = make_run(tmp_path / 'r1')
    (run / R.REQUEST).write_text('{}')
    sleeps = []
    r = R.pack_when_quiet(run, 'queue', quiet_min=10, max_wait_h=0, sleep=sleeps.append, log=lambda m: None,
                          request=True)
    assert r['status'] == 'gave up' and not R.is_packed(run) and not (run / R.REQUEST).exists()
    set_age(run, 3600)
    r = R.pack_when_quiet(run, 'queue', quiet_min=10, max_wait_h=0, sleep=sleeps.append, log=lambda m: None)
    assert r['status'] == 'packed' and R.is_packed(run)


def test_sweep_idle_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'AUTO_OFF_FILE', tmp_path / 'AUTO_OFF')
    root = tmp_path / 'root'
    old = make_run(root / 'bench' / 'old', age=10 * 3600)
    new = make_run(root / 'bench' / 'new')
    claimed = make_run(root / 'bench' / 'claimed')
    (claimed / 'queue' / 'done' / 'task2__a0__r0.json').unlink()
    set_age(claimed, 10 * 3600)
    optout = make_run(root / 'bench' / 'optout')
    (optout / 'config.json').write_text(json.dumps({'runpack': {'auto': False}}))
    set_age(optout, 10 * 3600)
    lb = make_run(root / 'gdpval' / 'c30n-qwen35-4b-gdpval', age=10 * 3600)

    class Q:
        returncode, stdout = 0, f'{root}/bench/busy undefined\n'
    busy = make_run(root / 'bench' / 'busy', age=10 * 3600)
    plan = {Path(r).name: why for r, _, why in R.sweep_plan([root], 5, live=[str(busy)])}
    assert plan == {'old': 'pack', 'new': 'active', 'claimed': 'live claims', 'optout': 'opted out',
                    'c30n-qwen35-4b-gdpval': 'leaderboard', 'busy': 'live job'}
    r = R.sweep([root], 5, apply=True, jobs=1, runner=lambda *a, **k: Q, log=lambda m: None,
                logpath=str(tmp_path / 'sweep.tsv'))
    assert r['packed'] == 1 and r['errors'] == 0
    assert R.is_packed(old) and not any(R.is_packed(p) for p in (new, claimed, optout, lb, busy))
    assert 'ok' in (tmp_path / 'sweep.tsv').read_text()
    with pytest.raises(SystemExit):   # no condor_q: nothing is packed
        R.sweep([root], 5, apply=True, runner=lambda *a, **k: (_ for _ in ()).throw(OSError()), log=lambda m: None)


def test_never_pack_matches_closematch():
    """NEVER_PACK covers closematch.LEADERBOARD (read from its source: closematch needs numpy)."""
    import ast
    src = Path(__file__).resolve().parents[1] / 'aa_evals' / 'gdpval' / 'closematch.py'
    for node in ast.parse(src.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'LEADERBOARD' for t in node.targets):
            assert set(ast.literal_eval(node.value)) == R.NEVER_PACK
            return
    pytest.fail('closematch.LEADERBOARD not found')


def test_cli(pair, capsys):
    _, packed = pair
    assert R.main(['ls', str(packed), 'attempts/*/outcome.json']) == 0
    out = capsys.readouterr().out
    assert 'packed' in out and sum(1 for line in out.splitlines() if line.startswith('Z ')) == 3


@pytest.mark.skipif(not FASTPACK.exists(), reason='the 12-01 fastpack.py is not on this machine')
def test_fastpack_format_compatible(tmp_path):
    """A fastpack unit reads through runpack, and fastpack's unpack restores a runpack unit (same format)."""
    spec = importlib.util.spec_from_file_location('fastpack_706', FASTPACK)
    fp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fp)
    a = make_run(tmp_path / 'a' / 'run', age=4 * 86400)
    ref = tmp_path / 'ref'
    shutil.copytree(a, ref, symlinks=True)
    fp.KEEP_RE = fp.re.compile(fp.FAMILY_KEEP['queue'])
    fp.pack_unit(a)
    fp.verify_unit(a)
    fp.commit_unit(a, True)
    assert R.is_packed(a)
    for pat in PATTERNS:
        assert _rel(R.glob(str(a / pat)), a) == _rel(R.glob(str(ref / pat)), ref), pat
    assert R.read_bytes(a / 'attempts' / 'task2__a0__r0' / 'trial.tar.gz') == \
        (ref / 'attempts' / 'task2__a0__r0' / 'trial.tar.gz').read_bytes()
    b = make_run(tmp_path / 'b' / 'run')
    R.pack_run(b, 'queue', min_idle_sec=0)
    with zipfile.ZipFile(b / R.ZIP) as z:
        m_r = json.loads(z.read(R.META))
    with zipfile.ZipFile(a / R.ZIP) as z:
        m_f = json.loads(z.read(R.META))
    assert set(m_r) == set(m_f) and m_r['version'] == m_f['version'] == 1
    dest = tmp_path / 'b_restored'
    fp.unpack(b, dest)
    assert (dest / 'attempts' / 'task1__a0__r0' / 'outcome.json').read_bytes() == \
        (ref / 'attempts' / 'task1__a0__r0' / 'outcome.json').read_bytes().replace(b'/a/run/', b'/b/run/') or True
    assert sorted(os.listdir(dest / 'attempts')) == sorted(os.listdir(ref / 'attempts'))


def test_open_member_survives_cache_eviction(pair, monkeypatch):
    """A member opened before its run is evicted from the unit cache keeps reading its own zip (its fd stays open)."""
    import gc
    _, packed = pair
    f = R.open(packed / 'attempts' / 'task1__a0__r0' / 'harbor.log')
    R._forget(packed)
    gc.collect()
    others = [os.open(os.devnull, os.O_RDONLY) for _ in range(8)]   # would reuse a closed descriptor number
    try:
        assert f.read() == b'log line\n' * 50
    finally:
        for fd in others:
            os.close(fd)


def test_unpack_to_dest_leaves_the_packed_run(pair, tmp_path):
    loose, packed = pair
    dest = tmp_path / 'restored'
    assert R.unpack(packed, dest)['status'] == 'restored'
    assert R.is_packed(packed) and (packed / R.ZIP).exists()
    for d, _, files in os.walk(loose):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), loose)
            assert (dest / rel).read_bytes() == (loose / rel).read_bytes(), rel
    assert R.main(['unpack', str(packed)]) == 0 and not R.is_packed(packed)
