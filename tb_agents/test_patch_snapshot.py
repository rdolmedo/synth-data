"""Patch snapshots at fixed wall times (tb_agents/patch_snapshot.py, ev2 D1): the official-time-limit cut of a longer
run. The fake environment runs commands locally under bash, so the real wrapper and git capture are exercised."""
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tb_agents import harness_agents as H
from tb_agents import patch_snapshot as PS


class LocalEnv:
    """Harbor environment stand-in: exec runs the command on this host."""

    def __init__(self):
        self.calls = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append({'command': command, 'user': user, 'timeout_sec': timeout_sec})
        proc = await asyncio.create_subprocess_shell(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise
        return SimpleNamespace(stdout=out.decode(), stderr=err.decode(), return_code=proc.returncode)


def git(repo, *args, **kw):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, **kw).stdout


def make_repo(tmp_path):
    """A task workspace: baseline root commit, then agent work of every kind pre_artifacts.sh must capture."""
    repo = tmp_path / 'app' / 'task_001'
    (repo / 'source').mkdir(parents=True)
    (repo / 'source' / 'mod.py').write_text('def f():\n    return 1\n')
    (repo / 'gone.txt').write_text('delete me\n')
    (repo / 'ignored.log').write_text('tracked although ignored\n')
    (repo / '.gitignore').write_text('*.log\nbuild/\n')
    git(repo, 'init', '-q', '-b', 'main')
    git(repo, '-c', 'user.email=a@b', '-c', 'user.name=n', 'add', '-A')
    git(repo, '-c', 'user.email=a@b', '-c', 'user.name=n', 'add', '-f', 'ignored.log')
    git(repo, '-c', 'user.email=a@b', '-c', 'user.name=n', 'commit', '-qm', 'baseline')
    # the agent's work: a commit, an unstaged edit, a staged new file, an untracked file, a deletion, binary, ignored
    (repo / 'source' / 'mod.py').write_text('def f():\n    return 2\n')
    git(repo, '-c', 'user.email=a@b', '-c', 'user.name=n', 'commit', '-qam', 'agent commit')
    (repo / 'source' / 'mod.py').write_text('def f():\n    return 3\n')
    (repo / 'staged.py').write_text('x = 1\n')
    git(repo, 'add', 'staged.py')
    (repo / 'untracked.py').write_text('y = 2\n')
    (repo / 'gone.txt').unlink()
    (repo / 'blob.bin').write_bytes(bytes(range(256)) * 4)
    (repo / 'build').mkdir()
    (repo / 'build' / 'out.o').write_bytes(b'\x7fELF')
    (repo / 'ignored.log').write_text('changed\n')
    return repo


def reference_patch(repo, tmp_path):
    """What the release's pre_artifacts.sh writes: git add -A on the real index, binary diff from the root commit."""
    copy = tmp_path / 'ref'
    shutil.copytree(repo, copy, symlinks=True)
    git(copy, 'add', '-A')
    root = git(copy, 'rev-list', '--max-parents=0', 'HEAD', text=True).split()[0]
    return git(copy, 'diff', '--cached', '--binary', root)


def tree_digest(path):
    h = hashlib.sha256()
    for p in sorted(Path(path).rglob('*')):
        h.update(str(p.relative_to(path)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def run_agent(snaps, agent_sec):
    async def main():
        snaps.start()
        try:
            await asyncio.sleep(agent_sec)
        finally:
            await snaps.finish()
    asyncio.run(main())
    return json.loads((snaps.dir / 'snapshot.json').read_text())['cuts']


def test_cut_times():
    assert PS.cut_times(None) == [] and PS.cut_times(' ') == []
    assert PS.cut_times('10800, 5400,5400') == [5400.0, 10800.0]
    with pytest.raises(ValueError):
        PS.cut_times('0')
    assert PS.cut_label(5400.0) == '5400' and PS.cut_label(0.25) == '0.25'


def test_git_snapshot_matches_pre_artifacts_and_leaves_the_repo_untouched(tmp_path):
    repo = make_repo(tmp_path)
    want = reference_patch(repo, tmp_path)
    before_git, before_status = tree_digest(repo / '.git'), git(repo, 'status', '--porcelain')
    snaps = PS.PatchSnapshots(LocalEnv(), tmp_path / 'agent', [0.1], PS.git_patch_command(str(repo), 'ROOT'))
    [rec] = run_agent(snaps, 1.0)
    assert rec['state'] == 'taken' and rec['exit_code'] == 0 and rec['agent_running'] is True
    got = (snaps.dir / 'model.0.1s.patch').read_bytes()
    assert got == want and rec['bytes'] == len(want) and rec['sha256'] == hashlib.sha256(want).hexdigest()
    for needle in (b'return 3', b'staged.py', b'untracked.py', b'deleted file mode', b'GIT binary patch', b'changed'):
        assert needle in got
    assert b'build/out.o' not in got   # ignored and untracked: not captured (as pre_artifacts.sh)
    # nothing in .git changed (index, objects, refs, config) and the agent sees the same status
    assert tree_digest(repo / '.git') == before_git
    assert git(repo, 'status', '--porcelain') == before_status


def test_git_snapshot_head_base_and_missing_index(tmp_path):
    repo = make_repo(tmp_path)
    (repo / '.git' / 'index').unlink()   # no index yet: read-tree HEAD
    snaps = PS.PatchSnapshots(LocalEnv(), tmp_path / 'agent', [0.05], PS.git_patch_command(str(repo), 'HEAD'))
    [rec] = run_agent(snaps, 0.8)
    got = (snaps.dir / 'model.0.05s.patch').read_bytes()
    assert rec['state'] == 'taken' and b'return 3' in got and b'-    return 2' in got   # vs HEAD, not the root
    assert not (repo / '.git' / 'index').exists()


def test_agent_ending_first_needs_no_snapshot(tmp_path):
    env = LocalEnv()
    snaps = PS.PatchSnapshots(env, tmp_path / 'agent', [30, 60], 'echo never')
    recs = run_agent(snaps, 0.05)
    assert [r['state'] for r in recs] == ['agent_ended_first'] * 2 and env.calls == []
    assert not list(snaps.dir.glob('*.patch')) and recs[0]['agent_ended_sec'] < 30


def test_failed_and_timed_out_commands_are_recorded_not_raised(tmp_path):
    snaps = PS.PatchSnapshots(LocalEnv(), tmp_path / 'a', [0.05], 'echo oops >&2; exit 3')
    [rec] = run_agent(snaps, 0.6)
    assert rec['state'] == 'failed' and rec['exit_code'] == 3 and 'oops' in rec['stderr_tail']
    snaps = PS.PatchSnapshots(LocalEnv(), tmp_path / 'b', [0.05], 'sleep 5', timeout_sec=0.3)
    [rec] = run_agent(snaps, 0.1)   # the agent ends while the snapshot runs: finish waits for it (bounded)
    assert rec['state'] == 'timeout' and rec['agent_running'] is True


def test_offset_counts_from_the_attempt_start(tmp_path):
    snaps = PS.PatchSnapshots(LocalEnv(), tmp_path / 'agent', [1, 3.2, 9], 'printf abc', offset_sec=3.0)
    recs = run_agent(snaps, 0.8)
    assert [r['state'] for r in recs] == ['before_start', 'taken', 'agent_ended_first']
    assert (snaps.dir / 'model.3.2s.patch').read_bytes() == b'abc' and recs[1]['started_sec'] >= 3.2


def test_two_cuts_in_one_run(tmp_path):
    snaps = PS.PatchSnapshots(LocalEnv(), tmp_path / 'agent', [0.05, 0.3], 'date +%s%N')
    recs = run_agent(snaps, 1.0)
    assert [r['state'] for r in recs] == ['taken', 'taken']
    a, b = (snaps.dir / 'model.0.05s.patch').read_bytes(), (snaps.dir / 'model.0.3s.patch').read_bytes()
    assert a != b


def test_from_env(tmp_path):
    assert PS.PatchSnapshots.from_env(None, tmp_path, {}) is None
    with pytest.raises(ValueError):
        PS.PatchSnapshots.from_env(None, tmp_path, {'PI_PATCH_SNAPSHOT_AT_SEC': '5400'})
    with pytest.raises(ValueError):
        PS.PatchSnapshots.from_env(None, None, {'PI_PATCH_SNAPSHOT_AT_SEC': '5400', 'PI_PATCH_SNAPSHOT_CMD': 'x'})
    s = PS.PatchSnapshots.from_env(None, tmp_path, {'PI_PATCH_SNAPSHOT_AT_SEC': '3000,5400',
                                                     'PI_PATCH_SNAPSHOT_CMD': 'x', 'PI_PATCH_SNAPSHOT_TIMEOUT_SEC': '90',
                                                     'PI_PATCH_SNAPSHOT_OFFSET_SEC': '12'})
    assert s.cuts == [3000.0, 5400.0] and s.timeout_sec == 90 and s.offset_sec == 12


def agent(tmp_path):
    a = H.PiCont16kCached.__new__(H.PiCont16kCached)
    a.logs_dir = tmp_path / 'agent'
    return a


def test_pi_run_takes_snapshots_and_stays_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv('PI_PATCH_SNAPSHOT_AT_SEC', raising=False)
    monkeypatch.delenv('PI_PHASE_FILE', raising=False)

    async def inner(self, *a):
        await asyncio.sleep(0.5)
    with patch.object(H.PiCached, '_run_agent', inner):
        asyncio.run(agent(tmp_path).run('task', LocalEnv(), None))
    assert not (tmp_path / 'agent' / PS.DIRNAME).exists()
    monkeypatch.setenv('PI_PATCH_SNAPSHOT_AT_SEC', '0.1,30')
    monkeypatch.setenv('PI_PATCH_SNAPSHOT_CMD', 'printf patch-bytes')
    with patch.object(H.PiCached, '_run_agent', inner):
        asyncio.run(agent(tmp_path).run('task', LocalEnv(), None))
    recs = json.loads((tmp_path / 'agent' / PS.DIRNAME / 'snapshot.json').read_text())['cuts']
    assert [r['state'] for r in recs] == ['taken', 'agent_ended_first']
    assert (tmp_path / 'agent' / PS.DIRNAME / 'model.0.1s.patch').read_bytes() == b'patch-bytes'


def test_pi_run_cancelled_by_the_time_limit_records_and_reraises(monkeypatch, tmp_path):
    monkeypatch.setenv('PI_PATCH_SNAPSHOT_AT_SEC', '0.1,30')
    monkeypatch.setenv('PI_PATCH_SNAPSHOT_CMD', 'printf x')
    monkeypatch.delenv('PI_PHASE_FILE', raising=False)

    async def inner(self, *a):
        await asyncio.sleep(60)

    async def main():
        await asyncio.wait_for(agent(tmp_path).run('task', LocalEnv(), None), timeout=0.6)   # Harbor's agent timeout
    with patch.object(H.PiCached, '_run_agent', inner), pytest.raises(asyncio.TimeoutError):
        asyncio.run(main())
    recs = json.loads((tmp_path / 'agent' / PS.DIRNAME / 'snapshot.json').read_text())['cuts']
    assert [r['state'] for r in recs] == ['taken', 'agent_ended_first']
