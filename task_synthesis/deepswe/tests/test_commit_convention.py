"""DeepSWE v1.1 conventions on synthetic tasks (user, 2026-12-04): newly materialized and newly published tasks end their
instruction with v1.1's commit line, and test.sh records the committed diff against the base, as v1.1 collects it."""
import json
import shutil
import subprocess
import tarfile
from types import SimpleNamespace

import pytest

from task_synthesis.deepswe import author, publish

BASE = 'a' * 40
SPEC = {'task_id': 'repo-feature-1', 'repo': 'o/r', 'sha': BASE, 'language': 'python', 'interface_surface': 'library',
        'env_ref': 'local/dswenv-r:abc'}
META = {'change_kind': 'new_capability', 'title': 'A feature'}


def test_commit_line_is_appended_once():
    once = author.with_commit_line('Add a thing.\n\nIt must do X.\n\n')
    assert once == f'Add a thing.\n\nIt must do X.\n\n{author.COMMIT_LINE}\n'
    assert author.with_commit_line(once) == once
    assert author.COMMIT_LINE == ('IMPORTANT: Please work on this in a new branch from main and commit everything '
                                  'when you are done.')


def test_test_sh_rejects_a_bad_base():
    with pytest.raises(ValueError):
        author.test_sh('HEAD; rm -rf /')


def test_materialized_task_asks_to_commit(tmp_path):
    ctx = tmp_path / 'ctx'
    ctx.mkdir()
    (ctx / 'instruction.md').write_text('Add a thing.\n')
    (ctx / 'plan.md').write_text('private plan\n')
    fake = SimpleNamespace(spec=SPEC, rnd=tmp_path / 'round', endpoint=SimpleNamespace(model='m'))
    task = author.Author.materialize(fake, ctx, META)
    assert (task / 'instruction.md').read_text().endswith(f'\n\n{author.COMMIT_LINE}\n')
    assert f'git diff --binary {BASE} HEAD > /logs/verifier/model.patch' in (task / 'tests' / 'test.sh').read_text()


def old_task(rounds, rd, tid):
    """A task authored before the commit line: the old instruction and test.sh."""
    task = rounds / rd / 'tasks' / tid
    (task / 'environment').mkdir(parents=True)
    (task / 'environment' / 'Dockerfile').write_text(f'FROM {SPEC["env_ref"]}\nWORKDIR /app\n')
    (task / 'instruction.md').write_text('Add a thing.\n')
    (task / 'solution').mkdir()
    (task / 'solution' / 'plan.md').write_text('private plan\n')
    (task / 'tests').mkdir()
    (task / 'tests' / 'test.sh').write_text('#!/bin/bash\ngit -C /app diff --cached > /logs/verifier/model.patch\n')
    (task / 'task.toml').write_text(author.task_toml({**SPEC, 'task_id': tid}, META))
    (task / 'deepswe.json').write_text('{}')
    work = rounds / rd / 'work' / tid
    work.mkdir(parents=True)
    (work / 'record.json').write_text(json.dumps({'task_id': tid, 'status': 'ok'}))
    return task


def test_newly_published_task_asks_to_commit(tmp_path, monkeypatch):
    rounds = tmp_path / 'rounds'
    monkeypatch.setattr(publish, 'ROUNDS', rounds)
    monkeypatch.setenv('SYNTH_ARCHIVE_STAGE', str(tmp_path))
    src = old_task(rounds, 'r1', 'repo-feature-1')
    stream = tmp_path / 'stream'
    assert publish.publish_once(stream, ['r1']) == 1
    with tarfile.open(stream / 'chunks' / '0000.tar') as tar:
        names = tar.getnames()
        instruction = tar.extractfile('tasks/repo-feature-1/instruction.md').read().decode()
        test_sh = tar.extractfile('tasks/repo-feature-1/tests/test.sh').read().decode()
    assert instruction == f'Add a thing.\n\n{author.COMMIT_LINE}\n'
    assert f'git diff --binary {BASE} HEAD > /logs/verifier/model.patch' in test_sh
    assert not any('/solution' in n or n.endswith('deepswe.json') for n in names)
    assert (src / 'instruction.md').read_text() == 'Add a thing.\n'   # the authored copy itself is left alone


@pytest.mark.skipif(not shutil.which('git'), reason='needs git')
def test_test_sh_records_committed_work(tmp_path):
    def git(*a):
        return subprocess.run(['git', *a], cwd=app, check=True, capture_output=True, text=True).stdout
    app, logs = tmp_path / 'app', tmp_path / 'logs'
    app.mkdir()
    git('init', '-q')
    (app / 'a.py').write_text('one\n')
    (app / 'b.py').write_text('one\n')
    git('add', '-A')
    git('-c', 'user.email=a@b', '-c', 'user.name=a', 'commit', '-q', '-m', 'base')
    base = git('rev-parse', 'HEAD').strip()
    git('checkout', '-q', '-b', 'feature')
    (app / 'a.py').write_text('committed\n')
    git('-c', 'user.email=a@b', '-c', 'user.name=a', 'commit', '-q', '-am', 'agent')
    (app / 'b.py').write_text('uncommitted\n')
    (app / 'new.py').write_text('untracked\n')
    script = author.test_sh(base).replace('/logs/', f'{logs}/').replace('cd /app', f'cd {app}')
    env = {'HOME': str(tmp_path), 'PATH': '/usr/bin:/bin'}
    subprocess.run(['bash', '-c', script], env=env, check=True)
    model = (logs / 'verifier' / 'model.patch').read_text()
    worktree = (logs / 'verifier' / 'worktree.patch').read_text()
    assert '+committed' in model and 'uncommitted' not in model and 'new.py' not in model
    assert all(s in worktree for s in ('+committed', '+uncommitted', 'new.py'))
    assert (logs / 'verifier' / 'reward.txt').read_text().strip() == '0'
