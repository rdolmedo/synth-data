"""NsTaskServiceEnvironment: runs a task's service_start.sh after staging; no script = NsTaskInputsEnvironment."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from aa_evals.common.pi_eval import task_service_env as T


def make(tmp_path, script=None, rc=0, session='trial'):
    task = tmp_path / 'task'
    (task / 'environment').mkdir(parents=True)
    if script is not None:
        (task / T.SCRIPT).write_text(script)
    env = object.__new__(T.NsTaskServiceEnvironment)
    env.environment_dir = str(task / 'environment')
    env.session_id = session
    env.calls = []

    async def fake_exec(command, timeout_sec=None, **kw):
        env.calls.append(command)
        return SimpleNamespace(return_code=rc, stdout='out', stderr='err')
    env.exec = fake_exec
    return env


@pytest.fixture(autouse=True)
def no_staging(monkeypatch):
    async def staged(self, force_build):
        self.staged = True
    monkeypatch.setattr(T.NsTaskInputsEnvironment, 'start', staged)


def test_runs_script_after_staging(tmp_path):
    env = make(tmp_path, 'echo up\n')
    asyncio.run(env.start(False))
    assert env.staged and env.calls == ['echo up\n']


def test_no_script_is_plain_inputs_env(tmp_path):
    env = make(tmp_path)
    asyncio.run(env.start(False))
    assert env.staged and env.calls == []


def test_verifier_session_skips(tmp_path):
    env = make(tmp_path, 'echo up\n', session='x__verifier__y')
    asyncio.run(env.start(False))
    assert env.calls == []


def test_failure_raises(tmp_path):
    env = make(tmp_path, 'exit 3\n', rc=3)
    with pytest.raises(RuntimeError, match='service_start.sh: rc 3'):
        asyncio.run(env.start(False))
