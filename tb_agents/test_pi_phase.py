"""Attempt phase marker ($PI_PHASE_FILE): the Pi agent writes 'agent' while its loop runs and 'verifier' once it has
ended (done, error, cancellation by the env clock / tail cut), so a reader can tell an attempt that may still call
the model from one in its verifier (no GPU)."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tb_agents import harness_agents as H


def phase(p):
    return json.loads(Path(p).read_text())['phase']


def test_write_phase_without_path_is_a_no_op(monkeypatch, tmp_path):
    monkeypatch.delenv('PI_PHASE_FILE', raising=False)
    H.write_phase('agent')   # nothing to write, never raises
    assert list(tmp_path.iterdir()) == []


def test_write_phase_atomic_and_best_effort(monkeypatch, tmp_path):
    f = tmp_path / 'phase.json'
    monkeypatch.setenv('PI_PHASE_FILE', str(f))
    H.write_phase('agent')
    assert phase(f) == 'agent' and [p.name for p in tmp_path.iterdir()] == ['phase.json']
    monkeypatch.setenv('PI_PHASE_FILE', str(tmp_path / 'missing-dir' / 'phase.json'))
    H.write_phase('agent')   # an unwritable marker never fails the attempt


def agent():
    return H.PiCont16kCached.__new__(H.PiCont16kCached)


def test_run_marks_agent_then_verifier(monkeypatch, tmp_path):
    f = tmp_path / 'phase.json'
    monkeypatch.setenv('PI_PHASE_FILE', str(f))
    seen = []

    async def inner(self, *a):
        seen.append(phase(f))
    with patch.object(H.PiCached, '_run_agent', inner):
        asyncio.run(agent().run('task', None, None))
    assert seen == ['agent'] and phase(f) == 'verifier'


@pytest.mark.parametrize('how', ['error', 'cancel'])
def test_run_marks_verifier_when_the_agent_loop_ends_abnormally(monkeypatch, tmp_path, how):
    f = tmp_path / 'phase.json'
    monkeypatch.setenv('PI_PHASE_FILE', str(f))

    async def inner(self, *a):
        if how == 'error':
            raise RuntimeError('pi crashed')
        await asyncio.sleep(60)

    async def go():
        t = asyncio.create_task(agent().run('task', None, None))
        await asyncio.sleep(0.1)
        if how == 'cancel':   # still in its loop until cancelled (the error case has already ended)
            assert phase(f) == 'agent'
            t.cancel()
        with pytest.raises((RuntimeError, asyncio.CancelledError)):
            await t
    with patch.object(H.PiCached, '_run_agent', inner):
        asyncio.run(go())
    assert phase(f) == 'verifier'


def test_envclock_tail_cut_marks_verifier(monkeypatch, tmp_path):
    """the env clock agent stops its inner run on a tail cut; the marker says verifier even with the inner run replaced"""
    from harbor.trial.errors import AgentTimeoutError
    f = tmp_path / 'phase.json'; cut = tmp_path / 'cut.json'
    monkeypatch.setenv('PI_PHASE_FILE', str(f)); monkeypatch.setenv('PI_TAIL_CUT_FILE', str(cut))
    monkeypatch.setenv('PI_MODEL_CLOCK_URL', 'http://unused')
    (tmp_path / 'environment').mkdir()
    (tmp_path / 'task.toml').write_text('version = "1.0"\n[agent]\ntimeout_sec = 600\n')
    a = H.PiCont16kEnvClock.__new__(H.PiCont16kEnvClock); a.logs_dir = tmp_path / 'logs'

    async def model_sec(url):
        return {'model_sec': 0.0, 'in_flight': 0, 'requests': 1}
    a._model_sec = model_sec

    async def inner(self, *args, **kw):
        cut.write_text('{}'); await asyncio.sleep(60)
    with patch.object(H.PiCont16kCached, 'run', inner):
        t0 = time.monotonic()
        with pytest.raises(AgentTimeoutError):
            asyncio.run(a.run('task', SimpleNamespace(environment_dir=tmp_path / 'environment'), None))
    assert time.monotonic() - t0 < 30 and phase(f) == 'verifier'


def test_write_phase_never_raises_and_leaves_no_temp(monkeypatch, tmp_path):
    """it runs in run()'s finally: no error of its own may replace the agent's exception, and no temp file is left"""
    d = tmp_path / 'ro'; d.mkdir(); (d / 'phase.json').mkdir()   # replace onto a directory fails after the temp write
    monkeypatch.setenv('PI_PHASE_FILE', str(d / 'phase.json'))
    H.write_phase('verifier')
    assert [p.name for p in d.iterdir()] == ['phase.json']
    with patch.object(H.json, 'dumps', side_effect=ValueError('x')):   # a non-OSError failure is swallowed too
        H.write_phase('verifier')
