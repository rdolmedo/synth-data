"""ev2 D1: [protocol] patch_snapshot (tb_agents/patch_snapshot.py) is frozen with the campaign and reaches every attempt
as PI_PATCH_SNAPSHOT_*; a worker's own environment never turns it on."""
import copy
import tempfile
from pathlib import Path

import pytest

from synth import sandbox_limits
from synth.config import PROTOCOL_DEFAULTS, Campaign, build, check_protocol, load_teacher, patch_snapshot_config
from synth.worker import attempt_env

CMD = 'cd /app && git diff'


def campaign(d, protocol):
    return Campaign({'id': 'c1', 'root': str(d), 'teacher': load_teacher('nemotron35-super'),
                     'protocol': copy.deepcopy(protocol), 'harbor': sandbox_limits.new_campaign_harbor({}),
                     'train': {'task_list': ['t']}})


def item():
    return {'id': 'c1-t-a0', 'kind': 'eval', 'task': 't', 'seed': 7}


def test_record():
    assert patch_snapshot_config(None) is None and patch_snapshot_config({}) is None
    rec = patch_snapshot_config({'at_sec': [10800, 5400], 'command': CMD})
    assert rec['at_sec'] == [5400.0, 10800.0] and rec['timeout_sec'] == 600.0 and len(rec['command_sha256']) == 64
    assert patch_snapshot_config({'at_sec': '3000', 'command': CMD, 'timeout_sec': 120})['at_sec'] == [3000.0]
    assert patch_snapshot_config(rec) == rec, 'a frozen record passes through'
    for bad in ({'at_sec': [5400]}, {'command': CMD}, {'at_sec': [0], 'command': CMD}, {'at_sec': [1], 'command': CMD, 'x': 1}):
        with pytest.raises(ValueError):
            patch_snapshot_config(bad)


def test_frozen_and_passed_to_the_attempt():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'c.toml'
        path.write_text(f'id = "x"\nteacher = "nemotron35-super"\nroot = "{d}"\n[train]\nmode = "per_task"\n'
                        f'trajectories_per_task = 1\n[train.stream]\ndir = "{Path(d) / "stream"}"\n'
                        f'[protocol.patch_snapshot]\nat_sec = [5400]\ncommand = "{CMD}"\n')
        protocol = build(path)['protocol']
        assert protocol['patch_snapshot']['at_sec'] == [5400.0]
        env = attempt_env(campaign(d, protocol), item(), {'PI_PATCH_SNAPSHOT_OFFSET_SEC': '9'})
    assert (env['PI_PATCH_SNAPSHOT_AT_SEC'], env['PI_PATCH_SNAPSHOT_CMD'], env['PI_PATCH_SNAPSHOT_TIMEOUT_SEC']) == \
        ('5400.0', CMD, '600.0')
    assert 'PI_PATCH_SNAPSHOT_OFFSET_SEC' not in env


def test_off_by_default_and_never_from_the_worker_environment():
    stale = {'PI_PATCH_SNAPSHOT_AT_SEC': '1', 'PI_PATCH_SNAPSHOT_CMD': 'x'}
    protocol = check_protocol(copy.deepcopy(PROTOCOL_DEFAULTS))
    assert 'patch_snapshot' not in protocol
    with tempfile.TemporaryDirectory() as d:
        env = attempt_env(campaign(d, protocol), item(), stale)
    assert not set(stale) & set(env)
