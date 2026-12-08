"""ev2 two-arm evals in synth campaigns (synth/branch.py): arm F records, arm C replays arm F's branched attempts and
takes arm F's outcome for the rest."""
import io
import json
from pathlib import Path
import tarfile

import pytest

from synth import branch as B
from synth import controller as controller_module
from synth.common import atomic
from synth.config import ADMISSION_DEFAULTS, PROTOCOL_DEFAULTS, Campaign, compaction_config, load_teacher
from synth.worker import attempt_env
from tb_agents import pi_branch

TASKS = ['t0', 't1', 't2']


def frozen(root, cid, branch, compaction=False):
    config = {'id': cid, 'root': str(root), 'teacher': load_teacher('deepseek-v41-flash-1017'),
              'protocol': {**PROTOCOL_DEFAULTS, 'compaction': compaction},
              'admission': {**ADMISSION_DEFAULTS, 'period_seconds': 0},
              'train': {'enabled': False}, 'eval': {'task_list': list(TASKS), 'attempts_per_task': 2},
              'smoke': {'attempts': []}, 'serving': {'jobs': 1, 'gpus_per_job': 1},
              'workers': {'count': 1, 'slots': 12}, 'harbor': {}, 'branch': branch}
    campaign = Campaign(config)
    campaign.ops.mkdir(parents=True)
    atomic(campaign.frozen_path, config)
    return campaign


def controller(campaign):
    c = controller_module.Controller(campaign)
    c.s['stage'] = 'running'
    return c


@pytest.fixture
def arms(tmp_path):
    f = frozen(tmp_path, 'armf', {'record': True, 'replay_from': None, 'pace': 1.0, 'pace_cap': 600.0})
    built = {'protocol': f.config['protocol'], 'teacher': f.config['teacher'], 'eval': f.config['eval']}
    branch = B.config({'replay_from': str(f.root), 'pace': 0.5}, built)
    c = frozen(tmp_path, 'armc', branch, compaction=compaction_config(True, 131072))
    return f, c


def test_config_checks_arm_c_against_arm_f(tmp_path, arms):
    f, c = arms
    assert c.config['branch'] == {'record': False, 'replay_from': str(f.root), 'pace': 0.5, 'pace_cap': 600.0,
                                  'exact': True, 'source_id': 'armf'}
    built = {'protocol': f.config['protocol'], 'teacher': f.config['teacher'], 'eval': f.config['eval'],
             'harbor': f.config['harbor']}
    assert B.config({'replay_from': str(f.root), 'exact': False}, built)['exact'] is False
    watchdog = lambda source: {'stack': 'x', 'hung_watchdog': {'idle_sec': 600.0, 'source': source}}   # noqa: E731
    assert B.sandbox(watchdog('a')) == B.sandbox(watchdog('b')) != B.sandbox({'hung_watchdog': {'idle_sec': 900.0}})
    with pytest.raises(ValueError, match=r"\[harbor\] differs from arm F in \['offline_no_proxy'\]"):
        B.config({'replay_from': str(f.root)}, {**built, 'harbor': {**built['harbor'], 'offline_no_proxy': True}})
    with pytest.raises(ValueError, match='exactly one'):
        B.config({'record': True, 'replay_from': str(f.root)}, built)
    # an explicit, recorded exception: listed keys only, a reason each, arm C only
    bypass = {**built, 'harbor': {**built['harbor'], 'offline_bypass': False}}
    why = {'offline_bypass': ' arm F predates #730; false keeps its proxy env '}
    eq = B.config({'replay_from': str(f.root), 'harbor_equivalent': why}, bypass)
    assert eq['harbor_equivalent'] == {'offline_bypass': 'arm F predates #730; false keeps its proxy env'}
    assert 'harbor_equivalent' not in B.config({'replay_from': str(f.root)}, built)   # frozen only when given
    with pytest.raises(ValueError, match=r"\[harbor\] differs from arm F in \['offline_bypass'\]"):
        B.config({'replay_from': str(f.root)}, bypass)   # refused without the entry
    with pytest.raises(ValueError, match=r"\['offline_bypass'\] do not differ"):
        B.config({'replay_from': str(f.root), 'harbor_equivalent': why}, built)   # a stale entry
    with pytest.raises(ValueError, match=r"\[harbor\] differs from arm F in \['offline_no_proxy'\]"):
        B.config({'replay_from': str(f.root), 'harbor_equivalent': why},
                 {**bypass, 'harbor': {**bypass['harbor'], 'offline_no_proxy': True}})
    with pytest.raises(ValueError, match='a reason for each key'):
        B.config({'replay_from': str(f.root), 'harbor_equivalent': {'offline_bypass': ' '}}, bypass)
    for bad in ('', 'offline_bypass', ['offline_bypass'], {'offline_bypass': True}):   # falsy non-tables too
        with pytest.raises(ValueError, match='a reason for each key'):
            B.config({'replay_from': str(f.root), 'harbor_equivalent': bad}, bypass)
    with pytest.raises(ValueError, match='only for arm C'):
        B.config({'record': True, 'harbor_equivalent': why}, built)
    with pytest.raises(ValueError, match='keys'):
        B.config({'recrd': True}, built)
    with pytest.raises(ValueError, match='protocol differs'):
        B.config({'replay_from': str(f.root)}, {**built, 'protocol': {**built['protocol'], 'context_tokens': 65536}})
    with pytest.raises(ValueError, match='tasks arm F does not'):
        B.config({'replay_from': str(f.root)}, {**built, 'eval': {'task_list': ['other']}})
    with pytest.raises(ValueError, match='does not record'):
        B.config({'replay_from': str(c.root)}, built)
    with pytest.raises(ValueError, match='finish notice'):
        B.config({'record': True}, {**built, 'protocol': {**built['protocol'], 'finish_notice': None}})


def finish(c, uid, reward, branched=None, replay=None, infra=False):
    """A worker's result for item uid (and its guard's record or replay summary)."""
    item = c.s['items'][uid]
    raw = c.raw(item)
    trial = raw / 'harbor' / f'{item["task"]}__x'
    (trial / 'pi-cont16k').mkdir(parents=True, exist_ok=True)
    atomic(raw / 'worker-result.json', {'finished_at': 1.0, 'host': 'n1', **({'infrastructure_failure': 'X'} if infra else {})})
    atomic(trial / 'result.json', {'verifier_result': {'rewards': {'reward': reward}}, 'agent_result': {}})
    if branched is not None:
        rec = pi_branch.Recorder(item['branch_record'])
        rec.exchange({'messages': [{'role': 'user', 'content': 'x'}]}, 200, b'data: 1\n\n', 0.1, True,
                     'text/event-stream', usage={'prompt_tokens': 10, 'completion_tokens': 5})
        if branched:
            rec.branch('warn', [{'role': 'user', 'content': 'x'}], prompt_tokens=91100, remaining=39972)
            rec.exchange({'messages': []}, 200, b'', 0.1, True, 'text/event-stream',
                         usage={'prompt_tokens': 91100, 'completion_tokens': 7})
    if replay is not None:
        atomic(trial / 'pi-cont16k' / 'branch-replay.json', replay)


def test_arm_f_records_and_writes_outcomes(arms):
    f, _ = arms
    c = controller(f)
    backend = {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'}
    u0 = c.assign('eval', 't0', 0, 0, backend)
    u1 = c.assign('eval', 't1', 0, 0, backend)
    assert c.s['items'][u0]['branch_record'] == str(B.record_dir(f.root, 'eval', 't0', 0))
    env = attempt_env(f, {**c.s['items'][u0]}, {'PI_BRANCH_REPLAY': 'stale'})
    assert env['PI_BRANCH_RECORD'] == c.s['items'][u0]['branch_record'] and 'PI_BRANCH_REPLAY' not in env
    finish(c, u0, 1.0, branched=True)
    finish(c, u1, 0.0, branched=False)
    c.harvest()
    o0 = json.loads((B.record_dir(f.root, 'eval', 't0', 0) / 'outcome.json').read_text())
    o1 = json.loads((B.record_dir(f.root, 'eval', 't1', 0) / 'outcome.json').read_text())
    assert o0['branched'] and o0['uid'] == u0 and o0['reward'] == 1.0 and o0['prefix_completion_tokens'] == 5
    assert o0['suffix_completion_tokens'] == 7
    assert not o1['branched'] and o1['reward'] == 0.0
    assert c.s['items'][u0]['branch']['branched']


def test_infrastructure_failure_writes_no_outcome(arms):
    f, _ = arms
    c = controller(f)
    u = c.assign('eval', 't0', 0, 0, {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'})
    finish(c, u, None, branched=True, infra=True)
    c.harvest()
    assert not (B.record_dir(f.root, 'eval', 't0', 0) / 'outcome.json').exists()


def outcome(f, task, attempt, branched, reward, uid=None):
    """Arm F's outcome for a slot; a branched one has a sound record behind it, as write_outcome guarantees."""
    d = B.record_dir(f.root, 'eval', task, attempt)
    if branched and not (d / 'record.json').exists():
        rec = pi_branch.Recorder(d)
        rec.exchange({'messages': [{'role': 'user', 'content': 'x'}]}, 200, b'data: 1\n\n', 0.1, True,
                     'text/event-stream', usage={'prompt_tokens': 10, 'completion_tokens': 5})
        rec.branch('warn', [{'role': 'user', 'content': 'x'}], prompt_tokens=91100, remaining=39972)
    d.mkdir(parents=True, exist_ok=True)
    atomic(d / 'outcome.json', {'uid': uid or f'f-{task}-{attempt}', 'task': task, 'attempt': attempt, 'retry': 0,
                                'reward': reward, 'branched': branched, 'record': True})


def test_arm_c_waits_runs_branched_and_shares_the_rest(arms):
    f, cc = arms
    c = controller(cc)
    assert list(c.eval_candidates()) == [] and c.remaining_work()[0] == 6, 'arm F not final: nothing to start'
    outcome(f, 't0', 0, True, 0.0)
    outcome(f, 't1', 0, False, 1.0)
    outcome(f, 't2', 0, False, None)   # e.g. a verifier timeout in arm F: final, unscored, in both arms
    c.upstream.refresh(force=True)
    assert list(c.eval_candidates()) == [('t0', 0, 0)]
    assert c.remaining_work()[0] == 1 + 3
    resolved = c.resolved_eval()
    assert set(resolved) == {('t1', 0)} and resolved['t1', 0]['shared_from'] == 'armf'
    u = c.assign('eval', 't0', 0, 0, {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'})
    item = c.s['items'][u]
    assert item['branch_replay'] == str(B.record_dir(f.root, 'eval', 't0', 0)) and item['branch_pace'] == 0.5
    assert 'branch_record' not in item
    env = attempt_env(cc, item, {})
    assert env['PI_BRANCH_REPLAY'] == item['branch_replay'] and env['PI_BRANCH_PACE'] == '0.5'
    assert item['branch_exact'] is True and env['PI_BRANCH_EXACT'] == '1'
    assert env['PI_CONTEXT_POLICY'] == 'compact_capped'
    # the tail rule never closes arm C while arm F still runs
    c.s['tail_idle_since'] = 1.0
    c.tail_check({'b0': {'limit': 10, 'active': 0}})
    assert not c.s.get('tail_closed') and 'tail_idle_since' not in c.s
    finish(c, u, 1.0, replay={'state': 'branched', 'served': 30, 'replayable_exchanges': 30, 'live_requests': 9,
                              'live_prompt_tokens': 900000, 'live_completion_tokens': 40000})
    c.harvest()
    assert c.s['items'][u]['branch']['state'] == 'branched' and c.s['items'][u]['branch']['live_requests'] == 9


def test_unreadable_arm_f_record_flags_the_slot_and_arm_c_completes(arms, monkeypatch):
    """12-04 (ev2-lab): a Lustre EIO left a 0-byte branch.json, write_outcome failed silently and arm C waited for
    that slot until it was cancelled. Now an unreadable record or outcome flags the slot invalid and arm C closes."""
    f, cc = arms
    cf = controller(f)
    backend = {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'}
    u0 = cf.assign('eval', 't0', 0, 0, backend)
    u1 = cf.assign('eval', 't1', 0, 0, backend)
    finish(cf, u0, 1.0, branched=True)
    (Path(cf.s['items'][u0]['branch_record']) / 'branch.json').write_text('')   # the EIO's 0-byte file
    finish(cf, u1, 0.0, branched=False)
    real = B.atomic

    def eio_on_t1(path, data):
        if Path(path).parent == B.record_dir(f.root, 'eval', 't1', 0):
            raise OSError(5, 'Input/output error')
        return real(path, data)
    monkeypatch.setattr(B, 'atomic', eio_on_t1)
    cf.harvest()
    o0 = json.loads((B.record_dir(f.root, 'eval', 't0', 0) / 'outcome.json').read_text())
    assert o0['branched'] is None and o0['record'] == 'unreadable' and 'JSONDecodeError' in o0['invalid']
    assert o0['reward'] == 1.0   # arm F's own score stands
    assert cf.s['items'][u1]['branch'] is None and not (B.record_dir(f.root, 'eval', 't1', 0) / 'outcome.json').exists()
    monkeypatch.setattr(B, 'atomic', real)
    cf.retry_branch_outcomes()   # arm F writes the lost outcome again
    assert cf.s['items'][u1]['branch']['branched'] is False
    assert json.loads((B.record_dir(f.root, 'eval', 't1', 0) / 'outcome.json').read_text())['reward'] == 0.0

    c = controller(cc)
    c.c.config['tail'] = {'idle_fraction': 0.0, 'max_remaining_fraction': 0.0, 'hold_minutes': 5,
                          'starved_minutes': 1000000}   # the ev2 standard [tail]
    (B.record_dir(f.root, 'eval', 't0', 1)).mkdir(parents=True)
    (B.record_dir(f.root, 'eval', 't0', 1) / 'outcome.json').write_text('')   # an outcome the EIO emptied
    for task, attempt in (('t1', 1), ('t2', 0)):
        outcome(f, task, attempt, False, 1.0)
    real_read = B.read

    def eio_on_t2_1(path, default=None):
        if Path(path).parent == B.record_dir(f.root, 'eval', 't2', 1):
            raise OSError(5, 'Input/output error')
        return real_read(path, default)
    monkeypatch.setattr(B, 'read', eio_on_t2_1)
    c.upstream.refresh(force=True)
    assert c.upstream.state('t0', 0) == 'invalid'
    assert c.upstream.state('t0', 1) == c.upstream.state('t2', 1) == 'pending'
    assert list(c.eval_candidates()) == [] and set(c.resolved_eval()) == {('t1', 0), ('t1', 1), ('t2', 0)}
    assert c.remaining_work()[0] == c.pending_work() == 2

    atomic(f.ops / 'completion.json', {'status': 'complete'})
    c.upstream.refresh(force=True)
    assert c.upstream.state('t0', 1) == 'invalid' and c.upstream.state('t2', 1) == 'pending'   # EIO: read again
    for _ in range(c.upstream.IO_TRIES - 1):
        c.upstream.refresh(force=True)
    assert c.upstream.state('t2', 1) == 'invalid'
    assert c.remaining_work()[0] == c.pending_work() == c.train_demand() == 0
    assert len(c.settled_eval()) == 6 and len(c.resolved_eval()) == 3
    for name in ('release_idle_serving', 'ensure_workers', 'dispatch', 'scale_down', 'export', 'pack_completed'):
        monkeypatch.setattr(c, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(c, 'admission', lambda ready: {})
    c.running({}, {})
    assert c.s['stage'] == 'finalizing' and not c.s.get('tail_closed')
    c.finalize({})
    completion = json.loads((cc.ops / 'completion.json').read_text())
    assert completion['status'] == 'complete'
    assert completion['eval_attempts_finished'] == 3 and completion['eval_attempts_expected'] == 6

    manifest = json.loads((cc.eval / 'manifest.json').read_text())
    assert sum(bool(r.get('upstream_invalid')) for r in manifest['records'] if not r['resolved']) == 3
    scores = json.loads((cc.eval / 'scores.json').read_text())
    assert scores['unresolved'] == {'invalid_upstream': 3}
    out = B.report(f.root, cc.root)
    flagged = {(r['task'], r['attempt']): r['upstream_invalid'] for r in out['slots'] if r['upstream_invalid']}
    assert set(flagged) == {('t0', 0), ('t0', 1), ('t2', 1)} and 'JSONDecodeError' in flagged['t0', 0]
    assert 'Input/output error' in flagged['t2', 1]
    assert out['branching']['invalid_upstream'] == 3
    assert all(row['slots'] == 3 for row in out['rows'].values())


def test_arm_f_record_without_its_responses_is_unreadable(arms):
    """12-04 (ev2-lab, LAB Lightning C2): a 0-byte responses.bin beside a readable branched record went out as a
    valid branched outcome; arm C diverged at request 0 (record_corrupt) and ran the attempt live. Now arm F's outcome
    flags the slot, so arm C spends nothing on it."""
    f, _ = arms
    cf = controller(f)
    u0 = cf.assign('eval', 't0', 0, 0, {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'})
    finish(cf, u0, 1.0, branched=True)
    (Path(cf.s['items'][u0]['branch_record']) / 'responses.bin').write_bytes(b'')
    cf.harvest()
    o0 = json.loads((B.record_dir(f.root, 'eval', 't0', 0) / 'outcome.json').read_text())
    assert o0['record'] == 'unreadable' and o0['branched'] is None and 'responses.bin' in o0['invalid']
    assert B.read_outcome(f.root, 't0', 0)['invalid'] == o0['invalid'] and o0['reward'] == 1.0


def test_audit_finds_branched_records_older_arm_f_published_as_valid(arms, capsys):
    f, _ = arms
    cf = controller(f)
    backend = {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'}
    u = [cf.assign('eval', t, 0, 0, backend) for t in TASKS]
    finish(cf, u[0], 1.0, branched=True)
    finish(cf, u[1], 0.0, branched=True)
    finish(cf, u[2], 0.0, branched=False)
    cf.harvest()
    # t1's responses.bin emptied after its valid outcome (as an arm F before #748 published it); t2 never branched
    (B.record_dir(f.root, 'eval', 't1', 0) / 'responses.bin').write_bytes(b'')
    (B.record_dir(f.root, 'eval', 't2', 0) / 'responses.bin').write_bytes(b'')
    # an earlier try moved aside by the Recorder (ev2-lab: LAB Lightning prod F has 43): neither pending nor checked
    aside = B.record_dir(f.root, 'eval', 't0', 0).with_name('t0__a0.superseded-1')
    aside.mkdir()
    (aside / 'record.json').write_text('{}')
    out = B.audit(f.root)
    assert {k: out[k] for k in ('records', 'checked', 'not_branched', 'invalid', 'pending', 'superseded')} == {
        'records': 3, 'checked': 2, 'not_branched': 1, 'invalid': 0, 'pending': 0, 'superseded': 1}
    assert [b['record'] for b in out['bad']] == ['t1__a0'] and 'responses.bin' in out['bad'][0]['error']
    with pytest.raises(SystemExit) as exit_:
        B.main(['audit', str(f.root)])
    assert exit_.value.code == 1 and '"t1__a0"' in capsys.readouterr().out


def test_report_counts_a_corrupt_record_found_at_replay_as_upstream(tmp_path, arms):
    """An older arm F outcome (before record_status checked responses) let arm C replay a corrupt record: the replay
    diverged at request 0 as record_corrupt. That is an upstream gap, not a model divergence."""
    f, cc = arms
    rec = lambda t, r, **x: {'task': t, 'attempt': 0, 'reward': r, 'resolved': True,   # noqa: E731
                             'canonical_id': t, 'generations': [{'id': t, **x}]}
    live = {'served': 0, 'replayable_exchanges': 2, 'live_prompt_tokens': 700, 'live_completion_tokens': 70}
    atomic(f.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1,
           'records': [rec('t0', 1.0), rec('t1', 0.0), rec('t2', 1.0)]})
    atomic(cc.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1, 'records': [
        rec('t0', 1.0, branch={'state': 'branched', 'served': 2, 'replayable_exchanges': 2}),
        rec('t1', 1.0, branch={'state': 'diverged', 'diverged': {'where': 'record_corrupt', 'exchange': 0, 'j': 0}, **live}),
        rec('t2', 0.0, branch={'state': 'diverged', 'diverged': {'reason': 'material', 'role': 'tool', 'j': 1}, **live})]})
    for t in TASKS:
        d = B.record_dir(f.root, 'eval', t, 0)
        d.mkdir(parents=True)
        atomic(d / 'outcome.json', {'branched': True, 'prefix_prompt_tokens': 100, 'prefix_completion_tokens': 10})
    out = B.report(f.root, cc.root)
    b = out['branching']
    assert b['invalid_upstream'] == 1 and b['upstream_record_corrupt_at_replay'] == 1
    assert b['invalid_diverged'] == 1 and b['replayed'] == 2 and b['early_divergence'] == 1
    assert b['divergence_causes'] == {'material:tool': 1} and [d['task'] for d in b['divergences']] == ['t2']
    t1 = out['slots'][1]
    assert t1['upstream_invalid'].startswith('arm F record corrupt at exchange 0') and not t1['valid']
    assert out['rows']['all']['slots'] == 2   # upstream gaps are in no paired denominator
    assert out['arms']['C']['scored'] == 2 and out['arms']['F']['scored'] == 3   # arm F's own score stands
    assert out['arms']['C']['tokens']['live_completion'] == 140   # arm C's live run of t1 was still spent


def test_report_flags_unreplayable_records_and_unresolved_replays(arms):
    """12-05 audit (ev2-deepswe): finished arm C attempts whose replay never resolved on a damaged arm F record (an
    older guard stopped mid-replay) are upstream gaps; on a sound record they are unresolved replays, counted."""
    f, cc = arms
    cf = controller(f)
    backend = {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'}
    for t in TASKS:
        finish(cf, cf.assign('eval', t, 0, 0, backend), 1.0, branched=True)
    cf.harvest()
    (B.record_dir(f.root, 'eval', 't1', 0) / 'responses.bin').write_bytes(b'')   # lost after its valid outcome
    rec = lambda t, r, **x: {'task': t, 'attempt': 0, 'reward': r, 'resolved': True,   # noqa: E731
                             'canonical_id': t, 'generations': [{'id': t, **x}]}
    atomic(f.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1,
                                               'records': [rec(t, 1.0) for t in TASKS]})
    atomic(cc.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1, 'records': [
        rec('t0', 1.0, branch={'state': 'branched', 'served': 1, 'replayable_exchanges': 1}),
        rec('t1', 0.0, branch={'state': 'replaying', 'served': 0, 'replayable_exchanges': 1}),
        rec('t2', 0.0, branch={'state': 'replaying', 'served': 0, 'replayable_exchanges': 1})]})
    out = B.report(f.root, cc.root)
    b, slots = out['branching'], {r['task']: r for r in out['slots']}
    assert slots['t1']['upstream_invalid'].startswith('arm F record cannot be replayed') and slots['t1']['record_unreplayable']
    assert not slots['t2']['upstream_invalid'] and not slots['t2']['valid']
    assert b['invalid_upstream'] == 1 and b['upstream_record_unreplayable'] == 1 and b['unresolved_replays'] == 1
    assert out['arms']['C']['scored'] == 2 and out['rows']['all']['slots'] == 2


def test_report_counts_a_mismatched_branch_request_as_a_divergence_unless_pi_compacted_there(tmp_path, arms):
    """Older guards entered 'branched' with match 'mismatch' whenever the branch request differed structurally from arm
    F's (12-05: 4 live replays). Pi compacting at the branch (arm F's branch context already past arm C's reserve) is
    the treatment: valid, 'compacted' (ev2-lab: the two LAB prod cases). Otherwise it is a branch_request divergence."""
    f, cc = arms
    rec = lambda t, r, **x: {'task': t, 'attempt': 0, 'reward': r, 'resolved': True,   # noqa: E731
                             'canonical_id': t, 'generations': [{'id': t, **x}]}
    mismatch = lambda n: {'state': 'branched', 'served': 9, 'replayable_exchanges': 9,   # noqa: E731
                          'branched': {'j': 9, 'match': 'mismatch',
                                       'details': {'reason': 'message_count', 'count': n, 'recorded_count': 29}}}
    atomic(f.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1,
                                               'records': [rec(t, 1.0) for t in TASKS]})
    atomic(cc.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1, 'records': [
        rec('t0', 1.0, branch={'state': 'branched', 'served': 9, 'replayable_exchanges': 9,
                               'branched': {'j': 9, 'match': 'cosmetic'}}),
        rec('t1', 1.0, branch=mismatch(31)), rec('t2', 0.0, branch=mismatch(5))]})
    for t in TASKS:
        d = B.record_dir(f.root, 'eval', t, 0)
        d.mkdir(parents=True)
        atomic(d / 'outcome.json', {'branched': True, 'prefix_prompt_tokens': 100, 'prefix_completion_tokens': 10})
    for t, compacted in (('t1', False), ('t2', True)):   # the guards' logs: t2's Pi compacted before the branch request
        logs = cc.root / 'eval' / 'raw' / t / 'harbor' / f'{t}__x' / 'pi-cont16k'
        logs.mkdir(parents=True)
        atomic(logs / 'branch-replay.json', mismatch(5))
        events = [{'event': 'served', 'state': 'replaying', 'j': 9}]
        events += [{'event': 'live', 'state': 'replaying', 'j': 9, 'summary': True}] if compacted else []
        events += [{'event': 'branched', 'state': 'branched', 'j': 9, 'match': 'mismatch'}]
        (logs / 'branch-replay.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
    out = B.report(f.root, cc.root)
    b, slots = out['branching'], {r['task']: r for r in out['slots']}
    assert [slots[t]['valid'] for t in TASKS] == [True, False, True]
    assert slots['t1']['replay_state'] == 'diverged' and slots['t1']['branch_request_mismatch_at_replay']
    assert slots['t2']['branch_match'] == 'compacted' and slots['t2']['branch_compacted_at_replay']
    assert b['branch_request_mismatch_at_replay'] == 1 and b['branch_compacted'] == 1 and b['invalid_diverged'] == 1
    assert b['divergence_causes'] == {'message_count:-': 1} and [d['task'] for d in b['divergences']] == ['t1']
    assert out['rows']['headline']['slots'] == 2 and out['rows']['all']['slots'] == 3


def test_eio_at_arm_f_completion_does_not_settle_a_good_slot(arms, monkeypatch):
    """12-05 review of #742: at arm F's completion Upstream reads every outcome again. A transient EIO in that sweep
    must not make a good slot invalid: a value read while F was live stands, and a slot without one settles only after
    the error repeats on Upstream.IO_TRIES refreshes."""
    f, cc = arms
    c = controller(cc)
    outcome(f, 't0', 0, False, 1.0)
    c.upstream.refresh(force=True)
    assert c.upstream.state('t0', 0) == 'shared'
    for task, attempt in (('t0', 1), ('t1', 0), ('t1', 1), ('t2', 1)):
        outcome(f, task, attempt, False, 0.0)
    outcome(f, 't2', 0, True, 0.0)
    failing = {('t0', 0): 99, ('t1', 0): 99, ('t1', 1): 1}   # reads that fail; t1 a1's EIO passes after one read
    real_read = B.read

    def eio(path, default=None):
        key = next((k for k in failing if Path(path).parent == B.record_dir(f.root, 'eval', *k)), None)
        if key and failing[key] > 0:
            failing[key] -= 1
            raise OSError(5, 'Input/output error')
        return real_read(path, default)
    monkeypatch.setattr(B, 'read', eio)
    atomic(f.ops / 'completion.json', {'status': 'complete'})
    c.upstream.refresh(force=True)
    assert c.upstream.state('t0', 0) == 'shared' and ('t0', 0) in c.upstream.shared()   # the live-time value stands
    assert c.upstream.state('t1', 0) == c.upstream.state('t1', 1) == 'pending'   # no live-time value: read again
    c.upstream.refresh(force=True)
    assert c.upstream.state('t1', 1) == 'shared'    # the EIO passed on the next refresh
    for _ in range(c.upstream.IO_TRIES - 2):
        assert c.upstream.state('t1', 0) == 'pending'
        c.upstream.refresh(force=True)
    assert c.upstream.state('t1', 0) == 'invalid' and 'Input/output error' in c.upstream.invalid()['t1', 0]
    assert set(c.upstream.invalid()) == {('t1', 0)} and c.upstream.pending() == []


def test_arm_f_rewrites_an_outcome_torn_after_a_successful_write(arms):
    """12-05 review of #742: an EIO can leave outcome.json 0-byte or torn after a write that reported success, so
    item['branch'] is set and the plain retry skips it. Before finalizing, arm F reads every outcome back and writes an
    unreadable one again, or arm C would settle a good slot invalid once arm F completes."""
    f, _ = arms
    c = controller(f)
    backend = {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'}
    u0, u1 = c.assign('eval', 't0', 0, 0, backend), c.assign('eval', 't1', 0, 0, backend)
    finish(c, u0, 1.0, branched=True)
    finish(c, u1, 0.0, branched=False)
    c.harvest()
    torn, good = (B.record_dir(f.root, 'eval', t, 0) / 'outcome.json' for t in ('t0', 't1'))
    torn.write_text('{"uid": "')
    before = good.stat().st_mtime_ns
    c.retry_branch_outcomes()   # the periodic retry only redoes failed writes (branch None)
    assert torn.read_text() == '{"uid": "'
    c.retry_branch_outcomes(verify=True)   # before finalizing
    o0 = json.loads(torn.read_text())
    assert o0['uid'] == u0 and o0['branched'] is True and o0['reward'] == 1.0
    assert good.stat().st_mtime_ns == before   # a readable outcome is left as it is


@pytest.mark.parametrize('bad', ['null', '{}', '{"branched": "false"}', '{"branched": false, "reward": 1}'])
def test_terminal_malformed_outcome_is_not_shared(arms, bad):
    f, cc = arms
    c = controller(cc)
    outcome(f, 't0', 0, False, 1.0)
    c.upstream.refresh(force=True)
    assert c.upstream.state('t0', 0) == 'shared'
    (B.record_dir(f.root, 'eval', 't0', 0) / 'outcome.json').write_text(bad)
    atomic(f.ops / 'completion.json', {'status': 'complete'})
    c.upstream.refresh(force=True)
    assert c.upstream.state('t0', 0) == 'invalid'
    assert c.upstream.state('t0', 1) == 'invalid'
    assert 'completed without an outcome' in c.upstream.invalid()['t0', 1]
    assert c.upstream.shared() == {} and c.upstream.pending() == []


@pytest.mark.parametrize('branch_file', ['null', '{}', None])
def test_bad_branch_point_cannot_be_shared(arms, branch_file):
    f, _ = arms
    c = controller(f)
    u = c.assign('eval', 't0', 0, 0, {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'})
    finish(c, u, 1.0, branched=True)
    branch = Path(c.s['items'][u]['branch_record']) / 'branch.json'
    if branch_file is None:
        branch.unlink()
    else:
        branch.write_text(branch_file)
    c.harvest()
    o = json.loads((branch.parent / 'outcome.json').read_text())
    assert o['record'] == 'unreadable' and o['branched'] is None
    assert o['invalid'] and o['reward'] == 1.0


def test_upstream_invalid_excludes_a_stale_shared_grade_from_all_pairs(arms):
    f, cc = arms
    manifest = {'tasks': ['t0'], 'attempts_per_task': 1}
    grade = {'task': 't0', 'attempt': 0, 'reward': 1.0, 'resolved': True, 'canonical_id': 'f-t0-0'}
    atomic(f.eval / 'manifest.json', {**manifest, 'records': [grade]})
    atomic(cc.eval / 'manifest.json', {**manifest, 'records': [{**grade, 'shared_from': f.id}]})
    atomic(f.ops / 'completion.json', {'status': 'complete'})
    result = B.report(f.root, cc.root)
    assert result['slots'][0]['upstream_invalid'] and not result['slots'][0]['valid']
    assert all(row['slots'] == 0 and row['C_minus_F'] is None for row in result['rows'].values())
    assert result['arms']['F']['scored'] == 1 and result['arms']['C']['scored'] == 0


def test_report_scores_both_arms(tmp_path, arms):
    f, cc = arms
    rec = lambda t, a, r, **x: {'task': t, 'attempt': a, 'reward': r, 'resolved': r is not None,   # noqa: E731
                                'canonical_id': f'{t}{a}', 'generations': [{'id': f'{t}{a}', **x}]}
    atomic(f.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1,
           'records': [rec('t0', 0, 1.0), rec('t1', 0, 0.0), rec('t2', 0, 1.0)]})
    atomic(cc.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1, 'records': [
        rec('t0', 0, 0.0, branch={'state': 'branched', 'served': 10, 'replayable_exchanges': 10,
                                  'live_prompt_tokens': 500, 'live_completion_tokens': 50,
                                  'forced_by_class': {'other': 1, 'read': 2}, 'state_risk': True}),
        {**rec('t1', 0, 0.0), 'shared_from': 'armf', 'generations': []},
        rec('t2', 0, 1.0, branch={'state': 'diverged', 'served': 4, 'replayable_exchanges': 10,
                                  'served_prompt_tokens': 40, 'served_completion_tokens': 4,
                                  'diverged': {'reason': 'material', 'role': 'tool', 'j': 4, 'live': 'a', 'recorded': 'b'},
                                  'live_prompt_tokens': 700, 'live_completion_tokens': 70})]})
    for t, branched in (('t0', True), ('t1', False), ('t2', True)):
        d = B.record_dir(f.root, 'eval', t, 0)
        d.mkdir(parents=True)
        atomic(d / 'outcome.json', {'branched': branched, 'prefix_prompt_tokens': 100, 'prefix_completion_tokens': 10,
                                    'suffix_prompt_tokens': 300, 'suffix_completion_tokens': 30})
    out = B.report(f.root, cc.root)
    assert out['arms']['F']['score'] == pytest.approx(2 / 3) and out['arms']['C']['score'] == pytest.approx(1 / 3)
    assert out['branching']['branched'] == 2 and out['branching']['early_divergence'] == 1
    assert out['branching']['divergence_causes'] == {'material:tool': 1}
    assert out['branching']['divergences'] == [{'task': 't2', 'attempt': 0, 'request': 4, 'served': 4, 'replayable': 10,
                                                'reason': 'material', 'role': 'tool', 'message': None, 'live': 'a',
                                                'recorded': 'b'}]
    assert out['branching']['served_share_of_prefix'] == pytest.approx(14 / 20)
    # valid slots: t1 (shared) and t0 (reached the branch, but state_risk); t2 diverged then ran live: never valid
    assert out['branching']['invalid_diverged'] == 1 and out['branching']['state_risk_slots'] == 1
    assert out['branching']['forced_by_class'] == {'other': 1, 'read': 2} and out['branching']['slots_with_forced'] == 1
    assert out['rows']['headline'] == {'slots': 1, 'F': 0.0, 'C': 0.0, 'C_minus_F': 0.0, 'scored_C': 1}
    assert out['rows']['sensitivity'] == {'slots': 2, 'F': 0.5, 'C': 0.0, 'C_minus_F': -0.5, 'scored_C': 2}
    assert out['rows']['all']['slots'] == 3 and out['rows']['all']['F'] == pytest.approx(2 / 3)
    assert out['rows']['all']['C'] == pytest.approx(1 / 3)
    assert [r['valid'] for r in out['slots']] == [True, True, False]
    assert out['arms']['F']['tokens'] == {'prompt': 1200, 'completion': 120}
    # arm C: arm F's prefix as far as it was served + its own live tokens for branched attempts (t0 reused it all, t2
    # diverged after 4 served exchanges); arm F's whole attempt for the shared one (t1)
    assert out['arms']['C']['tokens'] == {'prompt': 100 + 500 + 400 + 40 + 700, 'completion': 10 + 50 + 40 + 4 + 70,
                                          'reused_prompt': 140, 'reused_completion': 14, 'live_prompt': 1200,
                                          'live_completion': 120, 'shared_prompt': 400, 'shared_completion': 40}


def task_tar(path, files):
    with tarfile.open(path, 'w') as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), hash(path) % 1000   # mtimes differ between the two prepares
            tf.addfile(info, io.BytesIO(data))


def test_prepare_checks_arm_c_tasks_are_arm_fs(arms):
    f, c = arms
    files = {f'tasks/{t}/{n}': f'{t}-{n}'.encode() for t in TASKS for n in ('task.toml', 'tests/test.sh')}
    with pytest.raises(ValueError, match='no prepared eval bundle'):
        B.check_bundle(c)
    task_tar(f.ops / 'eval_tasks.tar', files)
    atomic(f.ops / 'eval_bundle_audit.json', {'source': '/b/v1.tar'})
    task_tar(c.ops / 'eval_tasks.tar', files)
    assert B.check_bundle(c) == 3 and B.check_bundle(f) is None
    task_tar(c.ops / 'eval_tasks.tar', {**files, 'tasks/t1/tests/test.sh': b'rebuilt'})
    with pytest.raises(ValueError, match=r'1 eval task\(s\) differ .*\(t1\).*/b/v1.tar'):
        B.check_bundle(c)


def test_report_reclassifies_forced_substitutions(tmp_path, arms, monkeypatch):
    f, cc = arms
    rec = {'task': 't0', 'attempt': 0, 'reward': 1.0, 'resolved': True, 'canonical_id': 'c0',
           'generations': [{'id': 'c0', 'branch': {'state': 'branched', 'served': 3, 'replayable_exchanges': 3,
                                                   'forced_by_class': {'other': 2}, 'state_risk': True}}]}
    atomic(f.root / 'eval' / 'manifest.json', {'tasks': ['t0'], 'attempts_per_task': 1, 'records': [
        {**rec, 'generations': [{'id': 'f0'}], 'canonical_id': 'f0'}]})
    atomic(cc.root / 'eval' / 'manifest.json', {'tasks': ['t0'], 'attempts_per_task': 1, 'records': [rec]})
    d = B.record_dir(f.root, 'eval', 't0', 0)
    d.mkdir(parents=True)
    atomic(d / 'outcome.json', {'branched': True})
    logs = cc.root / 'eval' / 'raw' / 'c0' / 'harbor' / 't0__x' / 'pi-cont16k'
    logs.mkdir(parents=True)
    atomic(logs / 'branch-replay.json', {'state': 'branched'})
    seen = []
    monkeypatch.setattr(B.pi_branch, 'reclassify', lambda path: seen.append(path) or {
        'forced_by_class': {'read': 1}, 'state_risk': False, 'cosmetic': 1, 'unresolved': 0})
    out = B.report(f.root, cc.root)
    assert seen == [logs]
    slot = out['slots'][0]
    assert slot['state_risk'] is False and slot['forced_by_class'] == {'read': 1} and slot['forced_now_cosmetic'] == 1
    assert slot['state_risk_at_replay'] is True and slot['forced_by_class_at_replay'] == {'other': 2}
    assert out['rows']['headline']['slots'] == 1 and out['branching']['state_risk_slots'] == 0
    assert out['branching']['reclassified_slots'] == 1 and out['branching']['state_risk_slots_at_replay'] == 1
    as_replayed = B.report(f.root, cc.root, reclassify=False)
    assert as_replayed['rows']['headline']['slots'] == 0 and as_replayed['branching']['state_risk_slots'] == 1
    assert 'state_risk_at_replay' not in as_replayed['slots'][0] and len(seen) == 1


def test_report_echoes_harbor_equivalent(tmp_path, arms):
    """The [harbor] exception arm C was prepared with travels with the paired rows."""
    f, cc = arms
    for root in (f.root, cc.root):
        atomic(root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 1, 'records': []})
    assert 'harbor_equivalent' not in B.report(f.root, cc.root)
    why = {'offline_bypass': 'arm F predates #730; false keeps its proxy env'}
    atomic(cc.frozen_path, {**cc.config, 'branch': {**cc.config['branch'], 'harbor_equivalent': why}})
    assert B.report(f.root, cc.root)['harbor_equivalent'] == why


# ------------------------------------------------------------------ recovery (synth/branch_recovery.py)
def damaged_arm_f(f, wire_bodies, damage='empty'):
    """Arm F's t0 a0: a branched attempt published as valid whose record was then damaged (12-05, Science DeepSeek F:
    responses.bin lost its append), plus the attempt's sticky-proxy wire log holding `wire_bodies` as response bodies
    (None: no wire log). damage: 'empty' responses.bin, 'responses_gone', 'record_json_gone'."""
    import base64
    cf = controller(f)
    u = cf.assign('eval', 't0', 0, 0, {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'})
    finish(cf, u, 1.0, branched=True)
    meta = Path(cf.s['items'][u]['branch_record']) / 'record.json'
    meta.write_text(json.dumps({**json.loads(meta.read_text()), 'attempt': u}))   # as the guard writes it
    cf.harvest()
    result = next((cf.raw(cf.s['items'][u]) / 'harbor').glob('*/result.json'))
    wire = result.parents[1] / 'pi-cont16k' / 'wire.jsonl'   # production layout: harbor/pi-cont16k beside the trial
    wire.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, body in enumerate(wire_bodies or [], 1):
        rows += [{'t': 'req', 'id': i, 'time': float(i), 'body': {'messages': [{'role': 'user', 'content': 'x'}]}},
                 {'t': 'data', 'id': i, 'b64': base64.b64encode(body).decode()}, {'t': 'end', 'id': i, 'bytes': len(body)}]
    if wire_bodies is not None:
        wire.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    atomic(f.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 2, 'records': [
        {'task': 't0', 'attempt': 0, 'canonical_id': u, 'resolved': True, 'reward': 1.0, 'generations': [
            {'id': u, 'task': 't0', 'attempt': 0, 'retry': 0, 'status': 'finished', 'reward': 1.0,
             'result_path': str(result)}]}]})
    record = B.record_dir(f.root, 'eval', 't0', 0)
    if damage == 'empty':
        (record / 'responses.bin').write_bytes(b'')
    else:
        (record / {'responses_gone': 'responses.bin', 'record_json_gone': 'record.json'}[damage]).unlink()
    assert json.loads((record / 'outcome.json').read_text())['branched'] is True, 'published as valid before the loss'
    return u, record


def test_arm_c_replays_a_record_rebuilt_from_the_wire_log(arms):
    """A branched arm F record whose response was lost after its valid outcome: arm C rebuilds it from the wire log
    (by the recorded sha256) into ops/branch-recovery and replays that copy, as arm F's attempt."""
    f, cc = arms
    u, record = damaged_arm_f(f, [b'data: 1\n\n'])
    with pytest.raises(ValueError, match='responses.bin'):
        pi_branch.record_status(record)
    c = controller(cc)
    c.upstream.refresh(force=True)
    repaired = B.record_dir(cc.ops / 'branch-recovery', 'eval', 't0', 0)
    assert c.upstream.state('t0', 0) == 'branched' and c.upstream.replay_dir('t0', 0) == str(repaired)
    assert pi_branch.record_status(repaired)['branched'] is True
    assert json.loads((repaired / 'recovery.json').read_text())['f_uid'] == u
    item = c.s['items'][c.assign('eval', 't0', 0, 0, {'name': 'b0', 'identity': 'i0', 'url': 'http://h:1'})]
    assert item['branch_replay'] == str(repaired) and item['branch_source_uid'] == u


def test_unrecoverable_record_is_invalid_and_never_run(arms):
    """The lost response is not in the wire log either (Science DeepSeek 030 a1, 088 a0): nothing is inferred, the
    slot is invalid (never run). A rebuild that cannot start yet (arm F's manifest lags) waits instead."""
    f, cc = arms
    damaged_arm_f(f, [b'data: 2\n\n'])   # a different body: its sha256 is not the recorded one
    c = controller(cc)
    c.upstream.refresh(force=True)
    copies = B.record_dir(cc.ops / 'branch-recovery', 'eval', 't0', 0).parent
    assert c.upstream.state('t0', 0) == 'invalid' and not (copies.exists() and any(copies.iterdir())), 'nothing left'
    assert ('t0', 0) not in dict(c.upstream.shared()) and list(c.eval_candidates()) == []
    reason = c.upstream.invalid()['t0', 0]
    assert reason.startswith('arm F record cannot be replayed') and 'recovery:' in reason
    atomic(f.root / 'eval' / 'manifest.json', {'tasks': TASKS, 'attempts_per_task': 2, 'records': []})
    c2 = controller(cc)
    c2.upstream.refresh(force=True)
    assert c2.upstream.state('t0', 0) == 'pending', 'no finished generation listed yet: arm F still running'


def test_report_counts_replays_of_repaired_records(arms):
    f, cc = arms
    u, _ = damaged_arm_f(f, [b'data: 1\n\n'])
    controller(cc).upstream.refresh(force=True)
    repaired = B.record_dir(cc.ops / 'branch-recovery', 'eval', 't0', 0)
    atomic(cc.root / 'eval' / 'manifest.json', {'tasks': ['t0'], 'attempts_per_task': 1, 'records': [
        {'task': 't0', 'attempt': 0, 'reward': 1.0, 'resolved': True, 'canonical_id': 'c0', 'generations': [
            {'id': 'c0', 'branch_source_uid': u,
             'branch': {'state': 'branched', 'served': 1, 'replayable_exchanges': 1, 'record': str(repaired)}}]}]})
    out = B.report(f.root, cc.root)
    slot = out['slots'][0]
    assert slot['record_repaired'] and not slot['upstream_invalid'] and slot['valid']
    assert out['branching']['upstream_records_repaired'] == 1 and out['branching']['invalid_upstream'] == 0


@pytest.mark.parametrize('wire', [True, False])
def test_missing_record_file_settles_once_arm_f_completed(arms, wire):
    """#749 review: a missing file stays missing. responses.bin gone after a valid outcome: rebuilt from the wire log,
    or (the wire log packed away too) invalid. Never pending, which would keep arm C from closing (#742)."""
    f, cc = arms
    damaged_arm_f(f, [b'data: 1\n\n'] if wire else None, damage='responses_gone')
    atomic(f.root / 'ops' / 'completion.json', {'status': 'complete'})
    c = controller(cc)
    c.upstream.refresh(force=True)
    if wire:
        assert c.upstream.state('t0', 0) == 'branched'
        assert c.upstream.replay_dir('t0', 0) == str(B.record_dir(cc.ops / 'branch-recovery', 'eval', 't0', 0))
    else:
        assert c.upstream.state('t0', 0) == 'invalid' and 'FileNotFoundError' in c.upstream.invalid()['t0', 0]


def test_eio_reading_a_record_settles_after_io_tries_once_arm_f_completed(arms, monkeypatch):
    f, cc = arms
    damaged_arm_f(f, [b'data: 1\n\n'])

    def eio(root):
        raise OSError(5, 'Input/output error')
    monkeypatch.setattr(pi_branch, 'record_status', eio)
    monkeypatch.setattr(B.time, 'sleep', lambda s: None)   # write_outcome's one EIO retry
    c = controller(cc)
    for _ in range(B.Upstream.IO_TRIES + 1):
        c.upstream.refresh(force=True)
        assert c.upstream.state('t0', 0) == 'pending', 'an EIO may pass while arm F runs'
    atomic(f.root / 'ops' / 'completion.json', {'status': 'complete'})
    for _ in range(B.Upstream.IO_TRIES - 1):
        c.upstream.refresh(force=True)
        assert c.upstream.state('t0', 0) == 'pending'
    c.upstream.refresh(force=True)
    assert c.upstream.state('t0', 0) == 'invalid' and 'Input/output error' in c.upstream.invalid()['t0', 0]


def test_lost_record_json_is_not_verified_but_rebuilt(arms):
    """#749 review: record_status reports a record without record.json as record False instead of raising; the
    replay could not load it, so it goes to recovery like any unreplayable record."""
    f, cc = arms
    u, _ = damaged_arm_f(f, [b'data: 1\n\n'], damage='record_json_gone')
    c = controller(cc)
    c.upstream.refresh(force=True)
    repaired = B.record_dir(cc.ops / 'branch-recovery', 'eval', 't0', 0)
    assert c.upstream.state('t0', 0) == 'branched' and c.upstream.replay_dir('t0', 0) == str(repaired)
    assert json.loads((repaired / 'record.json').read_text())['attempt'] == u
