"""Packed runs (#706): every SFT record builder / exporter gives the same output on a run before and after it is packed
(tbshared/runpack.py, fastpack Level 2), and launch / score / worker paths refuse a packed run."""
import asyncio
import io
import json
import os
from pathlib import Path
import sys
import tarfile

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from aa_evals.common import runpack as AR   # noqa: E402  (imported first: the aa_evals of this checkout)
from tbshared import runpack   # noqa: E402

SYSTEM = {'role': 'system', 'content': 'You are an agent.'}
USER = {'role': 'user', 'content': 'Fix the bug.'}
CALL = {'role': 'assistant', 'reasoning_content': 'look first', 'content': '',
        'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'bash', 'arguments': '{"cmd": "ls"}'}}]}
TOOL = {'role': 'tool', 'tool_call_id': 'c1', 'content': 'a.py'}
FINAL = {'role': 'assistant', 'reasoning_content': 'done', 'content': 'Fixed.'}
TOOLS = [{'type': 'function', 'function': {'name': 'bash', 'parameters': {'type': 'object'}}}]


def _turn(k, history, message, used, finish='stop'):
    return {'time': 100.0 + k, 'policy': 'p', 'accounting_policy': 'a', 'turn': k, 'used_before': 0, 'used_after': used,
            'cap': 5000, 'replayed': False, 'messages': history, 'tools': TOOLS,
            'response': {'choices': [{'message': message, 'finish_reason': finish}]}}


def _wire(natural=True):
    last = FINAL if natural else {**FINAL, 'content': 'still working'}
    lines = [_turn(0, [SYSTEM, USER], CALL, 100, 'tool_calls'), _turn(1, [SYSTEM, USER, CALL, TOOL], last, 220,
                                                                      'stop' if natural else 'length')]
    return ('\n'.join(json.dumps(x) for x in lines) + '\n').encode()


def _session():
    rows = [{'type': 'message', 'message': {'role': 'user', 'content': 'Fix the bug.'}},
            {'type': 'message', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Fixed.'}],
                                            'stopReason': 'stop', 'usage': {'input': 50, 'output': 20}}}]
    return ('\n'.join(json.dumps(r) for r in rows) + '\n').encode()


def _tar(members: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def make_pi_run(run: Path, tasks=('t0', 't1', 't2'), infra=('t2',), natural=('t0',)):
    """A finished pi_eval run as the worker leaves it: config/items/summary, queue/, attempts/<key>/{trial.tar.gz,
    outcome.json, attempt.json, harbor.log}; t2's first try is an infrastructure failure retried as r1."""
    q = run / 'queue'
    for d in ('done', 'claims', 'retry'):
        (q / d).mkdir(parents=True, exist_ok=True)
    (run / 'workers').mkdir()
    (run / 'jobs').mkdir()
    (q / 'items.txt').write_text(''.join(f'{t} 0\n' for t in tasks))
    (run / 'config.json').write_text(json.dumps({'run_id': run.name, 'code': str(REPO), 'benchmark': run.parent.name,
                                                 'agent': 'pi', 'protocol': {'context_window': 131072},
                                                 'attempts': 1, 'tasks': len(tasks)}))
    items = []
    for t in tasks:
        tries = [(0, True), (1, False)] if t in infra else [(0, False)]
        for r, failed in tries:
            key = f'{t}__a0__r{r}'
            d = run / 'attempts' / key
            d.mkdir(parents=True)
            trial = f'{key}/{t}__abc'
            members = {f'{key}/pi-cont16k/response-budget-wire.jsonl': _wire(t in natural),
                       f'{key}/pi-cont16k/first-request/0001.json': json.dumps({'messages': [SYSTEM, USER],
                                                                                'tools': TOOLS}).encode(),
                       f'{trial}/agent/pi/sessions/s1.jsonl': _session(),
                       f'{trial}/agent/env_clock.json': b'{"env_sec": 30, "model_requests": 3}',
                       f'{trial}/verifier/reward.txt': b'1',
                       f'{trial}/artifacts/manifest.json': b'[{"source": "/home/user/outputs", "status": "ok"}]',
                       f'{trial}/artifacts/home/user/outputs/report.md': f'report {t}'.encode(),
                       f'{trial}/artifacts/state/world.json': b'{"w": 1}',
                       f'{trial}/artifacts/state/calls.jsonl': b'{"i": 0, "tool": "x", "ok": true}\n'}
            (d / 'trial.tar.gz').write_bytes(_tar(members))
            stats = {'end_state': 'finished', 'model_requests': 3, 'max_prompt_tokens': 1000, 'context_limit': False}
            rec = {'key': key, 'task': t, 'attempt': 0, 'retry': r, 'score': 0.0 if failed else 1.0,
                   'reward': None if failed else 1.0, 'infrastructure_failure': failed,
                   **({'infrastructure_reason': 'worker_stopped', 'retried_as': f'{t}__a0__r{r + 1}'} if failed else {}),
                   'trial_archive': str(d / 'trial.tar.gz'), 'trial_dir_in_archive': trial,
                   'trial_dir': str(d / 'trial'), 'stats': stats, 'finished_at': '2026-11-30T00:00:00+00:00'}
            (d / 'outcome.json').write_text(json.dumps(rec))
            (d / 'attempt.json').write_text(json.dumps({'key': key, 'task': t, 'attempt': 0, 'retry': r}))
            (d / 'harbor.log').write_text('started\nerror: something\n' if failed else 'started\n')
            (q / 'done' / f'{key}.json').write_text(json.dumps(rec))
            (q / 'claims' / key).mkdir()
            (q / 'claims' / key / 'claim.json').write_text('{}')
            if failed:
                (q / 'retry' / f'{t}__a0__r{r + 1}.json').write_text(json.dumps({'key': f'{t}__a0__r{r + 1}'}))
        items.append({'item_id': t, 'repeat': 0, 'score': 1.0, 'status': 'ok', 'key': f'{t}__a0__r{tries[-1][0]}'})
    (run / 'items.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in items))
    (run / 'summary.json').write_text(json.dumps({'score': 100.0, 'complete': True}))
    return run


def pack(run):
    r = runpack.pack_run(run, min_idle_sec=0)
    assert r['commit']['status'] == 'committed' and runpack.is_packed(run)
    loose = [os.path.relpath(os.path.join(d, f), run) for d, _, fs in os.walk(run) for f in fs]
    assert not [x for x in loose if x.endswith(('.tar.gz', '.png')) or x.startswith('queue/')]   # really gone from disk


def same_before_after(run, fn):
    """fn() on the loose run, then on the same run packed in place: equal and not empty."""
    before = fn()
    pack(run)
    after = fn()
    assert before == after
    assert before
    return before


def _norm(x):
    return json.loads(json.dumps(x, sort_keys=True, default=str))


# ------------------------------------------------------------------------------------------------ record builders
def test_m5_records_build_rounds(tmp_path):
    from m5 import records as R
    runs = tmp_path / 'runs'
    for k in (1, 2):
        make_pi_run(runs / f'r{k}')

    def build():
        tars = runpack.attempt_files([str(runs / 'r*')])
        recs = R.build_rounds(tars, lambda t: {'id': Path(t).parent.name.split('__')[0], 'group': 'g'})
        return _norm(recs)
    out = same_before_after(runs / 'r1', build)
    assert sum('drop' not in r for r in out.values()) >= 2
    pack(runs / 'r2')
    assert build() == out


def test_m5_ds_records_pi(tmp_path):
    from m5.ds import records as DR
    runs = tmp_path / 'runs' / 'm5ds_tbsci_lite'
    make_pi_run(runs / 'p0')
    out = same_before_after(runs / 'p0', lambda: _norm(sorted(DR.pi('tbsci_lite', 1, runs=runs), key=lambda r: r['id'])))
    assert [r.get('drop') for r in out].count(None) == 3


def test_m5_ladder_records_read_wire(tmp_path):
    from m5.ds import records as DR   # imports m5/ladder_sft/records.py as `records`
    run = make_pi_run(tmp_path / 'runs' / 'r1')
    tars = lambda: runpack.attempt_files([str(run)])   # noqa: E731
    same_before_after(run, lambda: _norm([DR.R.pi_record(t) for t in tars()]))


def test_m5_ds_ops_progress_and_prod_traces_done(tmp_path):
    from m5.ds import ops, prod
    runs = tmp_path / 'runs' / 'm5ds_x'
    run = make_pi_run(runs / 'r1')
    (run / 'queue' / 'retry' / 't2__a0__r1.json').unlink()
    same_before_after(run, lambda: (ops.progress(run), ops.run_complete(run), ops.unclaimed(run),
                                    _norm(prod.traces_done('x', runs_root=runs))))
    assert ops.progress(run) == (3, 3) and ops.run_complete(run)


def test_m5_ds_resample_remaining(tmp_path, monkeypatch):
    from m5.ds import resample as RS
    fin = tmp_path / 'fin'
    monkeypatch.setattr(RS, 'FIN', fin)
    (fin / 'tb').mkdir(parents=True)
    (fin / 'tb' / 'replay_index.a0.json').write_text(json.dumps({t: 'x' for t in ('t0', 't1', 't2', 't9')}))
    run = make_pi_run(fin / 'tb' / 'runs' / 'm5ds_tb_fin' / 'r2-a0')

    def left():
        RS._LEFT.clear()
        return RS.remaining('tb', '0', 3, workers=1)
    assert same_before_after(run, left) == ['t1', 't2', 't9']   # t0 finished naturally in round 2


# ------------------------------------------------------------------------------------------------ exporters
def test_critpt_export_read_attempt(tmp_path):
    from m5.critpt import export as CE
    run = make_pi_run(tmp_path / 'runs' / 'critpt' / 'r1')

    def read():
        return _norm([CE.read_attempt(run / 'attempts' / n) for n in runpack.listdir(run / 'attempts')
                      if runpack.exists(run / 'attempts' / n / 'outcome.json')])
    out = same_before_after(run, read)
    assert sum(1 for r, why in out if why == 'ok') == 3


def test_gdpval_export_done_records_and_read_attempt(tmp_path):
    from m5.gdpval import export as GE
    run = make_pi_run(tmp_path / 'runs' / 'gdpval_m5' / 'r1')

    def read():
        recs = GE.done_records(run)
        return _norm({t: (GE.read_attempt(run, r), {k: v for k, v in r.items() if k != '_mtime'})
                      for t, r in recs.items()})
    out = same_before_after(run, read)
    assert all(v[0]['found'] for v in out.values())


def test_tbsci_lite_export(tmp_path):
    from m5.tbsci_lite import export as TE
    run = make_pi_run(tmp_path / 'runs' / 'tbsci_lite' / 'r1')

    def read():
        ex = TE.Exporter(tmp_path / f'export-{runpack.is_packed(run)}')
        ex.collect(run)
        return _norm(sorted(ex.buf, key=lambda x: x['id']))
    out = same_before_after(run, read)
    assert len(out) == 3


def test_automationbench_collect_and_port(tmp_path):
    from aa_evals.common.pi_eval import port
    from m5.automationbench import collect as AC
    run = make_pi_run(tmp_path / 'runs' / 'automationbench_pi' / 'r1')

    def read():
        rows = port.resolved(run)
        dest = tmp_path / f'x-{runpack.is_packed(run)}'
        got = port.extract(run, rows[0], dest, ['/home/user/outputs'])
        return _norm({'rows': rows, 'attempts': [AC.read_attempt(run, r) for r in rows], 'status': port.status(run),
                      'extract': {k: v for k, v in got.items()},
                      'files': sorted(p.name for p in dest.rglob('*') if p.is_file())})
    out = same_before_after(run, read)
    assert len(out['rows']) == 3 and out['files'] == ['report.md']


def test_select_build_critpt_submitted(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / 'm5' / 'ds' / 'sftsynth'))
    import select_build as SB
    monkeypatch.setattr(SB, 'S', tmp_path)
    run = make_pi_run(tmp_path / 'runs' / 'm5ds_critpt' / 'p0')
    ids = [f'critpt:ds/p0/{k}' for k in ('t0__a0__r0', 't2__a0__r1', 'tx__a0__r0')]
    assert same_before_after(run, lambda: [SB.critpt_submitted({'id': i}) for i in ids] + [True]) == [True, True, False,
                                                                                                    True]


# ------------------------------------------------------------------------------------------------ trace judge
def test_tracejudge_pi_eval_layout(tmp_path):
    from aa_evals.tracejudge import hook, labels, layouts
    run = make_pi_run(tmp_path / 'runs' / 'tb21' / 'r1')

    def read():
        lay = layouts.open_run(run)
        keys = lay.finished()
        traces = [lay.load(k) for k in keys]
        return _norm({'layout': lay.name, 'keys': keys, 'traces': [t.__dict__ for t in traces],
                      'outcomes': sorted(k for k, _ in labels._outcomes(run)),
                      'reviews': hook._native_proxy_reviews(run, {})})
    out = same_before_after(run, read)
    assert out['layout'] == 'pi_eval' and len(out['keys']) == 4


# ------------------------------------------------------------------------------------------------ guards
def test_pi_eval_score_rows_and_guards(tmp_path, monkeypatch):
    from aa_evals.common.pi_eval import run as PR, score
    root = tmp_path / 'runs'
    run = make_pi_run(root / 'tb21' / 'r1')
    rows = score.rows(run)
    pack(run)
    assert score.rows(run) == rows   # read-only rows of a packed run: its queue copied to scratch
    with pytest.raises(AR.PackedRunError, match='tbshared.runpack unpack'):   # aa_evals' copy of the module
        score.finalize(run)
    monkeypatch.setattr(PR, 'RUNS_ROOT', root)
    for flag in (['--score'], ['--stop'], ['--resubmit', '1'], []):
        with pytest.raises(SystemExit, match='packed run'):
            PR.main(['--bench', 'tb21', '--run-id', 'r1', *flag])
    assert not (run / 'STOP_WORKERS').exists()
    assert PR.status(run)['packed'] is True
    # --unpack restores the tree, then the command proceeds (here: --stop)
    PR.main(['--bench', 'tb21', '--run-id', 'r1', '--stop', '--unpack'])
    assert not runpack.is_packed(run) and (run / 'STOP_WORKERS').exists() and (run / 'queue' / 'items.txt').exists()


def test_scorer_refuses_a_code_copy_inside_a_packed_run(tmp_path):
    from aa_evals.common.pi_eval import score
    code_run = make_pi_run(tmp_path / 'runs' / 'tb21' / 'codehost')
    (code_run / 'code' / 'eval_q35').mkdir(parents=True)
    (code_run / 'code' / 'eval_q35' / 'queue_state.py').write_text('')
    pack(code_run)
    run = make_pi_run(tmp_path / 'runs' / 'tb21' / 'r2')
    cfg = json.loads((run / 'config.json').read_text())
    (run / 'config.json').write_text(json.dumps({**cfg, 'code': str(code_run / 'code')}))
    with pytest.raises(AR.PackedRunError, match='queue code'):
        score.rows(run)


def test_pi_eval_worker_refuses_and_hooks(tmp_path, monkeypatch):
    from aa_evals.common.pi_eval import score, worker as W
    run = make_pi_run(tmp_path / 'runs' / 'tb21' / 'r1')
    calls = []
    monkeypatch.setattr(score, 'finalize', lambda r: calls.append(('finalize', str(r))))
    monkeypatch.setattr(W.runpack, 'on_finish', lambda r, **k: calls.append(('on_finish', str(r))))

    async def nothing(self=None):
        return None
    monkeypatch.setattr(W.q35.Worker, 'main', nothing)
    w = object.__new__(W.PiEvalWorker)
    w.run, w.config, w.idle_exit_sec = run, {}, 0
    w.state = type('S', (), {'complete': lambda self: True})()
    w.refresh, w.keep_admission, w.exit_reason = (lambda: None), nothing, (lambda: None)
    asyncio.run(W.PiEvalWorker.main(w))
    assert calls == [('finalize', str(run)), ('on_finish', str(run))]
    pack(run)
    monkeypatch.setattr(sys, 'argv', ['worker', '--run', str(run)])
    with pytest.raises(SystemExit, match='packed run'):
        W.main()


def test_eval_q35_guards_and_hook(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / 'eval_q35'))
    import orchestrate
    import score as Q
    run = make_pi_run(tmp_path / 'eval_q35' / 'e1')
    (run / 'serve').mkdir()
    (run / 'serve' / 'COMPLETE').write_text('x\n')
    hooks = []
    monkeypatch.setattr(Q.runpack, 'on_finish', lambda r, **k: hooks.append(str(r)) or {'status': 'requested'})
    monkeypatch.setattr(sys, 'argv', ['score.py', str(run)])
    Q.main()
    assert hooks == [str(run)] and (run / 'scores.json').exists()
    pack(run)
    assert orchestrate.complete(run) and not (run / 'serve' / 'COMPLETE').exists()
    with pytest.raises(runpack.PackedRunError):
        Q.score(run)
    import submit
    monkeypatch.setattr(submit, 'ROOT', tmp_path / 'eval_q35')
    monkeypatch.setattr(sys, 'argv', ['submit.py', 'workers', '--name', 'e1'])
    with pytest.raises(SystemExit, match='packed run'):
        submit.main()


def test_gdpval_readers_and_guards(tmp_path, monkeypatch):
    pytest.importorskip('numpy')
    from aa_evals.gdpval import judge, run as G
    monkeypatch.setattr(G, 'RUNS', tmp_path / 'gdpval')
    run = tmp_path / 'gdpval' / 'g1'
    keys = []
    for t in ('a', 'b'):
        k = f'{t}__r0'
        keys.append(k)
        d = run / 'attempts' / k
        (d / 'render' / 'img').mkdir(parents=True)
        (d / 'outcome.json').write_text(json.dumps({'status': 'ok', 'end': 'finish'}))
        (d / 'render' / 'manifest.json').write_text(json.dumps({'files': [{'name': 'r.pdf', 'kind': 'pdf', 'size': 3,
                                                                           'text': f'text {t}', 'images': ['p1.png']}]}))
        (d / 'render' / 'img' / 'p1.png').write_bytes(b'\x89PNG' + t.encode())
    (run / 'config.json').write_text(json.dumps({'selection': {'task_ids': ['a', 'b']}, 'repeats': 1}))

    def read():
        return _norm({'outcomes': G.load_outcomes(run, keys), 'state': [G.attempt_state(run, k) for k in keys],
                      'judge': judge.side_content('A', run / 'attempts' / 'a__r0' / 'render', 4000, 2, {}, 'empty')})
    same_before_after(run, read)
    assert (run / 'attempts' / 'a__r0' / 'outcome.json').exists()   # gdpval family: outcomes stay loose
    for stage in ('work', 'judge', 'score'):
        with pytest.raises(SystemExit, match='packed run'):
            G.main(['--run-id', 'g1', '--stage', stage])


def test_runpack_alias_is_the_same_module_source():
    assert (REPO / 'aa_evals' / 'common' / 'runpack.py').read_bytes() == (REPO / 'tbshared' / 'runpack.py').read_bytes()
    assert AR.FAMILY_KEEP == runpack.FAMILY_KEEP


def test_dispatcher_lane_of_a_packed_run_is_done(tmp_path):
    from aa_evals.common.dispatch.dispatcher import PiLane
    run = make_pi_run(tmp_path / 'runs' / 'tb21' / 'r1')
    reg = {'name': 'tb21.r1', 'suite': 'tb21', 'run': str(run), 'kind': 'pi'}
    lane = PiLane(reg)
    pack(run)
    snap = lane.snapshot(1e10)
    assert snap['done'] and not snap['pending'] and snap['capacity'] == 0 and snap['in_flight'] == 0
    assert PiLane(reg).items == lane.items   # a lane registered after packing still loads


def test_eval_q35_rawpack_reads_raw_zip_inside_a_packed_run(tmp_path):
    """eval_q35 runs keep each attempt's Harbor tree in attempts/<key>/raw.zip (rawpack.py); packed whole (#706), the
    raw.zip is a member of _packed.zip and raw_root / locate / loose_view read it in place."""
    sys.path.insert(0, str(REPO / 'eval_q35'))
    import rawpack
    run = tmp_path / 'eval_q35' / 'e1'
    (run / 'queue' / 'done').mkdir(parents=True)
    (run / 'config.json').write_text('{}')
    att = run / 'attempts' / 'k__a0__r0'
    trial = att / 'raw' / 'k__a0__r0' / 'k__x'
    (trial / 'agent').mkdir(parents=True)
    (trial / 'result.json').write_text('{"reward": 1}')
    (trial / 'agent' / 'env_clock.json').write_text('{"env_sec": 3}')
    (att / 'harbor.log').write_text('log\n')
    outcome = rawpack.pack_attempt(att, {'key': 'k__a0__r0', 'trial_dir': str(trial)}, tmp_path / 'scratch')
    (att / 'outcome.json').write_text(json.dumps(outcome))
    rawpack._CACHE.clear()

    def read():
        root = rawpack.raw_root(att)
        loc = rawpack.locate(outcome['trial_dir'])
        with rawpack.loose_view(att) as view:
            files = sorted(str(p.relative_to(view)) for p in view.rglob('*') if p.is_file())
            res = (view / 'raw' / 'k__a0__r0' / 'k__x' / 'result.json').read_text()
        return [sorted(str(p) for p in root.glob('*/*/*.json')), loc.exists(), (loc / 'result.json').read_text(),
                files, res]
    out = same_before_after(run, read)
    assert out[1] and out[2] == '{"reward": 1}' and 'harbor.log' in out[3]
