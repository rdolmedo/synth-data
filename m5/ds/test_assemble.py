"""m5/ds/assemble.py (needs numpy + the frozen renderer on /data: the qwen35sft interpreter)."""
from pathlib import Path

import pytest


def _eq(a, b):
    assert a == b, (a, b)


def test_assemble_task_order_file():   # ds-e50: GDPval past the m5ds order; val tasks refused
    import tempfile
    from unittest import mock
    from m5.ds import assemble
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'order.txt'
        f.write_text('gdpm5-000002\ngdpm5-000001\n')
        _eq(assemble.task_order('gdpval', f), ['gdpval:gdpm5-000002', 'gdpval:gdpm5-000001'])
        (Path(d) / 'pool' / 'gdpval').mkdir(parents=True)
        (Path(d) / 'pool' / 'gdpval' / 'index.jsonl').write_text('')
        val = [(0, {'group': 'gdpval:gdpm5-000009'})]
        with mock.patch.object(assemble, 'val_rows', lambda s: val):
            p = assemble.plan('full', {}, ['gdpval'], Path(d) / 'pool', f)
            _eq((p['gdpval']['tasks_listed'], p['gdpval']['tasks']), (2, 0))
            f.write_text('gdpm5-000001\ngdpm5-000009\n')
            with pytest.raises(AssertionError):   # a val task in the order
                assemble.plan('full', {}, ['gdpval'], Path(d) / 'pool', f)
            with pytest.raises(AssertionError):   # one source only
                assemble.plan('full', {}, ['gdpval', 'critpt'], Path(d) / 'pool', f)
        f.write_text('gdpm5-000001\ngdpm5-000001\n')
        with pytest.raises(AssertionError):   # duplicate ids
            assemble.task_order('gdpval', f)
        f.write_text('gdpval:gdpm5-000001\n')
        with pytest.raises(AssertionError):   # ids carry no prefix
            assemble.task_order('gdpval', f)
        with pytest.raises(AssertionError):   # TB / single-turn orders are not txt id lists
            assemble.task_order('tb', f)


def test_assemble_task_order_selects_in_file_order():   # M=2 tasks in the file's order; the budget cut is a prefix
    import tempfile
    from unittest import mock
    from m5.ds import assemble
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'order.txt'
        f.write_text('gdpm5-000003\ngdpm5-000001\ngdpm5-000002\n')
        rows = [{'id': f'gdpval:ds/w/{t}__a{k}__r0', 'group': f'gdpval:{t}', 'kind': 'pi', 'trace': k + 1,
                 'n_tokens': 100, 'n_loss': 50} for t in ('gdpm5-000001', 'gdpm5-000002', 'gdpm5-000003') for k in (0, 1)
                if not (t == 'gdpm5-000002' and k == 1)]   # 000002 has one trace: not M=2
        (Path(d) / 'pool' / 'gdpval').mkdir(parents=True)
        (Path(d) / 'pool' / 'gdpval' / 'index.jsonl').write_text(''.join(__import__('json').dumps(r) + '\n' for r in rows))
        with mock.patch.object(assemble, 'val_rows', lambda s: []):
            p = assemble.plan('full', {}, ['gdpval'], Path(d) / 'pool', f)['gdpval']
            _eq(p['groups'], ['gdpval:gdpm5-000003', 'gdpval:gdpm5-000001'])
            _eq((p['tasks_m2'], p['dropped'], p['unique_tokens']), (2, {'not_m2': 1}, 400))
            p = assemble.plan(2 * 200, {}, ['gdpval'], Path(d) / 'pool', f)['gdpval']   # D/E = 200 unique: the first task
            _eq(p['groups'], ['gdpval:gdpm5-000003'])
