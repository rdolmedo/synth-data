"""m5ds-* SFT datasets: the M5 mixture with DeepSeek's traces in place of Super's, assembled as m5l2-* were
(m5/ladder_sft/assemble.py): equal shares across the 9 sources, M=2 traces per task, E=2 = the trainer's --epochs,
nested task subsets by budget, decontamination exclusions, the same student tokenizer / chat template / packer
(sft_qwen35/data.py write_dataset at c9fed372 = tag aai-open-sft-v0-build).

  * Tasks: exactly m5l2-full's train task groups per source, in its order (tasks/<source>.*: M5 sources
    sha256('0:<group>'), TB its ladder order); decon_v2_exclude.json is already applied there (re-checked here).
  * Train records: pool/<source> (m5.ds.pool): both DeepSeek traces of a task (flat ids #ds1/#ds2; Pi attempts
    __a0/__a1), a Pi trace's finishing resample (kind fin_pi) replacing it. SciCode: two traces per step.
  * M=2 (user 11-17): a task is kept only with both traces (SciCode: both traces of every step that has a trace-1
    record); tasks without are dropped before the budget cut, so the budget is met by the number of tasks.
  * Val: Super's val records of m5l2-full, byte for byte (W-3b / S-3b / ib-6p0b), in every budget (BPB sets).
  * Budget D SFT tokens: per source the prefix of its task order whose unique train tokens are closest to D/(E x 9);
    'full' = all tasks.

  python -m m5.ds.assemble --budget full --name m5ds-full [--dry-run]
"""
import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path[:0] = ['/data/aai/m5/ladder/sft']   # render.py (frozen renderer + data.write_dataset at c9fed372)
import render as RD   # noqa: E402
from data import write_dataset   # noqa: E402

from m5.ds.common import FLAT, PI, ROOT, TASKS, L, M5L2   # noqa: E402

V = Path('/data/aai/m5/validation/data')
IB = Path('/data/aai/grug-b200/snowflake/tb/intermediate/data/ib-6p0b')
FIRST = {'gdpval': V / 'W-3b', 'gdppdf': V / 'W-3b', 'omniscience': V / 'W-3b',
         'critpt': V / 'S-3b', 'hle': V / 'S-3b', 'scicode': V / 'S-3b', 'tbsci_lite': V / 'S-3b', 'tb': IB}
SOURCES = list(FIRST)
E, PACK_LEN = 2, 131072
EXCLUDE = Path(__file__).resolve().parents[1] / 'ladder_sft' / 'decon_v2_exclude.json'


def task_order(suite, order_file=None):
    if order_file:   # ds-e50: GDPval past the m5ds order (the order + extra tasks), ids as in tasks/<suite>.txt
        assert suite not in ('tb', 'scicode', 'omniscience', 'gdppdf', 'hle'), (suite, '--task-order: txt-ordered Pi sources only')
        ids = [t for t in Path(order_file).read_text().split() if t]
        assert len(ids) == len(set(ids)), (order_file, 'duplicate task ids')
        assert not any(':' in t for t in ids), (order_file, 'ids without the source prefix, as in tasks/<source>.txt')
        return [f'{suite}:{t}' for t in ids]
    if suite in ('omniscience', 'gdppdf', 'hle'):
        seen, out = set(), []
        for line in (TASKS / f'{suite}.jsonl').open():
            g = json.loads(line)['group']
            if g not in seen:
                seen.add(g)
                out.append(g)
        return out
    if suite == 'scicode':
        return [json.loads(l)['group'] for l in (TASKS / 'scicode.jsonl').open()]
    ids = (TASKS / f'{suite}.txt').read_text().split()
    return ids if suite == 'tb' else [f'{suite}:{t}' for t in ids]


def val_rows(suite):
    """[(row index, row)] of Super's val records of this source in its first-trace dataset."""
    out = []
    for i, r in enumerate(csv.DictReader((FIRST[suite] / 'sequences.csv').open())):
        if r['split'] != 'val':
            continue
        if suite == 'tb' or r['arm'] == suite:
            out.append((i, {**r, 'arm': suite}))
    return out


def plan(budget, exclude, sources=None, pool_root=None, order_file=None):
    """Per source the selection; `sources` (default all 9) also sets the equal share D/(E x len(sources)), `pool_root`
    a pool other than ROOT/pool (ds-e75: the effort-75 GDPval pool), `order_file` the task order of a single source
    other than tasks/<source>.txt (ds-e50: the m5ds order followed by the extra tasks); its tasks must not be val tasks."""
    sources = sources or SOURCES
    assert set(sources) <= set(SOURCES), ('unknown sources', sorted(set(sources) - set(SOURCES)))
    pool_root = Path(pool_root or ROOT / 'pool')
    assert not order_file or len(sources) == 1, ('--task-order needs exactly one source', sources)
    out = {}
    for suite in sources:
        excl = set(exclude.get(suite, ()))
        order = task_order(suite, order_file)
        assert not any((g.split(':', 1)[-1]) in excl for g in order), (suite, 'excluded task in the inventory')
        if order_file:   # a val task would be trained on and scored (tasks/<source>.txt holds train tasks only)
            vg = {r['group'] for _, r in val_rows(suite)}
            assert not vg & set(order), (suite, 'val tasks in --task-order', sorted(vg & set(order))[:5])
        p = pool_root / suite / 'index.jsonl'
        pool = [json.loads(l) for l in p.open()] if p.exists() else []
        fin = {q['replaces']: k for k, q in enumerate(pool) if q['kind'] == 'fin_pi' and q.get('replaces')}
        by = collections.defaultdict(dict)   # group -> {(step, trace): pool index}
        for k, q in enumerate(pool):
            if q['kind'] == 'fin_pi':
                continue
            step = q['id'].split('#')[0] if suite == 'scicode' else ''
            by[q['group']][(step, q['trace'])] = fin.get(q['id'], k)
        keep, dropped = [], collections.Counter()
        if suite == 'scicode':   # every step of the chain generated by trace 1 (kept, or dropped for content) and coherent
            n_steps = {json.loads(l)['group']: json.loads(l)['n_steps'] for l in (TASKS / 'scicode.jsonl').open()}
            gen1, incoherent = collections.defaultdict(set), set()
            for q in pool:
                if q['trace'] == 1:
                    gen1[q['group']].add(q['id'].split('#')[0])
            dp = ROOT / 'records' / 'flat' / 'scicode.drops.jsonl'
            for line in (dp.open() if dp.exists() else []):
                d = json.loads(line)
                if d['drop'] == 'chain_incoherent':
                    incoherent.add(d['group'])
                elif d['trace'] == 1:
                    gen1[d['group']].add(d['id'].split('#')[0])
        for g in order:
            got = by.get(g, {})
            steps = {s for s, t in got if t == 1}
            if suite == 'scicode':
                ok = bool(steps) and all((s, 2) in got for s in steps)
                if ok and (g in incoherent or len(gen1[g]) != n_steps[g]):
                    ok = False
                    dropped['chain_incomplete'] += 1
                    continue
            else:
                ok = ('', 1) in got and ('', 2) in got
            if ok:
                keep.append(g)
            else:
                dropped['no_trace' if not got else 'not_m2'] += 1
        tok = {g: sum(pool[k]['n_tokens'] for (s, t), k in by[g].items()
                      if suite != 'scicode' or s in {s1 for s1, t1 in by[g] if t1 == 1}) for g in keep}
        cums = np.cumsum([tok[g] for g in keep]) if keep else np.zeros(1)
        if budget == 'full':
            n = len(keep)
        else:
            n = min(len(keep), int(np.argmin(np.abs(cums - float(budget) / E / len(sources)))) + 1)
        sel = keep[:n]
        rows = []
        for g in sel:
            steps = {s for s, t in by[g] if t == 1}
            rows += [k for (s, t), k in sorted(by[g].items()) if suite != 'scicode' or s in steps]
        out[suite] = {'pool': pool, 'pool_root': pool_root, 'rows': rows, 'groups': sel, 'val': val_rows(suite),
                      'tasks_listed': len(order), 'tasks_m2': len(keep), 'dropped': dict(dropped), 'tasks': len(sel),
                      'train_records': len(rows), 'finishing_replacements': sum(1 for k in rows if pool[k]['kind'] == 'fin_pi'),
                      'unique_tokens': int(cums[n - 1]) if n else 0,
                      'loss_tokens': int(sum(pool[k]['n_loss'] for k in rows))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', required=True, help="SFT tokens at E=2 (e.g. 3e9) or 'full'")
    ap.add_argument('--name', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sources', default='', help='comma list (default all 9; the share is D/(E x n sources))')
    ap.add_argument('--pool-root', default='', help='pool dir other than ROOT/pool')
    ap.add_argument('--note', default='', help='free text recorded in the dataset meta (e.g. the teacher effort)')
    ap.add_argument('--task-order', default='', help='one source only: task ids file in place of tasks/<source>.txt')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    exclude = json.loads(EXCLUDE.read_text())
    P = plan(a.budget, exclude, [s for s in a.sources.split(',') if s] or None, a.pool_root or None, a.task_order or None)
    keys = ('tasks_listed', 'tasks_m2', 'dropped', 'tasks', 'train_records', 'finishing_replacements', 'unique_tokens',
            'loss_tokens')
    summary = {s: {k: p[k] for k in keys} | {'val_records': len(p['val'])} for s, p in P.items()}
    ref = json.loads((M5L2 / 'manifest.json').read_text())['sources']
    for s in summary:
        summary[s]['m5l2_full_unique_tokens'] = ref[s]['unique_tokens']
        summary[s]['vs_m5l2_full'] = round(summary[s]['unique_tokens'] / ref[s]['unique_tokens'] - 1, 4)
    total = sum(p['unique_tokens'] for p in P.values())
    ref_total = sum(ref[s]['unique_tokens'] for s in summary)   # the selected sources' (all 9 by default)
    head = {'budget': a.budget, 'unique_tokens': total, 'sft_tokens_at_E2': total * E, 'm5l2_full_unique_tokens': ref_total,
            'vs_m5l2_full': round(total / ref_total - 1, 4), 'sources': summary}
    print(json.dumps(head, indent=1), flush=True)
    for s, p in P.items():
        if a.budget != 'full' and p['tasks'] == p['tasks_m2'] and p['unique_tokens'] < 0.98 * float(a.budget) / E / len(P):
            print(f'WARNING {s}: every M=2 task taken, {p["unique_tokens"]} unique < the share '
                  f'{float(a.budget) / E / len(P):.0f}', file=sys.stderr, flush=True)
    if a.dry_run:
        return
    final = ROOT / 'data' / a.name
    assert not (final / 'COMPLETE.json').exists(), final
    out = Path(os.environ.get('_CONDOR_SCRATCH_DIR') or tempfile.mkdtemp(dir='/tmp')) / f'assemble-{a.name}'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    records, results, verify = [], [], []
    for suite, p in P.items():
        d = FIRST[suite]
        tok = np.load(d / 'tokens.npy', mmap_mode='r')
        msk = np.load(d / 'loss_mask.npy', mmap_mode='r')
        offs = np.load(d / 'seq_offsets.npy', mmap_mode='r')
        for i, r in p['val']:
            lo, hi = int(offs[i]), int(offs[i + 1])
            records.append({'id': r['id'], 'group': r['group'], 'arm': suite, 'split': 'val', 'source': 'super_val'})
            results.append({'ids': np.array(tok[lo:hi]), 'mask': np.array(msk[lo:hi]), 'n_full': int(r['n_tokens_full']),
                            'n_turns': int(r['n_turns']), 'kept_turns': int(r['kept_turns']),
                            'truncated': r['truncated'] == 'True', 'special_in_text': int(r['special_in_text']),
                            'prefix_checked': 0, 'history_retok_turns': 0, 'empty_reasoning_turns': 0})
            verify.append((len(results) - 1, d, i))
        if p['rows']:
            ptok = np.load(p['pool_root'] / suite / 'tokens.npy', mmap_mode='r')
            pmsk = np.load(p['pool_root'] / suite / 'mask.npy', mmap_mode='r')
            poff = np.load(p['pool_root'] / suite / 'offsets.npy', mmap_mode='r')
        for k in p['rows']:
            q = p['pool'][k]
            lo, hi = int(poff[k]), int(poff[k + 1])
            records.append({'id': q['id'], 'group': q['group'], 'arm': suite, 'split': 'train',
                            'source': f"ds_trace{q['trace']}" + ('_fin' if q['kind'] == 'fin_pi' else '')})
            results.append({'ids': np.array(ptok[lo:hi]), 'mask': np.array(pmsk[lo:hi]), 'n_full': q['n_full'],
                            'n_turns': q['n_turns'], 'kept_turns': q['kept_turns'], 'truncated': q['truncated'],
                            'special_in_text': q['special_in_text'], 'prefix_checked': 0, 'history_retok_turns': 0,
                            'empty_reasoning_turns': 0})
        print(suite, 'collected', len(records), round(time.time() - t0), 's', flush=True)
    for r in results:
        assert len(r['ids']) <= PACK_LEN + 1, 'record longer than the pack'
    meta = {'source': 'm5ds (DeepSeek-teacher replication of m5l2)', 'teacher': 'deepseek-v41-flash-1017',
            'budget': a.budget, 'seed': a.seed, 'exclude': str(EXCLUDE), 'm2_only': True, 'epochs_intended': E,
            'sources': summary, 'val': 'Super val records of m5l2-full (byte for byte)', 'pool': str(a.pool_root or ROOT / 'pool'),
            'template': RD.B.TEMPLATE, 'tokenizer': RD.B.TOKENIZER}
    if a.note:
        meta['note'] = a.note
    if a.task_order:
        meta['task_order'] = {'file': str(Path(a.task_order).resolve()),
                              'sha256': hashlib.sha256(Path(a.task_order).read_bytes()).hexdigest()}
    R = RD.renderer()
    stats = write_dataset(out, records, results, PACK_LEN, R.tok, meta, seed=a.seed)
    nt, nm, no = (np.load(out / f, mmap_mode='r') for f in ('tokens.npy', 'loss_mask.npy', 'seq_offsets.npy'))
    cache = {}
    for j, d, i in verify:
        if d not in cache:
            cache[d] = tuple(np.load(d / f, mmap_mode='r') for f in ('tokens.npy', 'loss_mask.npy', 'seq_offsets.npy'))
        t, m, o = cache[d]
        assert np.array_equal(nt[no[j]:no[j + 1]], t[o[i]:o[i + 1]]) and np.array_equal(nm[no[j]:no[j + 1]], m[o[i]:o[i + 1]])
    by = collections.Counter((r['arm'], r['split'], r['source']) for r in records)
    (out / 'manifest.json').write_text(json.dumps({**head, 'records': {'|'.join(k): v for k, v in sorted(by.items())},
                                                   'builder': str(Path(__file__).resolve())}, indent=1))
    part = final.with_name(final.name + '.partial')
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    for f in sorted(out.iterdir()):
        if f.stat().st_size > 1 << 20:
            subprocess.run(['dd', f'if={f}', f'of={part / f.name}', 'bs=64M', 'oflag=direct', 'conv=fsync', 'status=none'], check=True)
        else:
            shutil.copyfile(f, part / f.name)
        assert (part / f.name).stat().st_size == f.stat().st_size, f
    if final.exists():
        shutil.rmtree(final)
    part.rename(final)
    shutil.rmtree(out, ignore_errors=True)
    (final / 'COMPLETE.json').write_text(json.dumps({'val_records_verified': len(verify),
                                                     'train_packs': stats['packs']['train']['n_packs'],
                                                     'elapsed_s': round(time.time() - t0)}, indent=1))
    print('DONE', final, stats['packs'], flush=True)


if __name__ == '__main__':
    main()
