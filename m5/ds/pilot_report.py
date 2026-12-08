"""Pilot report: per source, DeepSeek traces vs Super's traces of the same tasks (m5l2-full records), and the
generation cost.

  * finish behaviour: warned share (cut at the train cap), natural finish among warned, finishing attempts used,
    early warnings (DeepSeek's native limit before the Super count reached the cap), drops by reason;
  * Pi: infrastructure failures by reason, end states (wall cap, context limit), malformed / unparseable turns,
    truncated tool calls, discarded wire responses;
  * lengths in student (Snowball) tokens: tokens and loss tokens per trace, DeepSeek vs Super (first + second traces
    of the same task groups);
  * generated DeepSeek tokens per task (completion tokens, every call incl. discarded retries and clipped overshoot).

  python -m m5.ds.pilot_report --pool-root pilot/pool --gen-root pilot/gen --runs-root pilot/runs --out pilot/report.json
"""
import argparse
import collections
import csv
import glob
import json
from pathlib import Path
import statistics
import sys
import tarfile

from m5.ds.common import FLAT, M5L2, PI, ROOT
from tbshared import runpack   # finished runs may be packed (#706): attempts read from their zip


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def super_rows(groups):
    csv.field_size_limit(sys.maxsize)
    out = collections.defaultdict(list)
    for r in csv.DictReader((M5L2 / 'sequences.csv').open()):
        if r['split'] == 'train' and r['group'] in groups:
            out[r['group']].append((int(r['n_tokens']), int(r['n_train_tokens'])))
    return out


def flat_gen(gen_root, suite):
    st, toks = collections.Counter(), collections.defaultdict(int)
    for f in glob.glob(str(gen_root / suite / 'flat' / '*.jsonl')):
        for line in open(f):
            r = json.loads(line)
            st['traces'] += 1
            st['cut'] += r['cut']
            st['early_warning'] += bool(r.get('early_warning'))
            st['near_window_bound'] += bool(r.get('near_window_bound'))
            if r['cut']:
                st['attempts'] += len(r['finishing'])
                st['natural'] += r['finishing'][r['chosen']]['natural']
            toks[r['group']] += sum(u.get('completion_tokens') or 0 for u in r.get('usage') or [])
            st['seconds'] += r.get('seconds') or 0
    return st, toks


def pi_gen(runs_root, suite):
    st, toks, infra, ends = collections.Counter(), collections.defaultdict(int), collections.Counter(), collections.Counter()
    for att in runpack.glob(str(runs_root / f'm5ds_{suite}' / '*' / 'attempts' / '*')):
        att = Path(att)
        task = att.name.rsplit('__a', 1)[0]
        st['attempts'] += 1
        try:
            o = json.loads(runpack.read_bytes(att / 'outcome.json'))
        except (OSError, ValueError):
            st['no_outcome'] += 1
            continue
        if o.get('infrastructure_failure'):
            infra[o.get('infrastructure_reason') or o.get('error_type') or 'unknown'] += 1
        s = o.get('stats') or {}
        ends[s.get('end_state') or 'none'] += 1
        st['context_limit'] += bool(s.get('context_limit'))
        st['agent_sec'] += float(s.get('agent_sec') or s.get('model_sec') or 0) if isinstance(s.get('agent_sec') or 0, (int, float)) else 0
        tar = att / 'trial.tar.gz'
        if not runpack.exists(tar):
            continue
        try:
            with runpack.open_tar(tar) as tf:
                m = [x for x in tf.getmembers() if x.name.endswith('pi-cont16k/response-budget-wire.jsonl')]
                if not m:
                    st['no_wire'] += 1
                    continue
                for line in tf.extractfile(m[-1]).read().splitlines():
                    try:
                        w = json.loads(line)
                    except ValueError:
                        continue
                    if 'turn' in w and 'response' in w:
                        acc = w.get('accounting') or {}
                        toks[task] += int(acc.get('native_tokens') or (w['response'].get('usage') or {}).get('completion_tokens') or 0)
                        st['wire_turns'] += 1
                        st['truncated_tool_call'] += bool(acc.get('truncated_tool_call'))
                        st['clipped'] += bool(w.get('clipped'))
        except (OSError, tarfile.TarError, EOFError):
            st['unreadable_tar'] += 1
    return st, toks, infra, ends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool-root', default=str(ROOT / 'pilot' / 'pool'))
    ap.add_argument('--gen-root', default=str(ROOT / 'pilot' / 'gen'))
    ap.add_argument('--runs-root', default=str(ROOT / 'pilot' / 'runs'))
    ap.add_argument('--records-root', default=str(ROOT / 'pilot' / 'records'))
    ap.add_argument('--out', default=str(ROOT / 'pilot' / 'report.json'))
    a = ap.parse_args()
    report = {}
    for suite in FLAT + PI:
        idx = Path(a.pool_root) / suite / 'index.jsonl'
        if not idx.exists():
            continue
        rows = [json.loads(l) for l in idx.open()]
        groups = {r['group'] for r in rows}
        sup = super_rows(groups)
        stats = json.loads((Path(a.records_root) / ('flat' if suite in FLAT else 'pi') / f'{suite}.stats.json').read_text())
        rep = {'groups': len(groups), 'records': len(rows), 'record_stats': stats,
               'warned': sum(bool(r['meta'].get('cut') or r['meta'].get('warned')) for r in rows),
               'warned_natural': sum(bool((r['meta'].get('cut') or r['meta'].get('warned')) and r['meta'].get('natural')) for r in rows)}
        ds_tok = [r['n_tokens'] for r in rows]
        ds_loss = [r['n_loss'] for r in rows]
        su_tok = [t for g in groups for t, _ in sup.get(g, [])]
        su_loss = [l for g in groups for _, l in sup.get(g, [])]
        per_task_ds, n_ds = collections.Counter(), collections.Counter()
        for r in rows:
            per_task_ds[r['group']] += r['n_tokens']
            n_ds[r['group']] += 1
        # complete tasks only (as many DeepSeek records as Super's: both traces; SciCode: every step x 2 can differ)
        full = [g for g in groups if suite == 'scicode' or n_ds[g] == len(sup.get(g, []))]
        per_task_ds = {g: per_task_ds[g] for g in full}
        per_task_su = {g: sum(t for t, _ in sup.get(g, [])) for g in full}
        rep['tokens'] = {'ds_mean': statistics.mean(ds_tok), 'ds_p50': q(ds_tok, .5), 'ds_p90': q(ds_tok, .9),
                         'super_mean': statistics.mean(su_tok) if su_tok else None, 'super_p50': q(su_tok, .5),
                         'super_p90': q(su_tok, .9),
                         'ds_loss_mean': statistics.mean(ds_loss), 'super_loss_mean': statistics.mean(su_loss) if su_loss else None,
                         'ds_per_task': statistics.mean(per_task_ds.values()),
                         'super_per_task': statistics.mean(per_task_su.values()),
                         'ratio_per_task': statistics.mean(per_task_ds.values()) / max(1, statistics.mean(per_task_su.values())),
                         'ratio_per_trace': statistics.mean(ds_tok) / max(1, statistics.mean(su_tok)) if su_tok else None,
                         'complete_tasks': len(full)}
        if suite in FLAT:
            st, toks = flat_gen(Path(a.gen_root), suite)
            rep['gen'] = dict(st)
        else:
            st, toks, infra, ends = pi_gen(Path(a.runs_root), suite)
            rep['gen'] = dict(st)
            rep['infra'] = dict(infra)
            rep['end_states'] = dict(ends)
        rep['ds_generated_per_task'] = statistics.mean(toks.values()) if toks else None
        rep['ds_generated_total'] = sum(toks.values())
        report[suite] = rep
        print(suite, json.dumps({k: rep[k] for k in ('groups', 'records', 'warned', 'warned_natural', 'tokens',
                                                     'ds_generated_per_task')}), flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
