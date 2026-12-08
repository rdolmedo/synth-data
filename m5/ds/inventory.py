"""Task inventory: exactly the train tasks of m5l2-full (decontaminated, M=2 enforced, budget full), per source, in
assemble.py's order (M5 sources: sha256('0:<group>'); TB: the TB ladder order /data/aai/m5/ladder/tb/tasks.txt).
Val tasks are not listed (they stay Super's val records). Writes /data/aai/m5ds/tasks/:

  <flat suite>.jsonl   {rid, group, messages}: the first trace's prompt (assistant turns stripped), as t2/gen_flat.py
  scicode.jsonl        {problem_id, group, spec, steps}: the chain spec (production gen/specs.jsonl) and the step
                       numbers m5l2-full trained for that chain; step 1's rebuilt prompt is checked against the export
  <pi suite>.txt       task ids (AB/GDPval/CritPt/TB-Sci-lite: all in t2/<suite>/bundle.tar; TB: ids of its stream)
  pilot/<source>.*     the first N tasks of each list (a uniform sample: the order is a hash)
  summary.json         counts per source, cross-checked against m5l2-full's manifest

  python -m m5.ds.inventory [--pilot 100]
"""
import argparse
import collections
import csv
import glob
import gzip
import json
import sys
import tarfile

from m5.ds.common import L, M5L2, TASKS, V, FLAT, PI, order_key

EXPORT = {'omniscience': '/data/aai/m5/omniscience/export/330m', 'gdppdf': '/data/aai/m5/gdppdf/export',
          'hle': '/data/aai/m5/hle/export', 'scicode': '/data/aai/m5/scicode/production/export-330m'}
# chain specs: production, plus the v2 pilot's (its 'synv*' chains are in the 330M export)
SPECS = ('/data/aai/m5/scicode/pilot/v2/gen/specs.jsonl', '/data/aai/m5/scicode/production/gen/specs.jsonl')


def selected():
    """source -> {group: [first-trace train record ids]} of m5l2-full (second traces '#t2' and resamples excluded)."""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    csv.field_size_limit(sys.maxsize)
    for r in csv.DictReader((M5L2 / 'sequences.csv').open()):
        if r['split'] != 'train' or '#' in r['id'] or r['id'].startswith(f"{r['arm']}:t2/"):
            continue   # second traces (flat '#t2', Pi '<suite>:t2/...', resamples '#resample')
        out[r['arm']][r['group']].append(r['id'])
    return out


def flat_prompts(suite, want):
    """rid -> (group, messages) for the wanted record ids (t2/gen_flat.py records(): export order, '#n' duplicates)."""
    files = sorted(glob.glob(EXPORT[suite] + '/trajectories-*.jsonl.gz')) or sorted(glob.glob(EXPORT[suite] + '/traces-*.jsonl.gz'))
    seen, out = collections.Counter(), {}
    for f in files:
        for line in gzip.open(f, 'rt'):
            x = json.loads(line)
            rid = f"{suite}:{x.get('trial') or x['task']}"
            seen[rid] += 1
            if seen[rid] > 1:
                rid = f'{rid}#{seen[rid] - 1}'
            if rid not in want:
                continue
            msgs = [{k: m[k] for k in ('role', 'content') if m.get(k) is not None} for m in x['messages']]
            while msgs and msgs[-1]['role'] == 'assistant':
                msgs.pop()
            out[rid] = (f"{suite}:{x['task']}", msgs)
    return out


def scicode_rows(groups):
    from aa_evals.scicode import prompts
    from m5.scicode.traces import to_problem
    specs = {}
    for f in SPECS:
        for line in open(f):
            s = json.loads(line)
            specs[s['problem_id']] = s   # the last row per problem (a regenerated spec replaces the earlier draw)
    first = {}   # problem -> the export's step-1 prompt (check that the spec rebuilds Super's prompt)
    for f in sorted(glob.glob(EXPORT['scicode'] + '/traces-*.jsonl.gz')):
        for line in gzip.open(f, 'rt'):
            x = json.loads(line)
            if int(x['step']) == 1 and f"scicode:{x['task']}" in groups:
                first[x['task']] = x['messages'][0]['content']
    rows, bad = [], collections.Counter()
    for g, ids in groups.items():
        pid = g.split(':', 1)[1]
        steps = sorted(int(i.rsplit('.', 1)[1]) for i in ids)
        spec = specs.get(pid)
        if spec is None:
            bad['no_spec'] += 1
            continue
        if pid in first:
            p1 = prompts.build_prompt(to_problem(spec), 0, [], with_background=False)
            bad['step1_prompt_mismatch' if p1 != first[pid] else 'step1_prompt_ok'] += 1
        else:
            bad['step1_not_in_export'] += 1
        rows.append({'problem_id': pid, 'group': g, 'n_steps': len(spec['sub_steps']), 'steps': steps, 'spec': spec})
    return rows, dict(bad)


def bundle_tasks(suite):
    with tarfile.open(L / 't2' / suite / 'bundle.tar') as tf:
        return {m.name.split('/')[1] for m in tf.getmembers() if m.name.startswith('tasks/') and m.name.count('/') >= 1
                and m.name.split('/')[1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', type=int, default=100)
    a = ap.parse_args()
    TASKS.mkdir(parents=True, exist_ok=True)
    (TASKS / 'pilot').mkdir(exist_ok=True)
    sel = selected()
    manifest = json.loads((M5L2 / 'manifest.json').read_text())['sources']
    summary = {}
    for suite in FLAT + PI:
        groups = sel[suite]
        assert len(groups) == manifest[suite]['tasks'], (suite, len(groups), manifest[suite]['tasks'])
        if suite == 'tb':
            order = [g for g in (L / 'tb' / 'tasks.txt').read_text().split() if g in groups]
        else:
            order = sorted(groups, key=order_key)
        assert len(order) == len(groups), suite
        s = {'tasks': len(order), 'first_trace_records': sum(len(v) for v in groups.values())}
        if suite in ('omniscience', 'gdppdf', 'hle'):
            want = {i for g in order for i in groups[g]}
            P = flat_prompts(suite, want)
            missing = want - set(P)
            assert not missing, (suite, len(missing), sorted(missing)[:5])
            rows = [{'rid': i, 'group': g, 'messages': P[i][1]} for g in order for i in sorted(groups[g])]
            assert all(P[r['rid']][0] == r['group'] for r in rows), suite
            body = [json.dumps(r, ensure_ascii=False) + '\n' for r in rows]
            (TASKS / f'{suite}.jsonl').write_text(''.join(body))
            pg = set(order[:a.pilot])
            (TASKS / 'pilot' / f'{suite}.jsonl').write_text(''.join(b for r, b in zip(rows, body) if r['group'] in pg))
            s['records'] = len(rows)
        elif suite == 'scicode':
            rows, checks = scicode_rows(groups)
            by = {r['group']: r for r in rows}
            rows = [by[g] for g in order if g in by]
            body = [json.dumps(r, ensure_ascii=False) + '\n' for r in rows]
            (TASKS / 'scicode.jsonl').write_text(''.join(body))
            (TASKS / 'pilot' / 'scicode.jsonl').write_text(''.join(body[:a.pilot]))
            s.update(chains=len(rows), checks=checks, steps_trained=sum(len(r['steps']) for r in rows),
                     steps_in_specs=sum(r['n_steps'] for r in rows))
        else:
            ids = [g.split(':', 1)[1] if ':' in g else g for g in order]
            if suite != 'tb':
                inb = bundle_tasks(suite)
                miss = [t for t in ids if t not in inb]
                assert not miss, (suite, len(miss), miss[:3])
            (TASKS / f'{suite}.txt').write_text('\n'.join(ids) + '\n')
            (TASKS / 'pilot' / f'{suite}.txt').write_text('\n'.join(ids[:a.pilot]) + '\n')
        summary[suite] = s
        print(suite, json.dumps(s), flush=True)
    (TASKS / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
