"""Export IMO-Bench synth traces (gen_traces.py output) to m5ds-format records, count unique Snowball tokens with the
frozen renderer, and run the final contamination gate.

Run with the qwen35sft venv (transformers):
  /data/aai/venvs/qwen35sft/bin/python -I export.py --traces DIR[,DIR...] --head imo_answer --out records/ [--workers 16]

Records: m5.ds.records._flat_one of the frozen checkout, unchanged (the single-turn rules: a natural finish is one
assistant message; a warned trace is phase 1 cut + CUT/notice user turns + the chosen finishing attempt, cut spans
train; an unfinished trace is kept with its last attempt; drops only for an errored phase 1, credential-like text or a
canary). Ids '<head>:<pool id>#ds<k>', group '<head>:<pool id>', arm = head, split 'val' for ~1% of groups (hash).
meta adds the seed labels (category, level, form, source, quota cell, plan index) and the Snowball token counts.

Contamination gate: every record's problem is compared with the 460 IMO-Bench problems by word 13-gram overlap
(lower-cased, LaTeX-stripped alphanumeric tokens); a record sharing any 13-gram with a test item is written to
OUT/<head>.gate_hits.jsonl for the same-problem judge (decontam_judge.py) and left out of the records file.
After the judge: pool ids it cleared (decontam/gate_cleared.txt) pass the gate; ids it blocked are in
decontam/blocked.json and are dropped ('blocked'), as are ids in --blocked-extra (the v2 check, decontam/v2/).
Train slice: train records sorted by plan index (a random order over all planned traces), cumulative Snowball tokens
up to --slice (330M) -> OUT/<head>.select_train_330m.txt (record ids).
Outputs: OUT/<head>.jsonl, OUT/<head>.stats.json, OUT/<head>.drops.jsonl, OUT/<head>.gate_hits.jsonl,
OUT/<head>.select_train_330m.txt.
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys

FROZEN = '/data/aai/imobench-synth/code/frozen-d4cf1bcf'
ROOT = '/data/aai/imobench-synth'
sys.path[:0] = [FROZEN]
sys.path.append('/data/aai/m5/ladder/sft')
STATE = {}
N = 13


def toks(text):
    t = re.sub(r'\\[A-Za-z]+', ' ', text.lower())
    return re.findall(r'[a-z0-9]+', t)


def grams(text):
    w = toks(text)
    return {' '.join(w[i:i + N]) for i in range(len(w) - N + 1)}


def init(test_grams, cleared, blocked):
    from m5.ds import records as REC   # before render: render's path setup shadows the frozen m5 package
    import render as RD
    STATE.update(RD=RD, rend=RD.renderer(), REC=REC, test=test_grams, cleared=cleared, blocked=blocked)


def one(line, head):
    try:
        r = json.loads(line)
    except ValueError:
        return None
    REC, RD = STATE['REC'], STATE['RD']
    meta = r.get('meta') or {}
    rid, k = r['source_record'], r['trace']
    out = list(REC._flat_one(r, head))[0]
    gid = f'{head}:{rid}'
    split = 'val' if int(hashlib.sha1(gid.encode()).hexdigest(), 16) % 100 == 0 else 'train'
    out.update(id=f'{gid}#ds{k}', group=gid, arm=head, split=split)
    if 'drop' in out:
        return {'drop': out}
    if rid in STATE['blocked']:
        return {'drop': {**{x: out[x] for x in ('id', 'group', 'arm', 'source_record')}, 'drop': 'blocked'}}
    problem = r['prompt'][0]['content']
    hits = [] if rid in STATE['cleared'] else sorted({t for t, g in STATE['test'].items() if g & grams(problem)})
    lab = meta.get('label') or {}
    out['meta'].update({x: meta.get(x) for x in ('category', 'level', 'source', 'quota_cell', 'plan_index')})
    out['meta'].update(form=lab.get('form'), answer_type=lab.get('answer_type'), teacher=r.get('teacher'),
                       effort=r.get('effort'), source_dataset='NuminaMath-1.5')
    if hits:
        return {'gate': {'id': out['id'], 'pool_id': rid, 'test_ids': hits, 'problem': problem}}
    res = RD.render(STATE['rend'], out)
    out['meta']['snowball_tokens'] = len(res['ids'])
    out['meta']['snowball_loss_tokens'] = int(res['mask'].sum())
    return {'rec': out, 'st': (len(res['ids']), int(res['mask'].sum()), bool(res['truncated']))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', required=True, help='comma-separated gen_traces output dirs')
    ap.add_argument('--head', required=True, choices=['imo_answer', 'imo_proof'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--slice', type=float, default=330e6)
    ap.add_argument('--drop-records', default='', help='file of record ids to drop: traces that recite a test source (decontam/v2/drop_records.txt)')
    ap.add_argument('--blocked-extra', default='', help='file of extra pool ids to drop (v2 check: decontam/v2/blocked_v2.txt)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    test = {}
    for fn in ('ab', 'pb'):
        for l in open(f'{ROOT}/test/{fn}.jsonl'):
            x = json.loads(l)
            test[x['id']] = grams(x['problem'])
    cp = f'{ROOT}/decontam/gate_cleared.txt'
    cleared = set(open(cp).read().split()) if os.path.exists(cp) else set()
    blocked = set(json.load(open(f'{ROOT}/decontam/blocked.json'))['blocked_pool_ids'])
    if a.blocked_extra:
        blocked |= set(open(a.blocked_extra).read().split())
    drop_ids = set(open(a.drop_records).read().split()) if a.drop_records else set()
    lines = []
    for d in a.traces.split(','):
        for line in open(os.path.join(d, 'traces.jsonl'), encoding='utf-8', errors='replace'):
            if f'"arm": "{a.head}"' in line:
                lines.append(line)
    seen, n, tot, loss, trunc, order = set(), 0, 0, 0, 0, []
    by_split, drops, gates = collections.Counter(), collections.Counter(), 0
    P = os.path.join(a.out, a.head)
    with cf.ProcessPoolExecutor(a.workers, initializer=init, initargs=(test, cleared, blocked)) as ex, \
            open(P + '.jsonl', 'w') as f, open(P + '.drops.jsonl', 'w') as fd, open(P + '.gate_hits.jsonl', 'w') as fg:
        for res in ex.map(one, lines, [a.head] * len(lines), chunksize=8):
            if res is None:
                continue
            if 'drop' in res:
                drops[res['drop']['drop']] += 1
                fd.write(json.dumps(res['drop']) + '\n')
                continue
            if 'gate' in res:
                gates += 1
                fg.write(json.dumps(res['gate']) + '\n')
                continue
            rec = res['rec']
            if rec['id'] in drop_ids:
                drops['trace_recites_test_source'] += 1
                fd.write(json.dumps({**{x: rec[x] for x in ('id', 'group', 'arm', 'source_record')}, 'drop': 'trace_recites_test_source'}) + '\n')
                continue
            if rec['id'] in seen:
                continue
            seen.add(rec['id'])
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            n += 1
            tot += res['st'][0]
            loss += res['st'][1]
            trunc += res['st'][2]
            by_split[rec['split']] += res['st'][0]
            if rec['split'] == 'train':
                order.append((rec['meta'].get('plan_index') or 0, rec['id'], res['st'][0]))
    order.sort()
    cum, sel = 0, []
    for _, rid_, t in order:
        if cum + t > a.slice:
            break
        cum += t
        sel.append(rid_)
    with open(P + '.select_train_330m.txt', 'w') as f:
        f.write('\n'.join(sel) + '\n')
    stats = {'slice_records': len(sel), 'slice_tokens': cum, 'slice_complete': cum + (order[len(sel)][2] if len(sel) < len(order) else 0) > a.slice,
             'records': n, 'snowball_tokens': tot, 'snowball_loss_tokens': loss, 'truncated': trunc,
             'snowball_tokens_by_split': dict(by_split), 'drops': dict(drops), 'gate_hits': gates}
    json.dump(stats, open(P + '.stats.json', 'w'), indent=1)
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
