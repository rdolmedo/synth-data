"""Export generated conversations to m5ds-format chat records and count unique Snowball tokens (frozen renderer).

Run with the qwen35sft venv (transformers):
  /data/aai/venvs/qwen35sft/bin/python export.py <gen dir> [<gen dir> ...] --out <records dir> [--workers 8]

A conversation that failed after >=1 assistant turn keeps its prefix up to the last assistant turn (cut there).
Each record: id healthbench:<sid>#ds1, group healthbench:<sid>, kind 'chat', weights 1 on every assistant message,
reasoning_content on every assistant message (the Snowball template renders all of them). split: ~1% of groups 'val'.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys

sys.path[:0] = ['/data/aai/m5/ladder/sft']
R = None


def init():
    global R
    import render as RD
    R = (RD, RD.renderer())


def to_record(c):
    msgs = c.get('messages') or []
    while msgs and msgs[-1]['role'] != 'assistant':
        msgs = msgs[:-1]
    if not any(m['role'] == 'assistant' for m in msgs):
        return None
    sid = c['id']
    split = 'val' if int(hashlib.sha1(sid.encode()).hexdigest(), 16) % 100 == 0 else 'train'
    s = c['slot']
    return {
        'id': f'healthbench:{sid}#ds1', 'group': f'healthbench:{sid}', 'arm': 'healthbench', 'split': split,
        'tools': None, 'kind': 'chat', 'trace': 1,
        'messages': [{k: v for k, v in m.items() if k in ('role', 'content', 'reasoning_content')} for m in msgs],
        'weights': [1 if m['role'] == 'assistant' else 0 for m in msgs], 'cut_spans': [],
        'meta': {'status': c.get('status'), 'complete': c.get('status') == 'ok', 'n_user_planned': s['n_user'],
                 'n_user': sum(m['role'] == 'user' for m in msgs), 'theme': s['theme'], 'theme_category': s['theme_category'],
                 'asker_role': s['asker_role'], 'language': s['language'], 'specialty': s['specialty'],
                 'task_type': s['task_type'], 'topic': (s.get('topic') or {}).get('concern'),
                 'teacher': 'deepseek-v41-flash-1017', 'effort': 'max', 'simulated_user': 'deepseek-v41-flash-1017 effort max'},
    }


def one(line):
    try:
        c = json.loads(line)
    except ValueError:   # torn line from a killed writer
        return None, None
    rec = to_record(c)
    if rec is None:
        return None, None
    RD, rend = R
    res = RD.render(rend, rec)
    rec['meta']['snowball_tokens'] = len(res['ids'])
    rec['meta']['snowball_loss_tokens'] = int(res['mask'].sum())
    return rec, (len(res['ids']), int(res['mask'].sum()), bool(res['truncated']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = []
    for d in a.dirs:
        lines += open(os.path.join(d, 'convs.jsonl'), encoding='utf-8', errors='replace').read().splitlines()
    seen, tot, loss, n, trunc, by_split = set(), 0, 0, 0, 0, {'train': 0, 'val': 0}
    with cf.ProcessPoolExecutor(a.workers, initializer=init) as ex, open(os.path.join(a.out, 'healthbench.jsonl'), 'w') as f:
        for rec, st in ex.map(one, lines, chunksize=16):
            if rec is None or rec['id'] in seen:
                continue
            seen.add(rec['id'])
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            n += 1
            tot += st[0]
            loss += st[1]
            trunc += st[2]
            by_split[rec['split']] += st[0]
    stats = {'records': n, 'snowball_tokens': tot, 'snowball_loss_tokens': loss, 'truncated': trunc,
             'snowball_tokens_by_split': by_split}
    json.dump(stats, open(os.path.join(a.out, 'healthbench.stats.json'), 'w'), indent=1)
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
