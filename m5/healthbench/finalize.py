"""Final step after export.py: topic cap and the exact 330M train slice.

  python3 -I finalize.py <export dir> --out <records dir> [--cap 8] [--slice-tokens 330e6]

- Topic cap: keep at most --cap records per topic (meta.topic), the first ones in file order (= generation order).
  Dropped record ids go to topic_cap_dropped.txt.
- Slice: select_train_330m.txt lists the groups of the shortest prefix of train records (file order) whose Snowball
  tokens reach --slice-tokens.
- Writes healthbench.jsonl (capped) and healthbench.stats.json (export stats recomputed + cap fields).
<export dir> may equal --out: the input is read fully before anything is written.
"""
import argparse
import collections as C
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cap', type=int, default=8)
    ap.add_argument('--slice-tokens', type=float, default=330e6)
    a = ap.parse_args()
    lines = open(os.path.join(a.src, 'healthbench.jsonl'), encoding='utf-8').read().splitlines()
    seen, keep, dropped = C.Counter(), [], []
    for line in lines:
        r = json.loads(line)
        t = r['meta'].get('topic')
        seen[t] += 1
        if t is not None and seen[t] > a.cap:
            dropped.append(r['id'])
            continue
        keep.append((line, r))
    os.makedirs(a.out, exist_ok=True)
    src_stats = os.path.join(a.src, 'healthbench.stats.json')
    trunc = json.load(open(src_stats)).get('truncated', 0) if os.path.exists(src_stats) else 0   # from export.py
    by_split, tot, loss, complete, topics = {'train': 0, 'val': 0}, 0, 0, 0, set()
    sel, acc = [], 0
    with open(os.path.join(a.out, 'healthbench.jsonl'), 'w', encoding='utf-8') as f:
        for line, r in keep:
            f.write(line + '\n')
            m = r['meta']
            tot += m['snowball_tokens']
            loss += m['snowball_loss_tokens']
            by_split[r['split']] += m['snowball_tokens']
            complete += bool(m.get('complete'))
            topics.add(m.get('topic'))
            if r['split'] == 'train' and acc < a.slice_tokens:
                sel.append(r['group'])
                acc += m['snowball_tokens']
    open(os.path.join(a.out, 'topic_cap_dropped.txt'), 'w').write(''.join(i + '\n' for i in dropped))
    open(os.path.join(a.out, 'select_train_330m.txt'), 'w').write(''.join(g + '\n' for g in sel))
    stats = {'records': len(keep), 'snowball_tokens': tot, 'snowball_loss_tokens': loss, 'truncated': trunc,
             'snowball_tokens_by_split': by_split, 'topic_cap': a.cap, 'distinct_topics': len(topics),
             'complete_records': complete}
    json.dump(stats, open(os.path.join(a.out, 'healthbench.stats.json'), 'w'), indent=1)
    print(json.dumps(stats), f'dropped={len(dropped)} slice={len(sel)} groups / {acc / 1e6:.2f}M')


if __name__ == '__main__':
    main()
