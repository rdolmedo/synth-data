"""Contamination check v2, stages 4-5.
  (no argument): v2 hits (fast disguise-aware judge said same/modified) -> decontam/v2/v3_pairs.jsonl for the verifier
                 (decontam_judge.py --prompt v3 --thinking -> decontam/v2/verdicts_v3.jsonl).
  block: a used or spare problem is blocked when, for any pair (test item or recalled original), the verifier says
         same/modified, or the fast judge said "same" (pairs the verifier failed on: no-thinking v3 decides). Writes decontam/v2/blocked_v2.txt, decontam/v2/summary.json and
         prints what it removes from the records.
Why two stages: v2 recovers disguised items v1 called "related" (97% same+modified on test-vs-recalled-original pairs)
but calls about half of its hits "modified" on a shared topic or trick; v3 (thinking) must exhibit the mapping.

Usage: python3 -I v2_finalize.py [block]
"""
import sys
import collections
import json

ROOT = '/data/aai/imobench-synth'
D = f'{ROOT}/decontam/v2'


def main():
    T = json.load(open(f'{D}/texts.json'))
    pairs = {(p['test_id'], p['pool_id']): p for p in map(json.loads, open(f'{D}/pairs.jsonl'))}
    V = {}
    for l in open(f'{D}/verdicts.jsonl'):
        x = json.loads(l)
        V[(x['test_id'], x['pool_id'])] = x
    old = {}
    for fn in ('verdicts.jsonl', 'audit_verdicts_A.jsonl', 'audit_verdicts_B.jsonl'):
        for l in open(f'{ROOT}/decontam/{fn}'):
            x = json.loads(l)
            old.setdefault((x['test_id'], x['pool_id']), []).append(x['verdict'])
    v2hits = [x for x in V.values() if x['verdict'] in ('same', 'modified')]
    if len(sys.argv) < 2:
        with open(f'{D}/v3_pairs.jsonl', 'w') as f:
            for x in v2hits:
                f.write(json.dumps({'test_id': x['test_id'], 'pool_id': x['pool_id'], 'v2': x['verdict']}) + '\n')
        print('v2 verdicts', dict(collections.Counter(x['verdict'] for x in V.values())), 'hits', len(v2hits),
              'pool ids', len({x['pool_id'] for x in v2hits}), '-> v3_pairs.jsonl')
        return
    V3 = {}
    for l in open(f'{D}/verdicts_v3.jsonl'):
        x = json.loads(l)
        V3[(x['test_id'], x['pool_id'])] = x
    # pairs the thinking verifier failed on (no parseable answer in 3 tries) take the no-thinking v3 verdict
    # (decontam/v2/verdicts_v3nt.jsonl); blocked if that also fails. No-thinking v3 is NOT used beyond these: on pairs
    # the thinking verifier rejected it confirmed 738 more, and a read of 12 found invented mappings in all of them.
    VN = {}
    for l in open(f'{D}/verdicts_v3nt.jsonl'):
        x = json.loads(l)
        VN[(x['test_id'], x['pool_id'])] = x
    missing = [x for x in v2hits if (x['test_id'], x['pool_id']) not in V3]

    def confirmed(x):
        k = (x['test_id'], x['pool_id'])
        if x['verdict'] == 'same':
            return True
        if k in V3:
            return V3[k]['verdict'] in ('same', 'modified')
        return k not in VN or VN[k]['verdict'] in ('same', 'modified')
    hits = [x for x in v2hits if confirmed(x)]
    blocked = sorted({x['pool_id'] for x in hits})
    open(f'{D}/blocked_v2.txt', 'w').write('\n'.join(blocked) + '\n')
    used, spare, bset = set(T['used']), set(T['spare']), set(blocked)
    # records and slice tokens affected
    rec = collections.Counter()
    tok = collections.Counter()
    for h in ('imo_answer', 'imo_proof'):
        sel = set(open(f'{ROOT}/records/{h}.select_train_330m.txt').read().split())
        for l in open(f'{ROOT}/records/{h}.jsonl'):
            r = json.loads(l)
            if r['source_record'] in bset:
                rec[h] += 1
                if r['id'] in sel:
                    rec[h + '_slice'] += 1
                    tok[h + '_slice'] += r['meta']['snowball_tokens']
    route = collections.Counter()
    for x in hits:
        for v in pairs[(x['test_id'], x['pool_id'])]['via']:
            route[v] += 1
    v1_said = collections.Counter(tuple(sorted(set(old.get((x['test_id'], x['pool_id']), ['never_judged'])))) for x in hits)
    per_test = collections.defaultdict(set)
    for x in hits:
        per_test[x['test_id'].removesuffix('~orig')].add(x['pool_id'])
    s = {'pairs': len(pairs), 'judged': len(V), 'verdicts': dict(collections.Counter(x['verdict'] for x in V.values())),
         'v2_hits': len(v2hits), 'v2_hit_pool_ids': len({x['pool_id'] for x in v2hits}),
         'v3_verdicts_on_v2_hits':
         {f"{a}->{b}": n for (a, b), n in collections.Counter((x['verdict'], V3.get((x['test_id'], x['pool_id']), {}).get('verdict', 'unverified')) for x in v2hits).items()},
         'unverified': len(missing), 'unverified_blocked': sum(confirmed(x) for x in missing),
         'blocked': len(blocked), 'blocked_used': len(set(blocked) & used), 'blocked_spare': len(set(blocked) & spare),
         'records_removed': dict(rec), 'slice_tokens_removed': dict(tok), 'hit_routes': dict(route),
         'old_verdicts_on_hits': {'|'.join(k): v for k, v in v1_said.items()},
         'test_items_with_hits': len(per_test),
         'ab_items': sum(k.startswith('imo-bench') for k in per_test), 'pb_items': sum(k.startswith('PB') for k in per_test),
         'by_test_item': {k: sorted(v) for k, v in sorted(per_test.items())}}
    json.dump(s, open(f'{D}/summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != 'by_test_item'}, indent=1))


if __name__ == '__main__':
    main()
