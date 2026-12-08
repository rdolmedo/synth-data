"""Checks for the records README: per head, over the 330M train slice (select_train_330m.txt) and over all records.

Usage: python3 -I final_stats.py RECORDS_DIR  -> prints markdown; writes RECORDS_DIR/checks.json
"""
import collections
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, '/data/aai/imobench-synth/code')
import select_pilot as SP   # noqa: E402

ROOT = SP.ROOT


def boxed(text):
    return '\\boxed{' in (text or '')


def main():
    D = sys.argv[1]
    mix = SP.level_mix()
    test_forms = {'imo_answer': collections.Counter(), 'imo_proof': collections.Counter()}
    lab = {k: v['label'] for k, v in SP.first_by_id(f'{ROOT}/test/labels_none/labels.jsonl').items()}
    for k, v in lab.items():
        test_forms['imo_answer' if k.startswith('imo') else 'imo_proof'][v.get('form')] += 1
    out, L = {}, []
    for head in ('imo_answer', 'imo_proof'):
        if not os.path.exists(f'{D}/{head}.jsonl'):
            continue
        sel = set(open(f'{D}/{head}.select_train_330m.txt').read().split())
        R = [json.loads(l) for l in open(f'{D}/{head}.jsonl')]
        S = [r for r in R if r['id'] in sel]
        def states(rs):
            c = collections.Counter('natural' if not r['meta']['cut'] else ('finished_after_notice' if r['meta']['natural'] else 'never_finished') for r in rs)
            return {k: round(100 * v / len(rs), 2) for k, v in c.items()}
        toks = [r['meta']['snowball_tokens'] for r in S]
        finals = [next((m.get('content') or '' for m in reversed(r['messages']) if m['role'] == 'assistant'), '') for r in S]
        cat = collections.Counter(r['meta']['category'] for r in S)
        lev = collections.Counter(r['meta']['level'] for r in S)
        form = collections.Counter(r['meta']['form'] for r in S)
        groups = collections.Counter(r['group'] for r in S)
        tlev = collections.Counter()
        for c in SP.CATS:
            for lv in SP.LEVELS:
                tlev[lv] += mix[head][c][lv] / 4
        tf = test_forms[head]
        o = {'records_all': len(R), 'tokens_all': sum(r['meta']['snowball_tokens'] for r in R),
             'slice_records': len(S), 'slice_tokens': sum(toks), 'slice_problems': len(groups),
             'problems_with_multiple_traces': sum(1 for g, n in groups.items() if n > 1),
             'states_slice_pct': states(S), 'tokens_p10_50_90_max': [sorted(toks)[int(q * (len(toks) - 1))] for q in (.1, .5, .9, 1.0)],
             'tokens_mean': round(st.mean(toks)), 'empty_final': sum(not f.strip() for f in finals),
             'boxed_final_pct': round(100 * sum(boxed(f) for f in finals) / len(finals), 1),
             'category_pct': {k: round(100 * v / len(S), 1) for k, v in sorted(cat.items())},
             'level_pct': {k: round(100 * lev[k] / len(S), 1) for k in SP.LEVELS},
             'level_pct_test': {k: round(100 * tlev[k], 1) for k in SP.LEVELS},
             'form_pct': {k: round(100 * v / len(S), 1) for k, v in form.most_common()},
             'form_pct_test': {k: round(100 * v / sum(tf.values()), 1) for k, v in tf.most_common()},
             'sources_pct': {k: round(100 * v / len(S), 1) for k, v in collections.Counter(r['meta']['source'] for r in S).most_common()}}
        out[head] = o
        L += [f'### {head}', '```', json.dumps(o, indent=1), '```']
    json.dump(out, open(f'{D}/checks.json', 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
