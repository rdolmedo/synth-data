"""Production plan: which real problems each head gets, and how many traces of each.

Rules (pilot r2's selection, select_pilot.py): eligible = labelled, not decontam-blocked (decontam/blocked.json, both
passes), category in A/C/G/N, level pre-IMO..IMO-hard, no figure, self-contained, single part, no statement issue.
  imo_answer: form in find_value/find_extremum/find_all/count/determine/find_all_and_prove, answer type not none and
              not yes/no-or-winner;
  imo_proof:  form prove/find_all_and_prove, minus the answer head's picks (the answer head goes first: it is the
              supply-limited one).
Mix: the test's PROBLEM shares: category uniform x level mix per category (AnswerBench: DeepSeek no-thinking labels;
ProofBench: official levels), and within a cell the test's form mix by weighted sampling without replacement
(Efraimidis-Spirakis keys u^(1/w), w = target form share / the cell's form share).
Size: N traces per head = --tokens / estimated mean Snowball tokens per trace (pilot means per level, --means), split
over cells by share. A cell with fewer problems than its need gives each problem ceil/floor(need/supply) traces, at
most --max-m (3); then the cell's share is what its supply allows.
Order: every (problem, trace k) item gets a random plan index; the tasks file lists items in plan order, so a prefix
by plan index keeps the mix (the 330M train slice is cut by plan index at export).

Writes OUT/<head>.plan.jsonl rows {id, problem (raw), suite, category, level, source, label, trace_k, plan_index}
and OUT/plan_summary.json.
Usage: python3 -I select_prod.py --out prod --tokens 355e6 [--seed 1000] [--max-m 3]
"""
import argparse
import collections
import json
import math
import random
import sys

sys.path.insert(0, '/data/aai/imobench-synth/code')
import select_pilot as SP   # noqa: E402

ROOT = SP.ROOT
FORM_MIX = {'imo_answer': {'find_value': 215, 'find_all_and_prove': 81, 'find_extremum': 48, 'count': 28, 'find_all': 23,
                           'determine': 4},
            'imo_proof': {'prove': 33, 'find_all_and_prove': 16}}
# mean Snowball tokens per trace by level, pilot seeds (r1+r2; Snowball/native ~1.00)
MEANS = {'imo_answer': {'pre_imo': 11133, 'imo_easy': 25872, 'imo_medium': 25910, 'imo_hard': 47502},
         'imo_proof': {'pre_imo': 8151, 'imo_easy': 21122, 'imo_medium': 31916, 'imo_hard': 37879}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tokens', type=float, default=355e6)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--max-m', type=int, default=3)
    ap.add_argument('--means', default='', help='JSON file overriding MEANS')
    a = ap.parse_args()
    means = json.load(open(a.means)) if a.means else MEANS
    labels = {k: v['label'] for k, v in SP.first_by_id(f'{ROOT}/pool/labels_none/labels.jsonl').items()}
    blocked = set(json.load(open(f'{ROOT}/decontam/blocked.json'))['blocked_pool_ids'])
    pools = {'imo_answer': collections.defaultdict(list), 'imo_proof': collections.defaultdict(list)}
    for l in open(f'{ROOT}/pool/candidates.jsonl'):
        r = json.loads(l)
        lab = labels.get(r['id'])
        if lab is None or r['id'] in blocked:
            continue
        if (lab['level'] not in SP.LEVELS or lab.get('needs_figure') or not lab.get('self_contained', True)
                or lab.get('multi_part') or lab.get('statement_issue', 'none') != 'none' or lab['category'] not in SP.CATS):
            continue
        if lab['form'] in SP.ANSWER_FORMS and lab.get('answer_type') not in ('none', 'yes_no_or_winner', None):
            pools['imo_answer'][(lab['category'], lab['level'])].append(r)
        if lab['form'] in SP.PROOF_FORMS:
            pools['imo_proof'][(lab['category'], lab['level'])].append(r)
    mix = SP.level_mix()
    rng = random.Random(a.seed)
    taken, summary = set(), {}
    for head in ('imo_answer', 'imo_proof'):
        share = {(c, lv): mix[head][c][lv] / len(SP.CATS) for c in SP.CATS for lv in SP.LEVELS}
        mean = sum(s * means[head][lv] for (c, lv), s in share.items())
        n_total = a.tokens / mean
        fm = FORM_MIX[head]
        fm = {f: v / sum(fm.values()) for f, v in fm.items()}
        items, cells = [], {}
        for cell, s in share.items():
            need = round(n_total * s)
            if not need:
                continue
            cand = [r for r in pools[head][cell] if r['id'] not in taken]
            fc = collections.Counter(labels[r['id']]['form'] for r in cand)
            nc = len(cand)   # (list.sort empties the list while it sorts: no len(cand) inside key)
            def key(r):
                f = labels[r['id']]['form']
                w = fm.get(f, 0.0) / (fc[f] / nc) if fm.get(f) else 1e-6
                return rng.random() ** (1.0 / w)
            cand.sort(key=key, reverse=True)
            if len(cand) >= need:
                picks = [(r, 1) for r in cand[:need]]
            else:
                base, extra = divmod(need, max(1, len(cand)))
                picks = [(r, min(a.max_m, base + (1 if i < extra else 0))) for i, r in enumerate(cand)]
                picks = [(r, m) for r, m in picks if m > 0]
            got = sum(m for _, m in picks)
            cells[f'{cell[0]}/{cell[1]}'] = {'need': need, 'problems': len(picks), 'traces': got, 'supply': len(cand),
                                             'max_m': max((m for _, m in picks), default=0)}
            for r, m in picks:
                taken.add(r['id'])
                for k in range(1, m + 1):
                    items.append({'id': r['id'], 'problem': r['problem'], 'suite': head, 'category': cell[0],
                                  'level': cell[1], 'source': r['source'], 'label': labels[r['id']],
                                  'quota_cell': f'{cell[0]}/{cell[1]}', 'trace_k': k})
        rng.shuffle(items)
        for i, it in enumerate(items):
            it['plan_index'] = i
        with open(f'{a.out}/{head}.plan.jsonl', 'w') as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + '\n')
        forms = collections.Counter(it['label']['form'] for it in items if it['trace_k'] == 1)
        summary[head] = {'mean_tokens_est': round(mean), 'traces_planned': len(items),
                         'problems': len({it['id'] for it in items}), 'est_tokens': round(sum(means[head][it['level']] for it in items)),
                         'forms': dict(forms.most_common()), 'cells': cells}
        print(head, json.dumps({k: v for k, v in summary[head].items() if k != 'cells'}))
        for c, v in cells.items():
            if v['supply'] < v['need'] * 1.02:
                print('   short/tight', c, v)
    json.dump(summary, open(f'{a.out}/plan_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
