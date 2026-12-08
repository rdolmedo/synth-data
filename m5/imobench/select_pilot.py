"""Pick a pilot round's real seed problems from the labelled pool, per benchmark (head):

  imo_answer: answer-form problems, labelled form find_value / find_extremum / find_all / count / determine /
              find_all_and_prove (AnswerBench: 20% find_all_and_prove) with a definite answer type (not none, not
              yes/no or winner: AnswerBench has none). NuminaMath's question type and recorded answer are not used (r2:
              training needs no reference answer; r1 required both and starved the IMO-level cells).
              Quotas = AnswerBench's category (uniform) x level mix (the test items' DeepSeek no-thinking labels).
  imo_proof:  labelled prove / find_all_and_prove, minus the problems the answer head picked; quotas = ProofBench's
              category (uniform) x official level mix.
(r1's rules: select_pilot_r1.py.)
Excluded: decontam-blocked, below_olympiad, figure-dependent, not self-contained, multi-part, a statement issue,
category other. Oversamples by --over for the normalizer's rejects. Writes OUT/<head>.candidates.jsonl.

Usage: python3 -I select_pilot.py --out DIR --n 120 [--over 1.6] [--seed 0] [--exclude ids.txt]
"""
import argparse
import collections
import json
import random

ROOT = '/data/aai/imobench-synth'
CATS = ('algebra', 'combinatorics', 'geometry', 'number_theory')
LEVELS = ('pre_imo', 'imo_easy', 'imo_medium', 'imo_hard')
ANSWER_FORMS = {'find_value', 'find_extremum', 'find_all', 'count', 'determine', 'find_all_and_prove'}
PROOF_FORMS = {'prove', 'find_all_and_prove'}
CATMAP = {'Algebra': 'algebra', 'Combinatorics': 'combinatorics', 'Geometry': 'geometry', 'Number theory': 'number_theory'}
PB_LEVEL = {'pre-IMO': 'pre_imo', 'IMO-easy': 'imo_easy', 'IMO-medium': 'imo_medium', 'IMO-hard': 'imo_hard'}


def first_by_id(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        out.setdefault(r['id'], r)
    return out


def level_mix():
    """{head: {cat: {level: share}}} from the test sets."""
    lab = {k: v['label'] for k, v in first_by_id(f'{ROOT}/test/labels_none/labels.jsonl').items()}
    mix = {'imo_answer': collections.defaultdict(collections.Counter), 'imo_proof': collections.defaultdict(collections.Counter)}
    for l in open(f'{ROOT}/test/ab.jsonl'):
        r = json.loads(l)
        lv = lab.get(r['id'], {}).get('level')
        if lv in LEVELS:
            mix['imo_answer'][CATMAP[r['category']]][lv] += 1
    for l in open(f'{ROOT}/test/pb.jsonl'):
        r = json.loads(l)
        mix['imo_proof'][CATMAP[r['category']]][PB_LEVEL[r['level_true']]] += 1
    return {h: {c: {lv: m[c][lv] / sum(m[c].values()) for lv in LEVELS} for c in CATS} for h, m in mix.items()}


def quotas(n, mix):
    q = {}
    per_cat = n // len(CATS)
    for c in CATS:
        raw = {lv: per_cat * mix[c][lv] for lv in LEVELS}
        base = {lv: int(v) for lv, v in raw.items()}
        for lv in sorted(raw, key=lambda x: raw[x] - base[x], reverse=True)[:per_cat - sum(base.values())]:
            base[lv] += 1
        for lv in LEVELS:
            q[(c, lv)] = base[lv]
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--over', type=float, default=1.6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exclude', default='', help='file of pool ids used in earlier rounds')
    a = ap.parse_args()
    labels = {k: v['label'] for k, v in first_by_id(f'{ROOT}/pool/labels_none/labels.jsonl').items()}
    try:
        blocked = set(json.load(open(f'{ROOT}/decontam/blocked.json'))['blocked_pool_ids'])
    except FileNotFoundError:
        raise SystemExit('decontam/blocked.json missing: run decontam_judge.py --finalize first')
    excl = set(open(a.exclude).read().split()) if a.exclude else set()
    pools = {'imo_answer': collections.defaultdict(list), 'imo_proof': collections.defaultdict(list)}
    why = collections.Counter()
    for l in open(f'{ROOT}/pool/candidates.jsonl'):
        r = json.loads(l)
        lab = labels.get(r['id'])
        if lab is None:
            continue
        if r['id'] in blocked or r['id'] in excl:
            why['blocked_or_used'] += 1
            continue
        if (lab['level'] not in LEVELS or lab.get('needs_figure') or not lab.get('self_contained', True)
                or lab.get('multi_part') or lab.get('statement_issue', 'none') != 'none' or lab['category'] not in CATS):
            why['label_filter'] += 1
            continue
        placed = False
        if lab['form'] in ANSWER_FORMS and lab.get('answer_type') not in ('none', 'yes_no_or_winner', None):
            pools['imo_answer'][(lab['category'], lab['level'])].append(r)
            placed = True
        if lab['form'] in PROOF_FORMS:
            pools['imo_proof'][(lab['category'], lab['level'])].append(r)
            placed = True
        if not placed:
            why['form_filter'] += 1
    print('labelled', len(labels), dict(why))
    mix = level_mix()
    rng = random.Random(a.seed)
    taken = set()
    for head in ('imo_answer', 'imo_proof'):    # answer head first: it is the supply-limited one
        q = quotas(a.n, mix[head])
        picked = []
        for cell, k in q.items():
            cand = [r for r in pools[head][cell] if r['id'] not in taken]
            rng.shuffle(cand)
            take = cand[:max(k, round(k * a.over))]
            if len(cand) < k:
                print(f'  {head} {cell}: only {len(cand)} for quota {k}')
            for r in take:
                taken.add(r['id'])
                picked.append({'id': r['id'], 'problem': r['problem'], 'answer': r['answer'], 'source': r['source'],
                               'suite': head, 'category': cell[0], 'level': cell[1], 'quota_cell': f'{cell[0]}/{cell[1]}',
                               'label': labels[r['id']]})
        with open(f'{a.out}/{head}.candidates.jsonl', 'w') as f:
            for r in picked:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(head, 'quotas', {f'{c}/{lv}': k for (c, lv), k in q.items() if k}, 'picked', len(picked))
        print('   pool sizes', {f'{c}/{lv}': len(v) for (c, lv), v in sorted(pools[head].items())})


if __name__ == '__main__':
    main()
