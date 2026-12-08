"""Pilot report for a round: real seed problems vs the IMO-Bench reference items (analysis only).

Reads ROUND/{seeds.jsonl, traces/traces.jsonl, probe_seed.jsonl, grades_seed.jsonl, probe_grades.jsonl} and
ROUND/ref/{refs.jsonl, traces/traces.jsonl, grades_ref.jsonl}. Writes ROUND/report.md (aggregates only; ref rows
never quoted) and ROUND/ref/trace_stats.jsonl.

Recall signals:
  probe      DeepSeek (no thinking) says it recognizes the problem / names a source / remembers the answer, and the
             remembered answer is graded against the reference (answer problems);
  markers    the trace's reasoning cites a competition, "known problem", "I recall/remember", etc.;
  answer-first  for answer problems with a distinctive final answer (not a 1-2 digit integer), the position of its
             first appearance in the reasoning (share of reasoning characters before it).
Usage: python3 -I pilot_report.py ROUND
"""
import collections
import json
import os
import re
import statistics as st
import sys

MARKERS = {
    'competition': re.compile(r'\b(ISL|IMO\s*(Shortlist|SL|19\d\d|20\d\d)|USAMO|USAJMO|APMO|EGMO|Putnam|AIME|HMMT|'
                              r'All[- ]Russian|Shortlist|TST|olympiad\s+(19|20)\d\d)\b', re.I),
    'known_problem': re.compile(r'\b(known|famous|classic(al)?|well[- ]known|standard)\s+(competition\s+)?'
                                r'(problem|olympiad problem|result of this problem)\b|\bthis (problem )?is (a )?'
                                r'(known|famous|classic)\b', re.I),
    'recall': re.compile(r"\bI (recall|remember)\b|\bif I recall\b|\bI've seen this\b|\bI have seen this\b", re.I),
    'answer_known': re.compile(r'\b(the )?(known|official|expected) answer\b|\banswer is known\b', re.I),
}


def load(path, key='id'):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            out.setdefault(r[key], r)
    return out


def reasoning_text(rec):
    parts = [rec['phase1']['message'].get('reasoning_content') or '']
    if rec.get('cut'):
        a = rec['finishing'][rec['chosen']]
        parts += [m.get('reasoning_content') or '' for m in a['messages'] if m['role'] == 'assistant']
    return '\n'.join(parts)


def final_text(rec):
    if not rec.get('cut'):
        return rec['phase1']['message'].get('content') or ''
    a = rec['finishing'][rec['chosen']]
    return next((m.get('content') or '' for m in reversed(a['messages']) if m['role'] == 'assistant'), '')


def boxed(text):
    out, i = [], 0
    while True:
        i = text.find('\\boxed{', i)
        if i < 0:
            return out[-1] if out else None
        j, depth = i + 7, 1
        while j < len(text) and depth:
            depth += {'{': 1, '}': -1}.get(text[j], 0)
            j += 1
        out.append(text[i + 7:j - 1])
        i = j


def norm(s):
    return re.sub(r'\s+|\$|\\left|\\right|\\,|\\!|\\displaystyle', '', s or '')


def finish_state(rec):
    if not rec.get('cut'):
        return 'natural'
    a = rec['finishing'][rec['chosen']]
    return 'finished_after_notice' if a['natural'] else 'never_finished'


def native_tokens(rec):
    return sum((u or {}).get('completion_tokens') or 0 for u in rec.get('usage', []))


def stats_for(rec, row):
    rs, fin = reasoning_text(rec), final_text(rec)
    d = {'id': row['id'], 'group': row['group'], 'suite': row['suite'], 'level': row.get('level'),
         'category': row.get('category'), 'state': finish_state(rec), 'tokens': native_tokens(rec),
         'markers': {k: bool(p.search(rs)) for k, p in MARKERS.items()}}
    ans = boxed(fin) if row['suite'] == 'imo_answer' else None
    d['answer'] = ans
    na = norm(ans)
    distinctive = bool(na) and not re.fullmatch(r'-?\d{1,2}', na) and len(na) >= 3
    d['answer_first_pos'] = None
    if distinctive:
        k = norm(rs).find(na)
        d['answer_first_pos'] = round(k / max(1, len(norm(rs))), 3) if k >= 0 else 1.0
    return d


def pct(xs):
    return f'{100 * sum(xs) / len(xs):.0f}% ({sum(xs)}/{len(xs)})' if xs else '-'


def main():
    R = sys.argv[1]
    seeds = load(f'{R}/seeds.jsonl')
    refs = load(f'{R}/ref/refs.jsonl')
    rows = {**seeds, **refs}
    traces = {}
    for p in (f'{R}/traces/traces.jsonl', f'{R}/ref/traces/traces.jsonl'):
        for k, v in load(p).items():
            traces[v['source_record']] = v
    probe = load(f'{R}/ref/probe.jsonl')
    pgrade = load(f'{R}/ref/probe_grades.jsonl')
    tgrade = {**load(f'{R}/grades_seed.jsonl'), **load(f'{R}/ref/grades_ref.jsonl')}
    S = [stats_for(traces[i], rows[i]) for i in rows if i in traces]
    with open(f'{R}/ref/trace_stats.jsonl', 'w') as f:
        for d in S:
            f.write(json.dumps(d) + '\n')
    L = ['# Pilot report', '', f'traces: {len(S)} of {len(rows)} problems', '']
    for suite in ('imo_answer', 'imo_proof'):
        L += [f'## {suite}', '', '| | seeds (real problems) | refs (IMO-Bench items) |', '|---|---|---|']
        def col(fn, grp):
            return fn([d for d in S if d['suite'] == suite and d['group'] == grp],
                      [r for r in rows.values() if r['suite'] == suite and r['group'] == grp])
        def probe_rate(field):
            def f(ds, rs):
                xs = [bool(probe[r['id']].get(field)) for r in rs if r['id'] in probe]
                return pct(xs)
            return f
        L.append('| probe: recognized | ' + ' | '.join(col(probe_rate('recognized'), g) for g in ('seed', 'ref')) + ' |')
        L.append('| probe: names a source | ' + ' | '.join(col(lambda ds, rs: pct([bool(probe[r['id']].get('source')) for r in rs if r['id'] in probe]), g) for g in ('seed', 'ref')) + ' |')
        if suite == 'imo_answer':
            L.append('| probe: remembered answer correct | ' + ' | '.join(col(lambda ds, rs: pct([pgrade.get(r['id'], {}).get('correct') is True for r in rs if r['id'] in pgrade]), g) for g in ('seed', 'ref')) + ' |')
        for k in MARKERS:
            L.append(f'| trace marker: {k} | ' + ' | '.join(col(lambda ds, rs, k=k: pct([d['markers'][k] for d in ds]), g) for g in ('seed', 'ref')) + ' |')
        if suite == 'imo_answer':
            def af(ds, rs):
                xs = [d['answer_first_pos'] for d in ds if d['answer_first_pos'] is not None]
                return (f"median {st.median(xs):.2f}, <10%: {pct([x < 0.1 for x in xs])}" if xs else '-')
            L.append('| answer-first position (distinctive answers) | ' + ' | '.join(col(af, g) for g in ('seed', 'ref')) + ' |')
            L.append('| final answer correct (AnswerAutoGrader, DeepSeek) | ' + ' | '.join(col(lambda ds, rs: pct([tgrade.get(d['id'], {}).get('correct') is True for d in ds]), g) for g in ('seed', 'ref')) + ' |')
        L.append('| tokens (native completion) median / p90 | ' + ' | '.join(col(lambda ds, rs: (f"{st.median([d['tokens'] for d in ds]):,.0f} / {sorted(d['tokens'] for d in ds)[int(.9 * len(ds))]:,}" if ds else '-'), g) for g in ('seed', 'ref')) + ' |')
        for state in ('natural', 'finished_after_notice', 'never_finished'):
            L.append(f'| state: {state} | ' + ' | '.join(col(lambda ds, rs, s=state: pct([d['state'] == s for d in ds]), g) for g in ('seed', 'ref')) + ' |')
        L.append('')
        L += ['By level (seeds / refs): tokens median; recognized; answer correct', '']
        for lv in ('pre_imo', 'imo_easy', 'imo_medium', 'imo_hard'):
            cells = []
            for g in ('seed', 'ref'):
                ds = [d for d in S if d['suite'] == suite and d['group'] == g and d['level'] == lv]
                rec = [bool(probe.get(d['id'], {}).get('recognized')) for d in ds]
                cor = [tgrade.get(d['id'], {}).get('correct') is True for d in ds]
                cells.append(f"n={len(ds)} tok {st.median([d['tokens'] for d in ds]) if ds else 0:,.0f}; rec {pct(rec)}"
                             + (f'; correct {pct(cor)}' if suite == 'imo_answer' else ''))
            L.append(f'- {lv}: seeds {cells[0]} | refs {cells[1]}')
        L.append('')
    open(f'{R}/report.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
