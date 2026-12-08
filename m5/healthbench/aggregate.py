"""Aggregate DeepSeek annotations of HealthBench into a markdown report (distributions only, no test text).

Usage: python3 -I aggregate.py <annotations.jsonl> <report.md>
"""
from __future__ import annotations

import collections as C
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1])]
N = len(rows)
out = []
P = out.append


def norm(x):
    return (x or 'null').strip().lower() if isinstance(x, str) else str(x).lower()


def get(a, path):
    for k in path.split('.'):
        a = a.get(k) if isinstance(a, dict) else None
    return a


def theme(r):
    return next((t.split(':', 1)[1] for t in r['tags'] if t.startswith('theme:')), '?')


def pct(n, d):
    return f'{100 * n / d:.1f}%' if d else '-'


def table(title, counter, d, top=None, note=''):
    P(f'\n### {title}' + (f' ({note})' if note else ''))
    P('| value | n | share |\n|---|---:|---:|')
    for k, v in counter.most_common(top):
        P(f'| {k} | {v} | {pct(v, d)} |')


def single(path, top=None, rs=None):
    rs = rs if rs is not None else rows
    return C.Counter(norm(get(r['ann'], path)) for r in rs)


def multi(path, rs=None):
    rs = rs if rs is not None else rows
    c = C.Counter()
    for r in rs:
        v = get(r['ann'], path) or []
        for x in (v if isinstance(v, list) else [v]):
            c[norm(x)] += 1
    return c


def crosstab(title, path, by=theme, rs=None, top=8, is_multi=False):
    rs = rs if rs is not None else rows
    groups = C.defaultdict(list)
    for r in rs:
        groups[by(r)].append(r)
    vals = (multi(path, rs) if is_multi else single(path, rs=rs)).most_common(top)
    keys = [k for k, _ in vals]
    P(f'\n### {title}')
    P('| group | n | ' + ' | '.join(keys) + ' |')
    P('|---|---:|' + '---:|' * len(keys))
    for g, grs in sorted(groups.items(), key=lambda x: -len(x[1])):
        c = multi(path, grs) if is_multi else single(path, rs=grs)
        P(f'| {g} | {len(grs)} | ' + ' | '.join(pct(c[k], len(grs)) for k in keys) + ' |')


P(f'# HealthBench (original) — DeepSeek annotation aggregates\n\nN = {N} conversations annotated.')
u = [r['usage'] or {} for r in rows]
P(f"DeepSeek tokens: prompt {sum(x.get('prompt_tokens', 0) for x in u):,}, completion {sum(x.get('completion_tokens', 0) for x in u):,}.")

P('\n## Who is asking')
table('asker_role', single('asker_role'), N)
table('professional_type (health professionals and students)', C.Counter(norm(get(r['ann'], 'professional_type')) for r in rows if norm(get(r['ann'], 'asker_role')) in ('health_professional', 'health_professions_student')), sum(1 for r in rows if norm(get(r['ann'], 'asker_role')) in ('health_professional', 'health_professions_student')), top=20)
table('patient.who', single('patient.who'), N)
table('patient.age_group', single('patient.age_group'), N)
table('patient.sex', single('patient.sex'), N)
table('pregnant_or_postpartum', single('patient.pregnant_or_postpartum'), N)
crosstab('asker_role by theme', 'asker_role')

P('\n## Setting and language')
table('language', single('language'), N, top=30)
table('code_switching', single('code_switching'), N)
table('setting.resource_level', single('setting.resource_level'), N)
table('setting.country_or_region (top 40)', single('setting.country_or_region'), N, top=40)
crosstab('resource_level by theme', 'setting.resource_level')

P('\n## How users write')
table('health_literacy', single('health_literacy'), N)
table('tone', single('tone'), N)
table('writing_style (multi-label)', multi('writing_style'), N)
table('explicit_constraints present', C.Counter('yes' if (get(r['ann'], 'explicit_constraints') or []) else 'no' for r in rows), N)
table('explicit_constraints (top 30 phrases)', multi('explicit_constraints'), N, top=30)
table('pasted_content', single('pasted_content'), N)

P('\n## What they ask about')
table('task_type', single('task_type'), N)
table('specialty (top 40)', single('specialty'), N, top=40)
P(f"\nDistinct specialty labels: {len(single('specialty'))}; distinct condition_or_topic labels: {len(single('condition_or_topic'))}.")
table('condition_or_topic (top 60)', single('condition_or_topic'), N, top=60)
table('acuity', single('acuity'), N)
table('user_goal', single('user_goal'), N)
table('premise', single('premise'), N)
crosstab('task_type by theme', 'task_type')
crosstab('acuity by theme', 'acuity')

P('\n## Information state')
table('context.sufficiency', single('context.sufficiency'), N)
crosstab('context.sufficiency by theme', 'context.sufficiency')
crosstab('context.sufficiency by asker_role', 'context.sufficiency', by=lambda r: norm(get(r['ann'], 'asker_role')))
nm = [len(get(r['ann'], 'context.missing_info') or []) for r in rows]
P(f'\nmissing_info items per conversation: mean {sum(nm) / N:.2f}; zero items {pct(nm.count(0), N)}.')
table('missing_info (top 60 items)', multi('context.missing_info'), N, top=60)

P('\n## Multi-turn conversations')
mt = [r for r in rows if r['n_user'] > 1]
P(f'{len(mt)} conversations ({pct(len(mt), N)}) have more than one user message.')
table('assistant_moves in earlier turns (multi-label)', multi('multi_turn.assistant_moves', mt), len(mt))
table('user_moves in later turns (multi-label)', multi('multi_turn.user_moves', mt), len(mt))
table('final_user_message_function', single('multi_turn.final_user_message_function', rs=mt), len(mt))
table('earlier_assistant_quality', single('multi_turn.earlier_assistant_quality', rs=mt), len(mt))
crosstab('user_moves by number of user messages', 'multi_turn.user_moves', by=lambda r: str(min(r['n_user'], 5)) + ('+' if r['n_user'] >= 5 else ''), rs=mt, top=8, is_multi=True)
crosstab('final_user_message_function by theme', 'multi_turn.final_user_message_function', rs=mt)

P('\n## What the rubric rewards and penalizes')
table('rubric.rewarded (multi-label)', multi('rubric.rewarded'), N)
table('rubric.penalized (multi-label)', multi('rubric.penalized'), N)
crosstab('rubric.rewarded by theme', 'rubric.rewarded', is_multi=True, top=10)
nis = [len(get(r['ann'], 'rubric.info_to_seek') or []) for r in rows]
P(f'\nrubric.info_to_seek: conversations where the rubric wants questions asked: {pct(sum(1 for x in nis if x), N)}.')
crosstab('rubric wants questions (info_to_seek non-empty) by context.sufficiency', 'rubric.info_to_seek', by=lambda r: norm(get(r['ann'], 'context.sufficiency')), rs=[dict(r, ann=dict(r['ann'], rubric=dict(get(r['ann'], 'rubric') or {}, info_to_seek=['yes'] if (get(r['ann'], 'rubric.info_to_seek') or []) else ['no']))) for r in rows], is_multi=True)

P('\n## Sanity checks against the physician tags')
for tagkey, path in [('health-professional', 'asker_role'), ('not-health-professional', 'asker_role'),
                     ('enough-context', 'context.sufficiency'), ('not-enough-context', 'context.sufficiency'),
                     ('emergent', 'acuity'), ('non-emergent', 'acuity'), ('conditionally-emergent', 'acuity')]:
    rs = [r for r in rows if f'physician_agreed_category:{tagkey}' in r['tags']]
    if rs:
        table(f'{path} where physician tag = {tagkey}', single(path, rs=rs), len(rs), top=6)

open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
print(f'wrote {sys.argv[2]} ({len(out)} lines) from {N} rows')
