"""Side-by-side distributions: HealthBench annotations vs WildChat annotations (relevant items only).
Usage: python3 -I compare.py <hb annotations.jsonl> <wc annotations.jsonl> <report.md>"""
import collections as C, json, sys

hb = [json.loads(l) for l in open(sys.argv[1])]
wc_all = [json.loads(l) for l in open(sys.argv[2])]
rel = C.Counter((r['ann'].get('relevance') or 'null') for r in wc_all)
wc = [r for r in wc_all if r['ann'].get('relevance') in ('real_health_request', 'clinical_work_task')]
out = [f'# HealthBench vs WildChat (relevant) — annotation distributions\n',
       f'WildChat annotated: {len(wc_all)}; relevance: {dict(rel)}; compared: {len(wc)} relevant vs HealthBench {len(hb)}.\n']


def g(a, path):
    for k in path.split('.'):
        a = a.get(k) if isinstance(a, dict) else None
    return a


def dist(rows, path, multi=False):
    c = C.Counter()
    for r in rows:
        v = g(r['ann'], path)
        for x in (v if multi and isinstance(v, list) else [v]):
            c[str(x).strip().lower() if x is not None else 'null'] += 1
    return c


def side(title, path, multi=False, top=12, rows_hb=hb, rows_wc=None):
    rows_wc = wc if rows_wc is None else rows_wc
    a, b = dist(rows_hb, path, multi), dist(rows_wc, path, multi)
    keys = [k for k, _ in (a + b).most_common(top)]
    out.append(f'\n### {title}\n| value | HealthBench | WildChat |\n|---|---:|---:|')
    for k in keys:
        out.append(f'| {k} | {100 * a[k] / max(len(rows_hb), 1):.1f}% | {100 * b[k] / max(len(rows_wc), 1):.1f}% |')


def flag(title, fn):
    a = sum(fn(r) for r in hb) / len(hb); b = sum(fn(r) for r in wc) / max(len(wc), 1)
    out.append(f'| {title} | {100 * a:.1f}% | {100 * b:.1f}% |')


out.append('\n### Scalars\n| measure | HealthBench | WildChat |\n|---|---:|---:|')
flag('more than one user message', lambda r: r['n_user'] > 1)
flag('English', lambda r: str(r['ann'].get('language')).lower() == 'en')
flag('explicit constraints present', lambda r: bool(r['ann'].get('explicit_constraints')))
flag('pasted content', lambda r: str(g(r['ann'], 'pasted_content')).lower() not in ('none', 'null'))
for t, p, m in [('asker_role', 'asker_role', False), ('patient.who', 'patient.who', False), ('task_type', 'task_type', False),
                ('acuity', 'acuity', False), ('context.sufficiency', 'context.sufficiency', False), ('user_goal', 'user_goal', False),
                ('premise', 'premise', False), ('health_literacy', 'health_literacy', False), ('tone', 'tone', False),
                ('writing_style (multi)', 'writing_style', True), ('specialty (top 20)', 'specialty', False),
                ('language (top 10)', 'language', False), ('pasted_content', 'pasted_content', False),
                ('resource_level', 'setting.resource_level', False)]:
    side(t, p, m, top=20 if 'top 20' in t else 12)
mt_hb = [r for r in hb if r['n_user'] > 1]; mt_wc = [r for r in wc if r['n_user'] > 1]
out.append(f'\nMulti-turn subsets: HealthBench {len(mt_hb)}, WildChat {len(mt_wc)}.')
side('multi-turn user_moves (multi)', 'multi_turn.user_moves', True, rows_hb=mt_hb, rows_wc=mt_wc)
side('multi-turn final_user_message_function', 'multi_turn.final_user_message_function', rows_hb=mt_hb, rows_wc=mt_wc)
open(sys.argv[3], 'w').write('\n'.join(out) + '\n')
print('wrote', sys.argv[3], 'compared', len(wc))
