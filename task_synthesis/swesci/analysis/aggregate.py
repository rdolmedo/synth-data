"""Aggregate DeepSeek labels for SWE-bench Science (analysis only). usage: python -I aggregate.py LABELS_JSONL"""
import json, sys, collections, statistics as st
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if 'labels' in r]
n = len(rows)
print(f"n={n}")
C = collections.Counter
def show(key, multi=False):
    c = C()
    for r in rows:
        v = r['labels'].get(key)
        for x in (v if multi and isinstance(v, list) else [v]):
            c[str(x)] += 1
    print(f"\n{key}" + (" (multi-label, % of tasks)" if multi else ""))
    for k, v in c.most_common():
        print(f"  {v:3d} {100*v/n:5.1f}%  {k}")
for k in ['task_kind', 'framing', 'localization', 'science_knowledge', 'spec_explicitness', 'anti_hardcoding_clause']:
    show(k)
for k in ['symptom', 'contract', 'artifacts_mentioned']:
    show(k, multi=True)
print("\nwords median", st.median(r['words'] for r in rows))
fields = C(r['labels'].get('scientific_field', '').lower() for r in rows)
print("\nfields", fields.most_common(40))
print("\ncontract pairs", C(tuple(sorted(r['labels']['contract'])) for r in rows).most_common(10))
