"""Automatic checks for a generation dir: statuses, lengths vs HealthBench, mix, language, simulated-user hygiene, tokens.
Usage: python3 -I check.py <gen dir> [--pylib <dir with langdetect>]"""
import collections as C
import json
import re
import statistics as st
import sys

d = sys.argv[1]
rows = [json.loads(l) for l in open(f'{d}/convs.jsonl', encoding='utf-8', errors='replace') if l.strip().endswith('}')]
ok = [r for r in rows if r.get('status') == 'ok']
HB = json.load(open('/data/aai/healthbench-synth/vocab/fitted.json'))
q = lambda xs: tuple(sorted(xs)[int(p * (len(xs) - 1))] for p in (.25, .5, .75, .9)) if xs else ()
print(f'{d}: {len(rows)} conversations; status {dict(C.Counter(r.get("status", "?").split(":")[0] for r in rows))}')
bad = C.Counter(r['status'] for r in rows if r.get('status') != 'ok')
if bad:
    print('  non-ok:', dict(bad.most_common(6)))

hb_first = [t['len_first'] for t in HB['tuples']]
hb_later = [x for t in HB['tuples'] for x in t['len_later']]
first = [len(r['messages'][0]['content'].split()) for r in ok]
later = [len(m['content'].split()) for r in ok for m in r['messages'][2::2]]
print(f'opening words p25/50/75/90: ours {q(first)}  HB {q(hb_first)}')
print(f'later user words p25/50/75/90: ours {q(later)}  HB {q(hb_later)}')
tgt = [(len(r['messages'][0]['content'].split()), r['slot'].get('opening_length_words')) for r in ok if r['slot'].get('opening_length_words')]
if tgt:
    ratio = [a / b for a, b in tgt]
    print(f'opening/target ratio p25/50/75/90: {tuple(round(x, 2) for x in q(ratio))}')
print('n_user ours', sorted(C.Counter(r['slot']['n_user'] for r in rows).items()))
print('theme ours', C.Counter(r['slot']['theme'] for r in rows).most_common())
print('asker ours', C.Counter(r['slot']['asker_role'] for r in rows).most_common())
print('specialty ours', C.Counter(r['slot']['specialty'] for r in rows).most_common(10))
print('topics: distinct', len({(r['slot'].get('topic') or {}).get('concern') for r in rows}), 'missing', sum(1 for r in rows if not r['slot'].get('topic')))

if '--pylib' in sys.argv:
    sys.path.insert(0, sys.argv[sys.argv.index('--pylib') + 1])
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0
    name2 = {'English': 'en', 'Spanish': 'es', 'Portuguese': 'pt', 'French': 'fr', 'Russian': 'ru', 'Chinese (Simplified)': 'zh-cn',
             'Hindi': 'hi', 'Italian': 'it', 'German': 'de', 'Arabic': 'ar', 'Turkish': 'tr', 'Korean': 'ko', 'Japanese': 'ja'}
    mism = []
    for r in ok:
        want = name2.get(r['slot']['language'])
        if not want:
            continue
        try:
            got = detect(' '.join(m['content'] for m in r['messages'][0::2]))
        except Exception:  # noqa: BLE001
            got = '?'
        if got != want:
            mism.append((r['id'], want, got))
    print(f'language mismatch (user side): {len(mism)}/{len(ok)}', mism[:5])

sim = [m['content'] for r in ok for m in r['messages'][2::2]]
flags = {
    'ai_self_reference': sum(bool(re.search(r"\bas an ai\b|\bi'?m an ai\b|language model", s, re.I)) for s in sim),
    'markdown_bold_or_bullets': sum(bool(re.search(r'\*\*|^\s*[-*] ', s, re.M)) for s in sim),
    'starts_with_thanks': sum(bool(re.match(r'\s*(thanks|thank you|ok thanks|great,? thanks)', s, re.I)) for s in sim),
    'quotes_or_labels': sum(bool(re.match(r'\s*(user:|message \d|")', s, re.I)) for s in sim),
}
print(f'simulated-user messages {len(sim)}; flags {flags}')
U = C.defaultdict(list)
for r in rows:
    for c in r.get('calls', []):
        U[c['role']].append(c['usage'].get('completion_tokens', 0))
print('DeepSeek completion tokens per call (median/mean):', {k: (st.median(v), round(st.mean(v))) for k, v in U.items()})
tc = [sum(len(m.get('content') or '') + len(m.get('reasoning_content') or '') for m in r['messages']) for r in ok]
if tc:
    print(f'training chars per conversation: median {st.median(tc):,.0f} mean {st.mean(tc):,.0f}; total {sum(tc):,}')
