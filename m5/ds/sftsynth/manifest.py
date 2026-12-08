"""Manifest of the delivered sft-synth records set: per source tasks, records, unique Snowball tokens (final pools),
Lightning tokens estimated with sft-speed's #643-shortfall ratios, and provenance counts."""
import collections, json
from pathlib import Path
S = Path('/data/aai/sftsynth')
TARGET = {'hle': 287e6, 'critpt': 235e6, 'scicode': 183e6}                      # Snowball tokens, sft-speed COORD
LIGHT = {'hle': 296 / 287, 'critpt': 250 / 235, 'scicode': 188 / 183}            # Lightning / Snowball (same table)
SURPLUS = {'pilot', 'prod1', 'prod1b'}

def task_dirs(src):
    out = {}
    for d in sorted(S.glob('tasks/*')):
        if d.name == 'final':
            continue
        f = d / {'hle': 'hle.jsonl', 'scicode': 'scicode.jsonl', 'critpt': 'critpt.txt'}[src]
        if not f.exists():
            continue
        if src == 'critpt':
            for i in f.read_text().split():
                out.setdefault(f'critpt:{i}', d.name)
        else:
            for l in open(f):
                out.setdefault(json.loads(l)['group'], d.name)
    return out

m = {'name': 'sftsynth-v1', 'date': '2026-11-26', 'root': str(S),
     'layout': 'records/{flat,pi,fin_pi}/<suite>.jsonl = m5/ds/records.py format (read like /data/aai/m5ds/records); '
               'pool/<suite> = Snowball render pools (m5/ds/pool.py); tasks/final/<suite>.txt = task groups',
     'teacher': 'deepseek-v41-flash-1017, reasoning effort max, temperature 1.0, top_p 0.95, M=2 traces per task',
     'protocol': 'm5ds (m5/ds): common.TRAIN_CAP/ALLOW caps in Super tokens, teacher_headroom 1.15, single-turn finishing '
                 'up to 4 attempts in gen_flat, Pi finishing round 2 (rounds 3-4 skipped: < 300 traces, no tails), '
                 'records.py rules; CritPt task kept only if trace 1 submitted (M5 CritPt rule, teacher swapped)',
     'sources': {}}
stats = json.loads((S / 'build/select.json').read_text())
for src in ('hle', 'critpt', 'scicode'):
    pool = json.loads((S / 'pool' / src / 'stats.json').read_text())
    groups = set((S / 'tasks/final' / f'{src}.txt').read_text().split())
    td = task_dirs(src)
    prov = collections.Counter('m5_surplus' if td.get(g) in SURPLUS else 'fresh_generation' for g in groups)
    idx = [json.loads(l) for l in open(S / 'pool' / src / 'index.jsonl')]
    replaced = {r['replaces'] for r in idx if r.get('replaces')}
    tok = sum(r['n_tokens'] for r in idx if r['id'] not in replaced)   # a finished trace replaces its original
    m['sources'][src] = {'tasks': len(groups), 'records': pool['records'], 'unique_snowball_tokens': tok,
                         'target_snowball_tokens': int(TARGET[src]), 'pct_of_target': round(100 * tok / TARGET[src], 1),
                         'est_lightning_tokens': int(tok * LIGHT[src]), 'loss_tokens_snowball': pool['loss_tokens'],
                         'provenance': dict(prov), 'selection': stats.get(src)}
(S / 'MANIFEST.json').write_text(json.dumps(m, indent=1))
print(json.dumps({k: {x: v[x] for x in ('tasks', 'records', 'unique_snowball_tokens', 'pct_of_target', 'est_lightning_tokens', 'provenance')}
                  for k, v in m['sources'].items()}, indent=1))
