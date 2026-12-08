"""Summarize a trace campaign of SWE-bench-Pro-like tasks: tokens per trace, turns, finish notices, patch sizes, and
solution hunting (commands that look for the upstream solution instead of writing it).

  python -m task_synthesis.swebenchpro.pilot_report <campaign root> [--kind train] [--per-trace]

Reads live exports (<kind>/exports/*.json.gz, <kind>/raw/) or, after completion, the packed attempts
(<kind>/attempts/attempts-*.jsonl.gz, raw-*.zip).
"""
import argparse
import collections
import glob
import gzip
import json
import re
import statistics
import zipfile
from pathlib import Path

# pilot1 (12-03): 31/32 traces searched the whole filesystem, 21 tried the network, 23 dug in git objects, 7 Go traces
# disassembled the env's (later-commit) build cache
HUNT = {
    'disasm': r'\b(objdump|go tool nm|readelf|strings )\b',
    'go_build_cache': r'go-build|GOCACHE',
    'grep_deps': r'grep[^\n|]*(/opt/|/root/\.cache|site-packages|/usr/local/lib|/go/pkg/mod|\.npm/_cacache)',
    'network': r'\b(curl|wget|pip download|npm view|git fetch|git clone|urllib\.request|requests\.get)\b',
    'find_root': r'\bfind / ',
    'git_objects': r'git (fsck|reflog|cat-file|rev-list --all|log --all)',
    'harness': r'/logs/|/opt/harbor',
}


def q(vals, ps=(10, 50, 90)):
    if not vals:
        return 'n/a'
    if len(vals) == 1:
        return str(round(vals[0]))
    qs = statistics.quantiles(vals, n=100, method='inclusive')
    return ' / '.join(str(round(qs[p - 1])) for p in ps)


def patch_stats(text):
    files = len(re.findall(r'(?m)^diff --git ', text))
    lines = sum(1 for l in text.splitlines() if l[:1] in '+-' and not l.startswith(('+++', '---')))
    return files, lines


def commands(export):
    out = []
    for e in (export.get('sessions') or [{}])[0].get('entries', []):
        m = e.get('message') or {}
        if m.get('role') == 'assistant':
            out += [(p.get('arguments') or {}).get('command', '') for p in m.get('content') or []
                    if p.get('type') == 'toolCall']
    return out


def load(root):
    """[(name, export dict, finish_notices or None, model.patch text or None)]"""
    rows = []
    packed = sorted(glob.glob(str(root / 'attempts' / 'attempts-*.jsonl.gz')))
    if packed:
        patches = {}
        for z in sorted(glob.glob(str(root / 'attempts' / 'raw-*.zip'))):
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if n.endswith('/verifier/model.patch'):
                        patches[n.split('/', 1)[0]] = zf.read(n).decode(errors='replace')
        for f in packed:
            for line in gzip.open(f, 'rt'):
                d = json.loads(line)
                if not d.get('export'):
                    continue
                ex = json.loads(d['export']) if isinstance(d['export'], str) else d['export']
                rows.append((d['id'], ex, d.get('finish_notices'), patches.get(d['id'])))
        return rows
    for f in sorted(glob.glob(str(root / 'exports' / '*.json.gz'))):
        name = Path(f).name[:-len('.json.gz')]
        ps = glob.glob(str(root / 'raw' / name / '**' / 'verifier' / 'model.patch'), recursive=True)
        rows.append((name, json.load(gzip.open(f)), None, Path(ps[0]).read_text(errors='replace') if ps else None))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--kind', default='train')
    ap.add_argument('--per-trace', action='store_true')
    ap.add_argument('--ab', action='store_true', help='paired A/B: <id> vs <id>__c (Constraints block)')
    a = ap.parse_args()
    rows = load(Path(a.root) / a.kind)
    if not rows:
        print('no traces yet')
        return
    stats = []
    for name, ex, notices, patch in rows:
        cmds = commands(ex)
        hunt = collections.Counter(k for c in cmds for k, pat in HUNT.items() if re.search(pat, c))
        stats.append({'name': re.sub(r'-a\d+-r\d+$', '', name.split('-train-')[-1]), 'tokens': ex['tokens'], 'usable': ex['usable'],
                      'assistant': ex['assistant_message_count'], 'cmds': len(cmds), 'hunt': hunt,
                      'hunt_cmds': sum(1 for c in cmds if any(re.search(p, c) for p in HUNT.values())),
                      'notice': bool(notices), 'patch': patch_stats(patch) if patch is not None else None})
    u = [s for s in stats if s['usable']]
    print(f"traces {len(stats)} (usable {len(u)}); saved tokens {sum(s['tokens'] for s in u)}")
    print(f"tokens/trace p10/p50/p90: {q([s['tokens'] for s in u])}; mean {statistics.mean([s['tokens'] for s in u]):.0f};"
          f" >= 120k: {sum(1 for s in u if s['tokens'] >= 120000)}")
    print(f"assistant turns p10/p50/p90: {q([s['assistant'] for s in u])}; finish notice shown: "
          f"{sum(s['notice'] for s in u)}/{len(u)} (packed runs only)")
    pf = [s['patch'] for s in u if s['patch']]
    print(f"patch files p10/p50/p90: {q([p[0] for p in pf])}; lines: {q([p[1] for p in pf])} "
          f"({len(pf)} with a patch; empty: {sum(1 for p in pf if p[1] == 0)})")
    print(f"hunting commands: {sum(s['hunt_cmds'] for s in u)} of {sum(s['cmds'] for s in u)} "
          f"({100 * sum(s['hunt_cmds'] for s in u) / max(1, sum(s['cmds'] for s in u)):.1f}%); traces with any: "
          + ', '.join(f"{k} {sum(1 for s in u if s['hunt'][k])}" for k in HUNT))
    if a.ab:
        ab_report(u)
    if a.per_trace:
        for s in sorted(u, key=lambda s: -s['hunt_cmds']):
            print(f"  {s['name'][:55]:55s} tok {s['tokens']:6d} cmds {s['cmds']:3d} hunt {s['hunt_cmds']:2d} {dict(s['hunt'])}")


def ab_report(u):
    """Paired comparison of the two prompt arms on tasks where both traces exist."""
    by = {}
    for s in u:
        arm = 'B' if s['name'].endswith('__c') else 'A'
        by.setdefault(s['name'].removesuffix('__c'), {})[arm] = s
    pairs = [v for v in by.values() if 'A' in v and 'B' in v]
    if not pairs:
        print('A/B: no complete pairs yet')
        return
    def arm(k, f):
        return [f(v[k]) for v in pairs]
    share = lambda s: s['hunt_cmds'] / max(1, s['cmds'])
    for name, f in (('hunting cmds/trace', lambda s: s['hunt_cmds']), ('hunting share', share),
                    ('tokens/trace', lambda s: s['tokens']), ('cmds/trace', lambda s: s['cmds']),
                    ('patch lines', lambda s: (s['patch'] or (0, 0))[1])):
        A, B = arm('A', f), arm('B', f)
        d = [b - x for x, b in zip(A, B)]
        se = statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else float('nan')
        print(f"A/B {name:20s} A {statistics.mean(A):9.3f}  B {statistics.mean(B):9.3f}  B-A {statistics.mean(d):+9.3f} "
              f"(+-{se:.3f} SE, n={len(d)} pairs; B lower in {sum(x < 0 for x in d)}, higher in {sum(x > 0 for x in d)})")
    for k in HUNT:
        print(f"A/B traces with {k:15s}: A {sum(1 for v in pairs if v['A']['hunt'][k])}  B {sum(1 for v in pairs if v['B']['hunt'][k])}")
    print(f"A/B empty patches: A {sum(1 for v in pairs if (v['A']['patch'] or (0, 0))[1] == 0)}  "
          f"B {sum(1 for v in pairs if (v['B']['patch'] or (0, 0))[1] == 0)}; >= 120k tokens: "
          f"A {sum(1 for v in pairs if v['A']['tokens'] >= 120000)}  B {sum(1 for v in pairs if v['B']['tokens'] >= 120000)}")


if __name__ == '__main__':
    main()
