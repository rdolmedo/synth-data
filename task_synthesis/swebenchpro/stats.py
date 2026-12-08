"""Format statistics of a round's packaged tasks next to SWE-bench Pro V2's, measured with the same code.

  python -m task_synthesis.swebenchpro.stats --round R

Only aggregate numbers of the test set are printed (no task content).
"""
import argparse
import collections
import json
import re
import statistics

from task_synthesis.swebenchpro.mine import ROOT

SECTIONS = {'title': r'^#+\s*title', 'description': r'^#+\s*(description|summary|problem)',
            'expected': r'^#+\s*expected', 'actual/current': r'^#+\s*(actual|current|observed)',
            'steps': r'^#+\s*steps', 'impact': r'^#+\s*impact', 'context': r'^#+\s*additional'}


def parts(text):
    """(statement, requirements, interfaces) of an instruction (Pro V2 layout)."""
    body = text.split('<pr_description>', 1)[-1].split('</pr_description>', 1)[0]
    st, rest = (body.split('\n## Requirements\n', 1) + [''])[:2]
    req, iface = (rest.split('\n## New Interfaces\n', 1) + [''])[:2]
    return st.strip(), req.strip(), iface.strip()


def feats(text):
    st, req, iface = parts(text)
    bullets = [l for l in req.splitlines() if re.match(r'^\s*[-*]\s', l)]
    low = st.lower()
    return {'statement_words': len(st.split()), 'instruction_words': len(text.split()), 'requirements': len(bullets),
            'req_words': statistics.mean([len(b.split()) for b in bullets]) if bullets else 0,
            'must_share': (sum('must' in b for b in bullets) / len(bullets)) if bullets else 0,
            'no_interfaces': 'no new interfaces' in iface.lower(),
            'interfaces': len(re.findall(r'(?mi)^\s*[-*]?\s*\**name\**\s*:', iface)),
            'code_block': '```' in st,
            **{f'sec_{k}': bool(re.search(v, st, re.I | re.M)) for k, v in SECTIONS.items()}}


def summarize(rows):
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        if isinstance(vals[0], bool):
            out[k] = f'{100 * sum(vals) / len(vals):.0f}%'
        else:
            q = statistics.quantiles(vals, n=10) if len(vals) > 1 else [vals[0]] * 9
            out[k] = f'{statistics.median(vals):.0f} (p10 {q[0]:.0f}, p90 {q[8]:.0f})' if k != 'must_share' else \
                f'{100 * statistics.mean(vals):.0f}%'
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--round', required=True)
    a = p.parse_args()
    from task_synthesis.swebenchpro.analyze_testset import instruction
    pro = [feats(instruction(json.loads(x))) for x in open(ROOT / 'testset' / 'v2' / 'default.jsonl')]
    rd = ROOT / 'rounds' / a.round
    syn = [feats((d / 'instruction.md').read_text()) for d in sorted((rd / 'tasks').iterdir())]
    sp, ss = summarize(pro), summarize(syn)
    print(f"{'feature':22s} {'Pro V2 (' + str(len(pro)) + ')':28s} {a.round + ' (' + str(len(syn)) + ')'}")
    for k in sp:
        print(f'{k:22s} {sp[k]:28s} {ss[k]}')
    recs = [json.loads(f.read_text()) for f in sorted((rd / 'authored').glob('*.json'))]
    dec = collections.Counter(r['author'].get('decision') for r in recs)
    acc = [r for r in recs if r['author'].get('decision') == 'accept']
    print(f'\ndecisions: {dict(dec)}; accepted with automatic-check problems: '
          f"{sum(1 for r in acc if r['author'].get('_problems'))}")
    for key in ('task_kind', 'framing', 'scope', 'difficulty_1to5'):
        c = collections.Counter(str(r['author'].get(key)) for r in acc)
        print(f'{key}: ' + ', '.join(f'{k} {100 * v / len(acc):.0f}%' for k, v in c.most_common()))
    c = collections.Counter(r['candidate']['language'] for r in acc)
    print('language: ' + ', '.join(f'{k} {v}' for k, v in c.most_common()))
    src = [r['candidate']['src_lines'] for r in acc]
    nsrc = [r['candidate']['nsrc'] for r in acc]
    print(f'source lines median {statistics.median(src):.0f}, files median {statistics.median(nsrc):.0f}; '
          f"implicit per task median {statistics.median([len(r['author'].get('implicit') or []) for r in acc]):.0f}")
    u = [r['usage'] for r in recs if r.get('usage')]
    print(f"tokens/PR: prompt median {statistics.median([x['prompt'] for x in u]):.0f}, completion median "
          f"{statistics.median([x['completion'] for x in u]):.0f}, total completion {sum(x['completion'] for x in u)}")
    rej = collections.Counter(r['author'].get('reject_reason', '')[:60] for r in recs if r['author'].get('decision') == 'reject')
    print('reject reasons (top):', rej.most_common(8))


if __name__ == '__main__':
    main()
