"""Final contamination gate, step 2: judge the export's 13-gram hits.

  python3 -I gate.py pairs RECORDS_DIR     gate_hits of both heads -> decontam/pairs_gate.jsonl (new pairs only)
  (then: decontam_judge.py --pairs decontam/pairs_gate.jsonl; decontam_judge.py --finalize)
  python3 -I gate.py clear RECORDS_DIR     pool ids whose every gate pair was judged related/different ->
                                          decontam/gate_cleared.txt (export.py lets them pass); prints the outcome
Then re-run export.py: cleared ids pass, ids the judge blocked are dropped.
"""
import json
import os
import sys

ROOT = '/data/aai/imobench-synth'


def hits(d):
    for h in ('imo_answer', 'imo_proof'):
        p = os.path.join(d, f'{h}.gate_hits.jsonl')
        if os.path.exists(p):
            for l in open(p):
                yield json.loads(l)


def verdicts():
    v = {}
    for l in open(f'{ROOT}/decontam/verdicts.jsonl'):
        x = json.loads(l)
        v.setdefault((x['test_id'], x['pool_id']), x['verdict'])
    return v


def main():
    cmd, d = sys.argv[1], sys.argv[2]
    v = verdicts()
    if cmd == 'pairs':
        out, n = {}, 0
        for g in hits(d):
            for t in g['test_ids']:
                if (t, g['pool_id']) not in v:
                    out[(t, g['pool_id'])] = {'test_id': t, 'pool_id': g['pool_id'], 'via': 'gate13'}
        with open(f'{ROOT}/decontam/pairs_gate.jsonl', 'w') as f:
            for p in out.values():
                f.write(json.dumps(p) + '\n')
        print(len(out), 'new gate pairs')
    else:
        pids, bad = {}, set()
        for g in hits(d):
            for t in g['test_ids']:
                x = v.get((t, g['pool_id']))
                pids.setdefault(g['pool_id'], []).append(x)
                if x in ('same', 'modified'):
                    bad.add(g['pool_id'])
        cleared = sorted(p for p, xs in pids.items() if p not in bad and all(x in ('related', 'different') for x in xs))
        unjudged = sorted(p for p, xs in pids.items() if p not in bad and any(x is None for x in xs))
        cp = f'{ROOT}/decontam/gate_cleared.txt'
        old = set(open(cp).read().split()) if os.path.exists(cp) else set()
        with open(cp, 'w') as f:
            f.write('\n'.join(sorted(old | set(cleared))) + '\n')
        print(f'gate pool ids {len(pids)}: cleared {len(cleared)}, blocked {len(bad)}, unjudged {len(unjudged)}')
        if bad:
            print('blocked by the gate:', sorted(bad)[:50])


if __name__ == '__main__':
    main()
