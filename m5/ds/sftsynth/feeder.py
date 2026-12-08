"""sft-synth feeder: every --every s, batch the generators' new accepted problems that no task file holds yet into a
new trace run (HLE/SciCode: gen_flat CPU job on the flat registry file; CritPt: bundle + launch_pi run on --pi-registry).
A batch waits until it has --min-batch problems (or --flush). Task files: tasks/feed<k>/; state = the task files.
  python feeder.py [--once] [--flush] [--no-critpt]
"""
import argparse, glob, json, os, subprocess, sys, time
from pathlib import Path

S = Path('/data/aai/sftsynth')
CODE = '/opt/aai/worktrees/sft-synth'
PY = '/home/user/python-3.11/bin/python3'
SP = '/data/aai/venvs/m5-scicode/bin/python'
HB = '/opt/aai/venvs/harbor/bin/python'
GEN = {'hle': [S / 'hle/gen'], 'critpt': [S / 'critpt/gen/new1', S / 'critpt/gen/new2'], 'scicode': [S / 'scicode/gen/new1']}
MIN = {'hle': 300, 'critpt': 200, 'scicode': 100}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def fed(source):
    ids = set()
    for d in S.glob('tasks/*'):
        if source == 'hle' and (d / 'hle.jsonl').exists():
            ids |= {json.loads(l)['rid'].split(':', 1)[1] for l in open(d / 'hle.jsonl')}
        if source == 'scicode' and (d / 'scicode.jsonl').exists():
            ids |= {json.loads(l)['problem_id'] for l in open(d / 'scicode.jsonl')}
        if source == 'critpt' and (d / 'critpt.txt').exists():
            ids |= set((d / 'critpt.txt').read_text().split())
    return ids


def run(cmd, **kw):
    r = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True, **kw)
    if r.returncode:
        log('FAILED', ' '.join(cmd)[:200], r.stderr[-800:])
        raise SystemExit(1)
    return r.stdout


def next_dir():
    k = 1 + max([int(p.name[4:]) for p in S.glob('tasks/feed*') if p.name[4:].isdigit()] or [0])
    return S / 'tasks' / f'feed{k}', f'feed{k}'


def feed(source, a):
    py = SP if source == 'scicode' else PY
    lines = []
    for i, g in enumerate(GEN[source]):
        if not any(g.glob('problems*/b*.jsonl')) and not (g / 'problems.jsonl').exists() and not (g / 'specs.jsonl').exists():
            continue   # a generator dir with no output yet
        cand = S / 'cands' / f'{source}-fresh-all{"" if i == 0 else i + 1}.jsonl'
        run([py, '-m', 'm5.ds.extra', 'fresh', source, '--gen', str(g), '--out', str(cand)])
        lines += list(open(cand))
    done = fed(source)
    key = 'id' if source == 'hle' else 'problem_id'
    new = [l for l in lines if json.loads(l)[key] not in done]
    if source == 'critpt':   # parallel generator dirs: a seed paper used in both keeps its first fed problem only
        papers = set()
        for f in S.glob('tasks/*/critpt_problems.jsonl'):
            papers |= {json.loads(l)['arxiv_id'] for l in open(f)}
        uniq = []
        for l in new:
            a_ = json.loads(l)['arxiv_id']
            if a_ not in papers:
                papers.add(a_)
                uniq.append(l)
        if len(uniq) < len(new):
            log('critpt', len(new) - len(uniq), 'dropped: seed paper already used')
        new = uniq
    if not new or (len(new) < MIN[source] and not a.flush):
        log(source, len(new), 'new (waiting)')
        return
    d, name = next_dir()
    d.mkdir(parents=True)
    part = d / f'{source}-cands.jsonl'
    part.write_text(''.join(new))
    log(source, run([py, '-m', 'm5.ds.extra', 'tasks', source, '--cands', str(part), '--out', str(d)]).strip())
    sub = [str(S / 'jobs/submit.sh')]
    if source in ('hle', 'scicode'):
        workers = '1500' if source == 'hle' else '400'
        out = run(sub + [f'flat-{source}-{name}', '2', '8', '4', HB, '--', '-m', 'm5.ds.gen_flat', source, '--registry',
                         f'file:{S}/flat_registries.txt', '--tasks', str(d / f'{source}.jsonl'), '--out', str(S / 'gen'),
                         '--workers', workers])
        log(source, name, out.strip().splitlines()[-1])
    else:
        bundle = S / 'bundles' / f'critpt-{name}.tar'
        run([HB, '-m', 'm5.critpt.traces', 'bundle', '--problems', str(d / 'critpt_problems.jsonl'), '--out', str(bundle)],
            env={**os.environ, 'AA_RUNS_ROOT': str(S / 'runs')})
        out = run([HB, '-m', 'm5.ds.launch_pi', 'critpt', '--registry', a.pi_registry, '--run-id', name, '--tasks',
                   str(d / 'critpt.txt'), '--bundle', str(bundle), '--runs-root', str(S / 'runs'),
                   '--max-in-flight', str(a.pi_in_flight), '--burst', '64'])
        log('critpt', name, out.strip().splitlines()[-1][:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=1200)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--flush', action='store_true')
    ap.add_argument('--sources', default='hle,scicode,critpt')
    ap.add_argument('--pi-registry', default='sftsyn-a')
    ap.add_argument('--pi-in-flight', type=int, default=200)
    a = ap.parse_args()
    while True:
        if (S / 'FEEDER.STOP').exists():
            log('FEEDER.STOP'); return
        for s in a.sources.split(','):
            try:
                feed(s, a)
            except SystemExit:
                log(s, 'feed failed; retry next tick')
        if a.once:
            return
        time.sleep(a.every)


if __name__ == '__main__':
    main()
