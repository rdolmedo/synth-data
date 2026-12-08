"""Final PaperBench Code-Dev trace set (#714): one keep/exclude index over the pilot and production campaigns.

Keep = a usable, finalized export with a non-empty submission whose session ended normally or at the hard context limit
(kept per the user 12-04, marked hard_limit=true). Excluded: sessions whose in-flight request the server aborted or
failed (server_error: 15 at rotation 2), the tail-cut session (tail_cut), attempts that failed before the agent ran
(not_usable; their retries are kept), empty submissions.
Reads through synth.archive (packed shards or attempt dirs, consistently). Run with the repo root on PYTHONPATH:
PYTHONPATH=<repo> python3 build_index.py OUT_DIR
"""
import concurrent.futures as cf
import json
import re
import sys
import zipfile
from pathlib import Path

from synth import archive

ROOT = Path('/data/aai/tbench/synth')
CAMPAIGNS = {
    '20261204-deepseek-v41-flash-1017-paperbench-pilot1-s1': ('pilot', 's1'),
    '20261204-deepseek-v41-flash-1017-paperbench-pilot1-s2': ('pilot', 's2'),
    '20261204-deepseek-v41-flash-1017-paperbench-prod-s1': ('prod', 's1'),
    '20261204-deepseek-v41-flash-1017-paperbench-prod-s2': ('prod', 's2'),
}


def session_stats(sessions):
    """Turns, compactions, CPU-cap hits, the last assistant stop, and how the session ended:
    stop (the agent finished), hard_limit (s1: the harness's "context cap reached" message; s2: the guard's
    "exceeds the context window" 400 after the last compaction), server_error (the server aborted or failed the
    in-flight request: rotation 2 stopping sbp-analysis-b, 12-04 09:06), tail_cut (ended mid tool call), or none."""
    turns = compactions = cpu = 0
    last = {}
    for s in sessions:
        for line in s['text'].split('\n'):   # not splitlines(): JSON strings may hold U+2028 etc.
            if not line.strip():
                continue
            x = json.loads(line)
            if x.get('type') == 'compaction':
                compactions += 1
            if x.get('type') != 'message':
                continue
            m = x['message']
            if m.get('role') == 'assistant':
                turns += 1
                last = m
            elif m.get('role') == 'toolResult' and 'CPU time limit exceeded' in json.dumps(m.get('content')):
                cpu += 1
    stop, err = last.get('stopReason'), last.get('errorMessage') or ''
    text = json.dumps(last.get('content') or '')
    if 'context cap reached' in text or 'exceeds the context window' in err:
        ending = 'hard_limit'
    elif stop == 'stop':
        ending = 'stop'
    elif stop == 'error':
        ending = 'server_error'
    elif stop == 'toolUse':
        ending = 'tail_cut'
    else:
        ending = 'none'
    return {'turns': turns, 'compactions': compactions, 'cpu_hits': cpu, 'stop': stop, 'ending': ending,
            'error': err[:200] or None}


def submission_files(root, uid, zips, names):
    """Submission file list (verifier/all_files.txt, else git ls-files in files.txt) from the dir or the shard."""
    raw = root / 'train' / 'raw' / uid
    for rel in ('all_files.txt', 'files.txt'):
        hits = sorted(raw.glob(f'harbor/*/verifier/{rel}'))
        if hits:
            return hits[0].read_text(errors='replace').split()
        for z, nameset in zip(zips, names):
            cand = [n for n in nameset.get(uid, []) if n.endswith(f'/verifier/{rel}')]
            if cand:
                return z.read(sorted(cand)[0]).decode(errors='replace').split()
    return None


def rows(campaign):
    stage, protocol = CAMPAIGNS[campaign]
    root = ROOT / campaign
    zips, names = [], []
    try:
        index = archive.load_index(root)
        for shard in index.get('shards', {}).values():
            z = zipfile.ZipFile(archive.folder(root, 'train') / shard['zip'])
            byuid = {}
            for n in z.namelist():
                if '/verifier/' in n:
                    byuid.setdefault(n.split('/', 1)[0], []).append(n)
            zips.append(z)
            names.append(byuid)
    except (OSError, ValueError, KeyError):
        pass
    out = []
    for line in archive.iter_attempts(root, check='warn', log=lambda *a: None):
        rec = line.get('record') or {}
        st = session_stats(line.get('sessions') or [])
        files = submission_files(root, line['id'], zips, names)
        if files is not None and 'fatal:' in ' '.join(files[:2]):
            files = None   # pilot-era git-only snapshot of a submission never put under git: unknown, not empty
        files = [f[2:] if f.startswith('./') else f for f in (files or [])] if files is not None else None
        reason = None
        if not archive.usable(rec):
            reason = 'not_usable'
        elif st['ending'] not in ('stop', 'hard_limit'):
            reason = st['ending']
        elif files is not None and not files:
            reason = 'empty_submission'
        out.append({'campaign': campaign, 'stage': stage, 'protocol': protocol, 'id': line['id'],
                    'task': line.get('task'), 'tokens': rec.get('tokens') or 0, 'keep': reason is None,
                    'exclude_reason': reason, 'hard_limit': st['ending'] == 'hard_limit', **st, 'files': None if files is None else len(files),
                    'readme': None if files is None else any(f.lower() == 'readme.md' for f in files),
                    'snapshot': files is not None, 'reward': line.get('reward'),
                    'verifier_infra_failure': line.get('verifier_infra_failure')})
    return out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with cf.ProcessPoolExecutor(len(CAMPAIGNS)) as ex:
        allrows = [r for rs in ex.map(rows, CAMPAIGNS) for r in rs]
    with open(out / 'index.jsonl', 'w') as f:
        for r in allrows:
            f.write(json.dumps(r) + '\n')
    summary = {}
    for (stage, protocol) in sorted(set(CAMPAIGNS.values())):
        rs = [r for r in allrows if (r['stage'], r['protocol']) == (stage, protocol)]
        kept = [r for r in rs if r['keep']]
        reasons = {}
        for r in rs:
            if not r['keep']:
                reasons[r['exclude_reason']] = reasons.get(r['exclude_reason'], 0) + 1
        summary[f'{stage}-{protocol}'] = {'attempts': len(rs), 'kept': len(kept),
                                          'kept_tokens': sum(r['tokens'] for r in kept),
                                          'excluded_tokens': sum(r['tokens'] for r in rs if not r['keep']),
                                          'excluded': reasons,
                                          'kept_readme': sum(bool(r['readme']) for r in kept),
                                          'kept_hard_limit': sum(r['hard_limit'] for r in kept),
                                          'kept_no_snapshot': sum(not r['snapshot'] for r in kept)}
    kept = [r for r in allrows if r['keep']]
    s1 = {r['task'] for r in kept if r['protocol'] == 's1'}
    s2 = {r['task'] for r in kept if r['protocol'] == 's2'}
    summary['total'] = {'kept': len(kept), 'kept_tokens': sum(r['tokens'] for r in kept),
                        'kept_hard_limit': sum(r['hard_limit'] for r in kept),
                        'all_tokens': sum(r['tokens'] for r in allrows), 'tasks_kept': len(s1 | s2),
                        'tasks_with_both_protocols': len(s1 & s2)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
