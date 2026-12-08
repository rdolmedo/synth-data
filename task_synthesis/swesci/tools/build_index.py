"""Final SWE-bench-Science-style trace set (#712): one keep/exclude index over the pilot and production campaigns.

Keep = a usable, finalized export whose session ended normally ('stop') or at the hard context limit (the harness's
"context cap reached" message: s1, or s2's last window; kept and marked hard_limit=true, as for PaperBench #714).
Excluded (exclude_reason):
  server_error        the server aborted or failed the in-flight request (pool rotations: 21 at 01:21 UTC 12-04 before
                      the #713 failover existed, 3 at later rotations)
  compaction_failed   s2: the guard refused a request as over the context window before the 2nd compaction (0 or 1
                      done): the compaction's summary hit summary_max_tokens (16384) and the context overflowed
  killed_mid_session  the session ended inside a tool call: the controller's tail rule, operator-moved attempts, Pi EIO
  not_usable          the exporter marked it unusable (no session: failed before the agent ran; retries are kept)
The same ids are in /data/aai/swebench-science/traces/exclude-traces.jsonl (tools/build_exclude.py), which is what
the Mochi SFT build used.
Patch stats come from verifier/model.patch (test.sh records the agent's diff; there is no verifier, reward is always 0).
Reads through synth.archive (packed shards or attempt dirs, consistently). Run with the repo root on PYTHONPATH:
PYTHONPATH=<repo> python3 build_index.py OUT_DIR
"""
import concurrent.futures as cf
import json
import sys
import zipfile
from pathlib import Path

from synth import archive

ROOT = Path('/data/aai/tbench/synth')
P = '20261204-deepseek-v41-flash-1017-swesci-'
CAMPAIGNS = {P + 'pilot1-s1': ('pilot', 's1'), P + 'pilot1-s2': ('pilot', 's2'),
             P + 'prod-s1': ('prod', 's1'), P + 'prod-s2': ('prod', 's2')}


def session_stats(sessions):
    """Turns, compactions, the last assistant stop, and how the session ended (see the module docstring)."""
    turns = compactions = 0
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
    stop, err = last.get('stopReason'), last.get('errorMessage') or ''
    text = json.dumps(last.get('content') or '')
    if not sessions:
        ending = 'no_session'
    elif stop == 'stop' and 'context cap reached' in text:
        ending = 'hard_limit'
    elif stop == 'stop':
        ending = 'stop'
    elif 'context window' in err:
        ending = 'compaction_failed'
    elif stop == 'error':
        ending = 'server_error'
    elif stop == 'toolUse':
        ending = 'killed_mid_session'
    else:
        ending = 'none'
    return {'turns': turns, 'compactions': compactions, 'stop': stop, 'ending': ending, 'error': err[:200] or None}


def patch_stats(text):
    paths, add, rm = [], 0, 0
    for line in text.split('\n'):
        if line.startswith('diff --git '):
            paths.append(line.split(' b/', 1)[-1])
        elif line.startswith('+') and not line.startswith('+++'):
            add += 1
        elif line.startswith('-') and not line.startswith('---'):
            rm += 1
    return {'patch_files': len(paths), 'patch_added': add, 'patch_removed': rm, 'patch_paths': paths}


def model_patch(root, uid, zips, names):
    raw = root / 'train' / 'raw' / uid
    hits = sorted(raw.glob('harbor/*/verifier/model.patch'))
    if hits:
        return hits[0].read_text(errors='replace')
    for z, byuid in zip(zips, names):
        cand = byuid.get(uid)
        if cand:
            return z.read(cand).decode(errors='replace')
    return None


def rows(campaign):
    stage, protocol = CAMPAIGNS[campaign]
    root = ROOT / campaign
    zips, names = [], []
    try:
        for shard in archive.load_index(root).get('shards', {}).values():
            z = zipfile.ZipFile(archive.folder(root, 'train') / shard['zip'])
            names.append({n.split('/', 1)[0]: n for n in z.namelist() if n.endswith('/verifier/model.patch')})
            zips.append(z)
    except (OSError, ValueError, KeyError):
        pass
    out = []
    for line in archive.iter_attempts(root, check='warn', log=lambda *a: None):
        rec = line.get('record') or {}
        st = session_stats(line.get('sessions') or [])
        patch = model_patch(root, line['id'], zips, names)
        reason = None
        if not archive.usable(rec):
            reason = 'not_usable'
        elif st['ending'] not in ('stop', 'hard_limit'):
            reason = st['ending']
        ps = patch_stats(patch) if patch is not None else {'patch_files': None, 'patch_added': None,
                                                             'patch_removed': None, 'patch_paths': None}
        wr = line.get('worker_result') or {}
        wall = (wr['finished_at'] - wr['started_at']) if wr.get('finished_at') and wr.get('started_at') else None
        out.append({'campaign': campaign, 'stage': stage, 'protocol': protocol, 'id': line['id'],
                    'task': line.get('task'), 'tokens': rec.get('tokens') or 0, 'keep': reason is None,
                    'exclude_reason': reason, 'hard_limit': st['ending'] == 'hard_limit', **st, **ps,
                    'wall_sec': None if wall is None else round(wall), 'reward': line.get('reward')})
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
                                          'kept_hard_limit': sum(r['hard_limit'] for r in kept),
                                          'kept_empty_patch': sum(r['patch_files'] == 0 for r in kept),
                                          'kept_no_patch_file': sum(r['patch_files'] is None for r in kept)}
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
