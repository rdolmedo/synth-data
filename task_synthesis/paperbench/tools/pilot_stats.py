"""Per-session stats for a PaperBench trace campaign: turns, final context, stop, notices, compactions, submission,
CPU-cap hits, wall time, unique tokens. Usage: python3 -I pilot_stats.py CAMPAIGN_DIR [--rows]"""
import glob
import json
import os
import statistics as st
import sys


def text_of(c):
    if isinstance(c, str):
        return c
    return ' '.join(x.get('text', '') for x in c if isinstance(x, dict)) if isinstance(c, list) else ''


def one(raw, rec):
    out = {'task': rec['task'], 'tokens': rec.get('tokens'), 'usable': rec.get('usable')}
    try:
        w = json.load(open(f'{raw}/worker-result.json'))
        out['minutes'] = round((w['finished_at'] - w['started_at']) / 60, 1)
        out['term'] = w.get('termination_reason')
    except (OSError, ValueError, KeyError):
        pass
    sess = sorted(glob.glob(f'{raw}/harbor/pb-*/agent/pi/sessions/*.jsonl'))
    turns = cpu = compactions = 0
    users = []
    last = {}
    for s in sess:
        for line in open(s):
            x = json.loads(line)
            if x.get('type') == 'compaction':
                compactions += 1
            if x.get('type') != 'message':
                continue
            m = x['message']
            if m.get('role') == 'assistant':
                turns += 1
                last = m
            elif m.get('role') == 'toolResult':
                cpu += 'CPU time limit exceeded' in text_of(m.get('content'))
            elif m.get('role') == 'user':
                users.append(text_of(m.get('content'))[:80])
    u = last.get('usage') or {}
    out.update(turns=turns, sessions=len(sess), compactions=compactions, stop=last.get('stopReason'),
               ctx=(u.get('input', 0) + u.get('cacheRead', 0) + u.get('output', 0)), user_msgs=len(users), cpu_hits=cpu)
    fn = glob.glob(f'{raw}/harbor/pi-cont16k/finish-notices.jsonl')
    out['notices'] = sum(1 for _ in open(fn[0])) if fn and os.path.getsize(fn[0]) else 0
    v = glob.glob(f'{raw}/harbor/pb-*/verifier')
    if v:
        # all_files.txt (any submission dir) from task builds after pilot1; before that, git ls-files, which
        # holds git's error text when the agent never ran git init.
        src = f'{v[0]}/all_files.txt' if os.path.exists(f'{v[0]}/all_files.txt') else f'{v[0]}/files.txt'
        files = [f[2:] if f.startswith('./') else f for f in open(src).read().split()] if os.path.exists(src) else []
        if 'fatal:' in ' '.join(files[:2]):
            files, out['no_git'] = [], True
        out['files'] = len(files)
        out['readme'] = any(f.lower() == 'readme.md' for f in files)
        out['commits'] = sum(1 for _ in open(f'{v[0]}/gitlog.txt')) if os.path.exists(f'{v[0]}/gitlog.txt') else 0
        out['py_files'] = sum(f.endswith('.py') for f in files)
    return out


def main():
    d = sys.argv[1]
    man = json.load(open(f'{d}/train/manifest.json'))
    rows = [one(r['raw'], r) for r in man['records']]
    if '--rows' in sys.argv:
        for r in sorted(rows, key=lambda r: r.get('turns', 0)):
            print(json.dumps(r))
    def med(k):
        v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        return (round(st.median(v), 1), min(v), max(v)) if v else None
    print(json.dumps({'n': len(rows), 'usable': sum(bool(r.get('usable')) for r in rows),
                      'tokens_total': sum(r.get('tokens') or 0 for r in rows),
                      **{f'{k} (med,min,max)': med(k) for k in ['tokens', 'turns', 'ctx', 'minutes', 'files', 'py_files', 'commits', 'compactions', 'notices', 'cpu_hits']},
                      'stop': {s: sum(r.get('stop') == s for r in rows) for s in {r.get('stop') for r in rows}},
                      'readme': sum(bool(r.get('readme')) for r in rows), 'empty_submission': sum(r.get('files', 0) == 0 for r in rows),
                      'with_notice': sum(r.get('notices', 0) > 0 for r in rows), 'with_cpu_hit': sum(r.get('cpu_hits', 0) > 0 for r in rows),
                      'term': {t: sum(r.get('term') == t for r in rows) for t in {r.get('term') for r in rows}}}, indent=1))


if __name__ == '__main__':
    main()
