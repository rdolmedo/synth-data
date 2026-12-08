"""How did every finished trace session end? Final assistant stopReason (+ errorMessage) per attempt, from the packed
raw zips and the unpacked raw dirs. Writes <out>.jsonl and prints counts + non-'stop' endings with their end time."""
import collections, glob, json, os, re, sys, zipfile
camp, out = sys.argv[1], sys.argv[2]
T = f'/data/aai/tbench/synth/{camp}/train'
idx = json.load(open(f'{T}/attempts/index.json'))
finished = set(idx['attempts']) | {r['id'] for r in json.load(open(f'{T}/manifest.json')).get('records', []) if r.get('finalized')}
def last_end(lines):
    end = None
    for l in lines:
        try: e = json.loads(l)
        except ValueError: continue
        m = e.get('message') or {}
        if e.get('type') == 'message' and m.get('role') == 'assistant':
            end = {'stop': m.get('stopReason'), 'error': (m.get('errorMessage') or '')[:300], 'ts': e.get('timestamp'),
                   'text_len': sum(len(c.get('text', '') or c.get('thinking', '') or '') for c in (m.get('content') or []) if isinstance(c, dict))}
    return end
uid_re = re.compile(r'(deepseek-v41-flash-1017-[^/]*-a\d+-r\d+)/')
res = {}
for z in sorted(glob.glob(f'{T}/attempts/raw-*.zip')):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if '/agent/pi/sessions/' in n and n.endswith('.jsonl'):
                m = uid_re.search(n)
                if m: res.setdefault(m.group(1), []).append(last_end(zf.read(n).decode('utf-8', 'replace').splitlines()))
for f in glob.glob(f'{T}/raw/*/harbor/*/agent/pi/sessions/*.jsonl'):
    m = uid_re.search(f)
    if m and m.group(1) in finished: res.setdefault(m.group(1), []).append(last_end(open(f, errors='replace').read().splitlines()))
c = collections.Counter(); bad = []
with open(out, 'w') as fo:
    for uid in sorted(finished):
        ends = [e for e in res.get(uid, []) if e]
        e = max(ends, key=lambda x: x.get('ts') or '') if ends else None
        stop = e['stop'] if e else 'no-session'
        c[stop] += 1
        rec = {'uid': uid, **(e or {'stop': 'no-session'})}
        fo.write(json.dumps(rec) + '\n')
        if stop != 'stop': bad.append(rec)
print(camp, 'finished', len(finished), dict(c))
for r in sorted(bad, key=lambda r: r.get('ts') or ''):
    print(' ', (r.get('ts') or '')[:19], r['stop'], r['uid'].split('-train-')[-1], '|', r.get('error', '')[:110])
