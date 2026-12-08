"""Rebuild traces/exclude-traces.jsonl (one JSON object per line) from scan_ends.py outputs.
Excluded = the session's final assistant message is not a normal 'stop': rotation/server cuts (abort, 500),
s2 compaction failures (context 400 after 'Summarization failed: generation hit the token cap'), sessions killed
mid-tool-call (Pi EIO etc.). 'no-session' attempts are not listed: the exporter already marks them usable=false.
  python3 -I build_exclude.py <campaign>=<ends.jsonl> [...]   (campaign = full synth campaign name)"""
import collections, json, os, sys
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exclude-traces.jsonl')
def why(e):
    err = e.get('error', '')
    if 'abort' in err: return 'rotation-cut (finish_reason abort)'
    if '500' in err or 'server had an error' in err: return 'rotation-cut (server 500)'
    if 'context window' in err: return 'compaction-failed (context 400)'
    if e['stop'] == 'toolUse': return 'killed-mid-session'
    return 'error: ' + str(e['stop'])
rows, n = [], collections.Counter()
for arg in sys.argv[1:]:
    camp, path = arg.split('=', 1)
    for l in open(path):
        e = json.loads(l)
        if e['stop'] in ('stop', 'no-session'): continue
        r = {'campaign': camp, 'id': e['uid'], 'reason': why(e), 'ended': e.get('ts'), 'error': e.get('error', '')[:160]}
        rows.append(r); n[(camp.rsplit('-', 2)[-2] + '-' + camp.rsplit('-', 1)[-1], r['reason'])] += 1
tmp = out + '.tmp'
with open(tmp, 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
os.replace(tmp, out)
print(out, len(rows)); [print(' ', k, v) for k, v in sorted(n.items())]
