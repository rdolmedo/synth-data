"""Move a synth campaign's live attempts off a shared server that is being retired, BEFORE it stops, so no request
is cut. Used 12-04 14:50 UTC for swesci prod-s1/s2 (66 attempts, sbp-analysis-d -> -e, 0 cut).

How it works: under [serving] external each attempt's guard re-reads raw/<uid>/endpoint.txt before every request
(synth/worker.py sets PI_CONTEXT_BACKEND_FILE). Rewriting that file moves the attempt's NEXT request; the request
already in flight finishes on the old server. So: run this, wait until the old server's running count has drained
(>= 5 min: an s2 request can generate 16k tokens at ~100 tok/s), then the server can stop.

It does NOT touch ops/controller/state.json (the controller rewrites it every tick; an outside edit races it).
The controller keeps labelling the moved attempts with the old backend until that server's endpoints.json is gone;
then follow_external relabels them itself and rewrites endpoint.txt with the same URL. Until then they count
against the old backend's admission cap, which is harmless while the server is retiring (no new admissions there).

Only files that still name --from are rewritten (a controller move that already happened is left alone). Every
write is temp file + fsync + os.replace. Dry run unless --apply.

  python3 -I move_attempts.py --campaign /data/aai/tbench/synth/<campaign> [--campaign ...] \
      --from http://<old-host>:<port>/v1 --to http://<new-host>:<port>/v1 [--apply] [--log moves.jsonl]

Take both URLs from the registry's <name>/endpoints.json ('urls'[0]).
"""
import argparse, json, os, time

ap = argparse.ArgumentParser()
ap.add_argument('--campaign', action='append', required=True, help='campaign root (has ops/ and train/)')
ap.add_argument('--from', dest='src', required=True)
ap.add_argument('--to', dest='dst', required=True)
ap.add_argument('--apply', action='store_true')
ap.add_argument('--log')
a = ap.parse_args()
src, dst = a.src.rstrip('/'), a.dst.rstrip('/')
moved = skipped = 0
log = open(a.log, 'a') if a.log and a.apply else None
for C in a.campaign:
    st = json.load(open(os.path.join(C, 'ops/controller/state.json')))
    for item in st['items'].values():
        if item.get('status') != 'active' or not item.get('endpoint_file'):
            continue
        p = os.path.join(C, 'train' if item.get('kind', 'train') == 'train' else item['kind'], 'raw', item['id'], 'endpoint.txt')
        if not os.path.exists(p):
            p = os.path.join(C, 'train/raw', item['id'], 'endpoint.txt')
        try:
            cur = open(p).read().strip().rstrip('/')
        except OSError:
            skipped += 1
            continue
        if cur != src:
            skipped += 1
            continue
        if a.apply:
            tmp = f'{p}.{os.getpid()}.move.tmp'
            with open(tmp, 'w') as f:
                f.write(dst + '\n'); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, p)
            if log:
                log.write(json.dumps({'time': time.time(), 'campaign': C, 'id': item['id'], 'from': src, 'to': dst}) + '\n')
        moved += 1
print(('moved' if a.apply else 'would move'), moved, '| left alone', skipped, '|', time.strftime('%H:%M:%S UTC', time.gmtime()))
