"""Aggregate serving registry over several DeepSeek servers (coordinator 11-22: every Pi run shares all Pi servers):
writes <serving root>/<name>/endpoints.json listing the URLs of the member registries that are live now (their own
endpoints.json fresh and their /metrics answering), with each URL's load (running + waiting requests) in 'load', the
URLs that take NEW sessions in 'open', and each URL's server in 'url_info' (registry, job id, numerics: provenance,
copied into every attempt's replica.json).
pi_eval runs on 'serving:<name>' with --replica-choice least_loaded pin each new attempt to the less loaded of two
random open URLs for its whole life (prefix cache) and pause claiming while no URL is open. A URL is listed (its running
attempts keep it) but NOT open when:
  - its member is marked 'drain' in the members file ('m5ds-x drain': downsizing or a restart drains it in place;
    taking it out of the file instead made workers end its attempts as endpoint_moved, 11-22 02:2x);
  - its /metrics poll failed (it keeps its last good load), unless every poll failed (then all stay open: 11-22 01:26 a
    too-short timeout closed every server); a URL leaves the list after DROP_AFTER failed polls in a row;
  - its load is at --max-load (per-server ceiling of running + waiting requests);
  - 'NAME cap=N' in the members file: N or more live attempts are pinned to it (fresh worker heartbeats' running keys
    by their claim's replica.json; a scan that misses the poll deadline leaves the caps unenforced for that poll).
    The per-server session cap is the tokens-per-unit lever (11-22: knee ~400 sessions per server, cap 450);
  - --admit-limit N: N or more new attempts were pinned to it in the last 30 s (the claims' replica.json), halved for
    2 min after a stall or a restart of this process (11-22 03:4x: the claim surge after a 2-min stall timed out ~560
    readiness checks on one CPU-bound server).

  python -m m5.ds.aggregate --name m5ds-pi --members /data/aai/m5ds/registries_pi.txt [--max-load N]
      [--admit-limit N] [--every 10]

The ds pool (ev2, 12-04): --pool /data/aai/tbench/tasksynth/ds-pool.json instead of --members. Its "names" are the
members, re-read every poll. A member that LEFT the list is being retired: it stays listed while its endpoints.json is
fresh (attempts pinned to it finish there) but is never open (drain), as the pool file asks of every client. The
departed set is this aggregate's own last record's 'members' minus the pool's names, so a restart keeps draining them.
--session-cap N caps this aggregate's own live attempts on every member (the concurrency agreed with ds; --runs-glob
names the pi_eval runs whose heartbeats count), and --wait-hold S closes a server whose waiting queue has been
non-empty for S seconds in a row (ds rule: back off when waiting > 0 for over 60 s), until a poll sees it empty.
--min-tps T closes a server whose decode rate per running request is below T tok/s (ds 12-04: 120), measured over the
last RATE_WINDOW s of polls: delta vllm:generation_tokens_total / delta t / mean vllm:num_requests_running.

  python -m m5.ds.aggregate --name ev2tb21-ds --pool /data/aai/tbench/tasksynth/ds-pool.json --session-cap 100 \
      --wait-hold 60 --max-load 175 --min-tps 120 --runs /data/aai/evals2/tb21/runs --runs-glob 'tb21/ev2tb21-*'
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

SERVING = Path(os.environ.get('TASKSYNTH_SERVING_ROOT') or '/data/aai/tbench/tasksynth/serving')
FRESH_SEC = 120
METRICS_TIMEOUT = 45   # servers answer /metrics in 15-20 s; poll + sleep must stay well under the 120 s staleness limit (11-22 03:39: a 110 s cycle)
DROP_AFTER = 3   # consecutive failed /metrics polls before a server leaves the list
FAILED = 1e9


DRAINING = set()   # members marked 'drain' in the members file: listed (running attempts keep their URL), never open


CAPS = {}   # member -> max live pinned sessions (members file 'NAME cap=N'; 11-22 04:3x tokens/unit sweep)
_URL = {}   # (run dir, attempt key) -> pinned URL (replica.json never changes)


def members(path):
    out = []
    DRAINING.clear()
    CAPS.clear()
    for line in Path(path).read_text().splitlines():
        f = line.split('#')[0].split()
        if f:
            out.append(f[0])
            if 'drain' in f[1:]:
                DRAINING.add(f[0])
            for x in f[1:]:
                if x.startswith('cap=') and x[4:].isdigit():   # a malformed cap is ignored, never fatal
                    CAPS[f[0]] = int(x[4:])
    return out


WAITING = {}   # url -> waiting requests at its last good poll (load() records it; --wait-hold reads it)
WAIT_SINCE = {}   # url -> start of its current run of polls with waiting > 0
RATE = {}   # url -> [(time, generation tokens so far, running)] of its polls in the last RATE_WINDOW s (--min-tps)
RATE_WINDOW, RATE_MIN_SPAN = 90.0, 45.0   # /metrics answers take 15-20 s: a longer window evens out their jitter


def load(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    txt = opener.open(url.rstrip('/').removesuffix('/v1') + '/metrics', timeout=METRICS_TIMEOUT).read().decode()
    n = waiting = running = generated = 0.0
    for line in txt.splitlines():
        m = re.match(r'^vllm:(num_requests_running|num_requests_waiting|generation_tokens_total)(\{[^}]*\})? '
                     r'([0-9.e+-]+)$', line)
        if not m:
            continue
        v = float(m.group(3))
        if m.group(1) == 'generation_tokens_total':
            generated += v
            continue
        n += v
        if m.group(1) == 'num_requests_waiting':
            waiting += v
        else:
            running += v
    WAITING[url] = waiting
    record_rate(url, time.time(), generated, running)
    return n


def record_rate(url, now, generated, running):
    samples = [x for x in RATE.get(url, []) if now - x[0] <= RATE_WINDOW and x[1] <= generated]   # a restart resets
    RATE[url] = samples + [(now, generated, running)]


def tps_per_running(url):
    """Decode tok/s per running request over the window, or None: too short a window, or under one running."""
    samples = RATE.get(url) or []
    if len(samples) < 2 or samples[-1][0] - samples[0][0] < RATE_MIN_SPAN:
        return None
    running = sum(x[2] for x in samples) / len(samples)
    if running < 1:
        return None
    return (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0]) / running


POOL_LAST = {}   # pool file -> its last good names (--pool)


def pool_members(a):
    """--pool: (members, departed). Members = the pool file's names, plus the members of this aggregate's last record
    that left the list (retiring: drained while their endpoints.json stays fresh). Sets DRAINING and CAPS."""
    try:
        pool = json.loads(Path(a.pool).read_text())
        names = [n for n in pool.get('names') or [] if isinstance(n, str) and n]
        POOL_LAST[a.pool] = names
    except (OSError, ValueError, AttributeError) as e:
        # a read or parse error (ds rewriting the file, a Lustre hiccup): keep the last good names rather than skip the
        # cycle; a long hiccup would otherwise leave the aggregate record stale and close every server (ds 12-04)
        if a.pool not in POOL_LAST:
            raise
        names = POOL_LAST[a.pool]
        print(f'{time.strftime("%F %T")} {a.pool}: {e!r}; using the last good names {names}', file=sys.stderr, flush=True)
    try:
        prev = json.loads((SERVING / a.name / 'endpoints.json').read_text()).get('members') or []
    except (OSError, ValueError):
        prev = []
    departed = [r for r in prev if r not in names]
    DRAINING.clear()
    DRAINING.update(departed)
    CAPS.clear()
    if getattr(a, 'session_cap', 0):
        CAPS.update({r: a.session_cap for r in names + departed})
    return names + departed, departed


LAST = {}   # url -> last good load: a slow poll keeps it (every server slow must not close every server)


RUNS = Path(os.environ.get('AA_RUNS_ROOT') or '/data/aai/m5ds/runs')
ADMIT_WINDOW = 30      # s: new sessions pinned per server per window (11-22 03:4x: no thundering herd after a stall)
RAMP_SEC = 120         # after a stall or this process's start: the admission limit is halved for this long
STALL = {'until': 0.0, 'last_write': 0.0}
STALL_GAP = 90         # s between two writes that counts as a stall (workers pause at 120 s)


def v1(u):
    u = (u or '').rstrip('/')
    return u if u.endswith('/v1') else u + '/v1'


RUNS_GLOB = 'm5ds_*/*'   # run dirs under the runs root (--runs-glob)


def recent_pins(window, runs=None, pattern=None):
    """URL -> new attempts pinned to it in the last `window` s: the replica.json of claims in the shared runs (only
    claim dirs modified within 2 windows are read, ~3 s over ~10k claims)."""
    out, now = {}, time.time()
    for claims in (runs or RUNS).glob((pattern or RUNS_GLOB) + '/queue/claims'):
        try:
            if now - claims.stat().st_mtime > 2 * window:
                continue
            for d in os.scandir(claims):
                try:
                    if now - d.stat().st_mtime > 2 * window:
                        continue
                    f = Path(d.path) / 'replica.json'
                    if now - f.stat().st_mtime <= window:
                        u = json.loads(f.read_text()).get('url')
                        if u:
                            out[v1(u)] = out.get(v1(u), 0) + 1
                except (OSError, ValueError):
                    continue
        except OSError:
            continue
    return out


def live_sessions(runs=None, pattern=None):
    """URL -> live attempts pinned to it: fresh (< 300 s) worker heartbeats' running keys of the shared runs, each
    key's replica.json URL (cached)."""
    out, now = {}, time.time()
    for hb_dir in (runs or RUNS).glob((pattern or RUNS_GLOB) + '/workers'):
        run = hb_dir.parent
        for hb in hb_dir.glob('*.json'):
            try:
                if now - hb.stat().st_mtime > 300:
                    continue
                keys = json.loads(hb.read_text()).get('running') or []
            except (OSError, ValueError):
                continue
            for k in keys:
                u = _URL.get((run, k))
                if u is None:
                    try:
                        u = _URL[(run, k)] = v1(json.loads((run / 'queue' / 'claims' / k / 'replica.json').read_text()).get('url'))
                    except (OSError, ValueError, AttributeError):
                        continue
                out[u] = out.get(u, 0) + 1
    return out


def once(a, fails):
    """One poll: write the aggregate record; -> number of listed URLs (0: nothing written, the file goes stale)."""
    eps = []
    for r in (pool_members(a)[0] if getattr(a, 'pool', None) else members(a.members)):
        p = SERVING / r / 'endpoints.json'
        try:
            ep = json.loads(p.read_text())
            if time.time() - p.stat().st_mtime > FRESH_SEC:
                continue
        except (OSError, ValueError):
            continue
        urls = ep.get('urls') or []
        if urls and ep.get('served_name'):
            eps.append((r, ep, urls))

    def poll(u):
        try:
            return u, load(u)
        except Exception:   # noqa: BLE001  (a saturated API server: keep it a few polls, avoided)
            return u, None
    admit = getattr(a, 'admit_limit', 0)
    ex = ThreadPoolExecutor(max_workers=max(1, sum(len(us) for _, _, us in eps)) + 2)   # one wave + the two scans
    futs = [ex.submit(poll, u) for _, _, us in eps for u in us]
    pattern = getattr(a, 'runs_glob', None)
    scan = ex.submit(recent_pins, ADMIT_WINDOW, getattr(a, 'runs', None), pattern) if admit else None
    sess_f = ex.submit(live_sessions, getattr(a, 'runs', None), pattern) if CAPS else None
    wait(futs + [x for x in (scan, sess_f) if x], timeout=METRICS_TIMEOUT + 5)   # a straggler never holds the write
    got = dict(f.result() for f in futs if f.done())
    pins = scan.result() if scan and scan.done() else {}
    sess = sess_f.result() if sess_f and sess_f.done() else None
    ex.shutdown(wait=False)
    urls, loads, info, live, first, draining, failed, capped = [], {}, {}, [], None, set(), set(), {}
    for r, ep, us in eps:
        if first and ep.get('served_name') != first.get('served_name'):
            print(f'{r} serves {ep.get("served_name")!r}, not {first.get("served_name")!r}: skipped', file=sys.stderr)
            continue
        for u in us:
            if got.get(u) is None:
                failed.add(u)
                fails[u] = fails.get(u, 0) + 1
                if fails[u] >= DROP_AFTER:
                    LAST.pop(u, None)   # a server restarted on the same host:port starts fresh
                    continue
                loads[u] = LAST.get(u, FAILED)
            else:
                fails[u] = 0
                loads[u] = LAST[u] = got[u]
                if WAITING.get(u, 0) > 0:
                    WAIT_SINCE.setdefault(u, time.time())
                else:
                    WAIT_SINCE.pop(u, None)
            urls.append(u)
            info[u] = {'registry': r, 'job_id': ep.get('job_id'), 'numerics_sha256': ep.get('numerics_sha256')}
            if r in DRAINING:
                draining.add(u)
            if r in CAPS:
                capped[u] = CAPS[r]
        live.append(r)
        first = first or ep
    if not urls:
        return 0
    now = time.time()
    if STALL['last_write'] and now - STALL['last_write'] > STALL_GAP:   # this or the previous cycle was too slow
        STALL['until'] = now + RAMP_SEC
    limit = (max(1, admit // 2) if now < STALL['until'] else admit) if admit else None
    hold = getattr(a, 'wait_hold', 0) or 0
    waiting_held = {u for u in urls if hold and u in WAIT_SINCE and now - WAIT_SINCE[u] >= hold}
    min_tps = getattr(a, 'min_tps', 0) or 0
    tps = {u: tps_per_running(u) for u in urls}
    slow = {u for u in urls if min_tps and u not in failed and tps[u] is not None and tps[u] < min_tps}
    rec = {'served_name': first['served_name'], 'teacher': first.get('teacher'), 'urls': urls, 'engine_urls': urls,
           'gate': False, 'request': first.get('request'), 'load': loads, 'url_info': info, 'members': live,
           # closed to new sessions: a draining member; a failed poll (11-22 02:39: g2 reset new connections while its
           # stale load kept attracting them) unless every poll failed (01:26: nothing would be open); over the ceiling;
           # over the admission limit (03:4x: a post-stall claim surge timed out ~560 readiness checks on one server)
           'open': [u for u in urls if u not in draining and (u not in failed or failed >= set(urls) - draining)
                    and (not a.max_load or loads[u] < a.max_load) and (limit is None or pins.get(v1(u), 0) < limit)
                    and (sess is None or u not in capped or sess.get(v1(u), 0) < capped[u])
                    and u not in waiting_held and u not in slow],
           'session_caps': {u: {'cap': c, 'live': (sess or {}).get(v1(u))} for u, c in capped.items()},
           'draining': sorted(draining), 'poll_failed': sorted(failed),
           'waiting': {u: WAITING.get(u) for u in urls if u in WAITING},
           'waiting_held': sorted(waiting_held), 'wait_hold_sec': hold or None,
           'tps_per_running': {u: None if v is None else round(v, 1) for u, v in tps.items()},
           'tps_held': sorted(slow), 'min_tps': min_tps or None,
           'pool': getattr(a, 'pool', None),
           'admit': {'window_sec': ADMIT_WINDOW, 'limit': limit, 'recent': pins} if admit else None,
           'max_load': a.max_load or None,
           'aggregate': True, 'job_id': 'aggregate', 'healthy_at': time.time(), 'updated_at': time.time(),
           'weights_model': first.get('weights_model'), 'weights_revision': first.get('weights_revision'),
           'weights_quantization': first.get('weights_quantization')}
    out = SERVING / a.name
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f'.endpoints.json.{os.getpid()}'
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out / 'endpoints.json')
    STALL['last_write'] = time.time()
    return len(urls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='m5ds-pi')
    ap.add_argument('--members', default='/data/aai/m5ds/registries_pi.txt')
    ap.add_argument('--pool', default=None, help='a pool file {"names": [...]} instead of --members (departed members '
                    'drain)')
    ap.add_argument('--session-cap', type=int, default=0, help='with --pool: max live attempts of the counted runs '
                    'per member (0: off)')
    ap.add_argument('--wait-hold', type=float, default=0, help='close a server whose waiting queue was non-empty at '
                    'every poll for this many s (0: off)')
    ap.add_argument('--runs-glob', default=RUNS_GLOB, help='run dirs under --runs that the admission limit and session '
                    'caps count')
    ap.add_argument('--max-load', type=float, default=0, help='per-server ceiling on running + waiting requests')
    ap.add_argument('--min-tps', type=float, default=0, help='close a server decoding under this many tok/s per running '
                    f'request over the last {RATE_WINDOW:.0f} s (0: off)')
    ap.add_argument('--every', type=float, default=10)
    ap.add_argument('--admit-limit', type=int, default=0,
                    help='max new sessions pinned per server per 30 s (0: off; halved for 2 min after a stall or start)')
    ap.add_argument('--runs', type=Path, default=None,
                    help='pi_eval runs root whose claims the admission limit counts (default $AA_RUNS_ROOT or the m5ds root)')
    ap.add_argument('--once', action='store_true')
    a = ap.parse_args()
    fails = {}
    STALL['until'] = time.time() + RAMP_SEC   # a (re)start follows a stall: ramp (slow cycles: once())
    while True:
        try:
            n = once(a, fails)
        except Exception as e:   # noqa: BLE001  (never die: a dead writer pauses every run's claims)
            n = -1
            print(f'{time.strftime("%F %T")} poll failed: {e!r}', file=sys.stderr, flush=True)
        if a.once:
            print(n, 'urls', flush=True)
            return
        time.sleep(a.every)


if __name__ == '__main__':
    main()
