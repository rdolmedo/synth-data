"""Campaign ops for the m5ds generation (the 11-21/22 Pi campaign's scripts, made reusable; m5/ds/RUNBOOK.md). Every
command reports only unless --apply. Jobs are touched only when they are our own (Owner, exact ids), workers only
through their run (STOP_WORKERS) or by exact id.

  python -m m5.ds.ops workers      [--apply] [--loop]    # size each live run's workers to its sessions (+ resubmit)
  python -m m5.ds.ops kill-sparse  [--apply]             # remove sparse / CPU-idle workers of stopped or drained runs
  python -m m5.ds.ops downsize     [--apply] [--loop]    # demand rule (N* sessions/server), lone laggard, 30% rule
  python -m m5.ds.ops drain-release NAME [NAME2] --reason R [--apply]   # verified drain, then ONE condor_rm
  python -m m5.ds.ops sweep        [--ticks N]           # tokens per cluster unit, per server (cap sweeps)
  python -m m5.ds.ops contention   [--minutes 30]        # infra by type, tool s/call, worker run-queue wait
  python -m m5.ds.ops cut-tail     [--apply]             # no tails: stop every generation run, remove its workers

Paths default to the m5ds campaign (--runs-root, --members, --flat-members, --log-dir); the serving registry is
TASKSYNTH_SERVING_ROOT or /data/aai/tbench/tasksynth/serving.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import collections
import getpass
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import urllib.request

from m5.ds.common import ROOT
from tbshared import runpack   # finished runs may be packed (#706): their queue/ and attempts/ read from the zip

SERVING = Path(os.environ.get('TASKSYNTH_SERVING_ROOT') or '/data/aai/tbench/tasksynth/serving')
RUNS = ROOT / 'runs'
LOGS = ROOT / 'logs'
MEMBERS = ROOT / 'registries_pi.txt'
FLAT_MEMBERS = ROOT / 'registries_flat.txt'
BENCH = 'm5ds_'          # pi_eval bench prefix: runs RUNS/m5ds_<suite>/<run>, workers 'aa-pi-m5ds_<suite>-<run>'
HB_FRESH = 300           # s: a worker heartbeat older than this has no current session count
N_STAR = 400             # sessions per server at the tokens/unit knee (DeepSeek V4.1 Flash, 4xB200, api-12, pinned)
GPUS = 4
SERVER_UNITS = 96 + 40   # 4xB200 (24 units/GPU) + 40 CPUs / 640 GiB host
FULL_RATE = 9500         # gen tok/s/GPU of a fully fed pinned api-12 server (11-22)
DRAINED_TICKS = 2        # verified drain: 0 pinned sessions and 0 vLLM running+waiting, this many polls 60 s apart
USER = os.environ.get('USER') or getpass.getuser()
_op = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ------------------------------------------------------------------------------------------------------------- rules
def units(cpus, mem_gb, gpus=0):
    """Cluster units per hour of a job (requested resources): max(cpus, GB/16) + 24 per GPU."""
    return max(float(cpus), float(mem_gb) / 16) + 24 * gpus


def worker_need(cap, sessions, left, burst, slots):
    """Workers a live run needs: its live sessions plus what can start in the next ~4 min (4 x burst, never more than
    the unclaimed items), within its cap. Not the cap: workers for sessions no server admits idle (11-22 01:33)."""
    if not slots:
        return 0
    return math.ceil(max(0, min(cap, sessions + min(left, 4 * burst))) / slots)


def demand_low(demand, servers, n_star=N_STAR):
    """The live sessions + unclaimed items fit on one server fewer at the knee: release one."""
    return servers > 1 and demand < (servers - 1) * n_star


def pick_release(active, load, host, allow_pair=True):
    """(victim, partner): with > 2 servers and allow_pair (the demand fits on TWO servers fewer), the least loaded
    CO-LOCATED pair (both released in one condor_rm so the whole node frees: 8-GPU jobs need whole nodes); else the
    least loaded server alone. Never the last server."""
    if len(active) <= 1:
        return None, None
    act = sorted(active)
    pairs = [(a, b) for i, a in enumerate(act) for b in act[i + 1:] if host.get(a) and host.get(a) == host.get(b)]
    if pairs and len(act) > 2 and allow_pair:
        a, b = min(pairs, key=lambda ab: load.get(ab[0], 0) + load.get(ab[1], 0))
        return (a, b) if load.get(a, 0) <= load.get(b, 0) else (b, a)
    return min(act, key=lambda n: (load.get(n, 0), n)), None


def rule_30(rate, best, drain_sec):
    """A draining server below 30% of the best after >= 20 min of draining is released now (its sessions retry)."""
    return best > 0 and rate < 0.3 * best and drain_sec >= 1200


def laggard(rates, low=0.6, ok=0.85):
    """The one server below `low` x best while every other is >= `ok` x best: a server problem, released alone."""
    if len(rates) < 2:
        return None
    best = max(rates.values())
    slow = min(rates, key=rates.get)
    rest = [r for n, r in rates.items() if n != slow]
    return slow if best > 0 and rates[slow] < low * best and min(rest) >= ok * best else None


def sparse(sessions, slots, cpu_use, max_occ=0.25, min_cpu=0.5):
    """A worker of a stopped / drained run worth removing: few sessions left, or its cores mostly idle."""
    return (slots and sessions / slots <= max_occ) or (cpu_use is not None and cpu_use < min_cpu)


def tokens_per_unit(tok_h, sessions, units_per_session, server_units=SERVER_UNITS):
    """Generated tokens per cluster unit-hour of one server and the CPU workers holding its sessions."""
    return tok_h / (server_units + sessions * units_per_session)


# --------------------------------------------------------------------------------------------------------- run state
def _json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def runs(root=RUNS):
    """Live-capable Pi run directories under a runs root (<root>/<bench>/<run>): a packed run (finished, #706) has no
    loose queue/ and is not listed; progress() / run_complete() read one all the same."""
    return sorted(p.parent for p in Path(root).glob(f'{BENCH}*/*/queue'))


def heartbeats(run, now=None):
    """job id -> running attempt keys, from the run's fresh worker heartbeats."""
    now = now or time.time()
    out = {}
    for f in (Path(run) / 'workers').glob('*.json'):
        try:
            if now - f.stat().st_mtime < HB_FRESH:
                out[f.name.split('-', 1)[0]] = json.loads(f.read_text()).get('running') or []
        except (OSError, ValueError):
            continue
    return out


def _claim_task(key):
    return tuple(key.rsplit('__r', 1)[0].rsplit('__a', 1))


def unclaimed(run):
    """Items and retries no worker holds yet (the work new workers would take)."""
    q = Path(run) / 'queue'
    if runpack.is_packed(run):   # finished: nothing left to claim
        return 0
    try:
        items = {tuple(l.split()[:2]) for l in (q / 'items.txt').read_text().splitlines() if l.strip()}
    except OSError:
        return 0
    claimed = {c.name for c in (q / 'claims').glob('*')} if (q / 'claims').exists() else set()
    retries = [x.name[:-5] for x in (q / 'retry').glob('*.json')] if (q / 'retry').exists() else []
    return len(items - {_claim_task(k) for k in claimed}) + sum(1 for k in retries if k not in claimed)


def progress(run):
    """(items resolved, items): an item is resolved when it has an outcome and no attempt of it is still pending (an
    active claim, or a retry not done yet: an infrastructure failure's done file comes before its retry's). A packed
    run (#706) is read from its zip."""
    q = Path(run) / 'queue'
    try:
        items = {tuple(l.split()[:2]) for l in runpack.read_text(q / 'items.txt').splitlines() if l.strip()}
    except OSError:
        return 0, 0
    names = lambda sub, suf='': {x.removesuffix(suf) for x in runpack.listdir(q / sub) if not x.startswith('.')} \
        if runpack.isdir(q / sub) else set()   # noqa: E731
    done = names('done', '.json')
    pending = (names('claims') | names('retry', '.json')) - done
    busy = {_claim_task(k) for k in pending}
    return len({_claim_task(k) for k in done} & (items - busy)), len(items)


def run_complete(run):
    d, n = progress(run)
    return n > 0 and d == n


def stop_state(run):
    """None (live), 'stop', or ('drain', [snapshot prefixes]): pi_eval's STOP_WORKERS."""
    try:
        w = (Path(run) / 'STOP_WORKERS').read_text().split()
    except FileNotFoundError:
        return None
    return ('drain', w[1:]) if w[:1] == ['drain'] else 'stop'


def snapshot(args):
    """The frozen code snapshot dir name of a worker (its Args name <runs root>/code/<snapshot>/...)."""
    m = re.search(r'/code/([^/\s]+)/', args or '')
    return m.group(1) if m else ''


def run_limits(run):
    """(cap, burst, slots, code snapshot) of a run: control.json over config.json."""
    cfg, ctl = _json(Path(run) / 'config.json', {}), _json(Path(run) / 'control.json', {})
    cap = ctl.get('max_in_flight', cfg.get('max_in_flight')) or 0
    burst = int(ctl['burst'] if ctl.get('burst') is not None else cfg.get('burst') or 32)   # what the workers use: control.json wins
    slots = int((cfg.get('worker') or {}).get('slots') or 0)
    return int(cap), burst, slots, Path(cfg.get('code') or '').name


def cpu_use(run, jid, cpus, now=None, window=1200, min_rows=15):
    """Mean used share of a worker's cores over the last `window` s (its res samples), None if too few samples."""
    now = now or time.time()
    try:
        rows = [json.loads(x) for x in (Path(run) / 'jobs' / f'res.{jid}.jsonl').read_text().splitlines()[-40:] if x.strip()]
    except (OSError, ValueError):
        return None
    rows = [r for r in rows if now - r.get('t', 0) <= window]
    return sum(r.get('cores') or 0 for r in rows) / len(rows) / max(1, int(cpus)) if len(rows) >= min_rows else None


# ------------------------------------------------------------------------------------------------------------ condor
def own_jobs(constraint, attrs=('ClusterId', 'ProcId', 'JobBatchName', 'JobStatus', 'RequestCpus', 'RequestMemory', 'Args')):
    """Our jobs matching a constraint, as dicts (id = 'cluster.proc')."""
    out = subprocess.run(['condor_q', USER, '-constraint', f'Owner == "{USER}" && ({constraint})', '-af:t'] + list(attrs),
                         capture_output=True, text=True, timeout=300)
    if out.returncode:
        raise RuntimeError(f'condor_q failed: {out.stderr[-300:]}')
    jobs = []
    for line in out.stdout.splitlines():
        f = line.split('\t')
        if len(f) == len(attrs):
            j = dict(zip(attrs, f))
            j['id'] = f"{j['ClusterId']}.{j['ProcId']}"
            jobs.append(j)
    return jobs


def worker_jobs(bench_run=None):
    """Our Pi worker jobs (batch aa-pi-<bench>-<run>), by (bench, run)."""
    by = collections.defaultdict(list)
    for j in own_jobs(f'regexp("^aa-pi-{BENCH}", JobBatchName) && JobStatus <= 2'):
        bench, _, run = j['JobBatchName'].removeprefix('aa-pi-').partition('-')
        if bench_run is None or (bench, run) == bench_run:
            by[(bench, run)].append(j)
    return by


def condor_rm(ids, log=None):
    for i in range(0, len(ids), 50):
        r = subprocess.run(['condor_rm'] + ids[i:i + 50], capture_output=True, text=True, timeout=300)
        if log:
            log(f'condor_rm {len(ids[i:i + 50])}: rc {r.returncode} {r.stdout.strip()[-200:]} {r.stderr.strip()[-200:]}')


# ----------------------------------------------------------------------------------------------------------- servers
def members(path=MEMBERS):
    """(active, draining, caps) of an aggregate members file ('NAME', 'NAME drain', 'NAME cap=N', '# ...')."""
    act, drain, caps = [], [], {}
    for line in Path(path).read_text().splitlines():
        f = line.split('#')[0].split()
        if not f:
            continue
        (drain if 'drain' in f[1:] else act).append(f[0])
        for x in f[1:]:
            if x.startswith('cap=') and x[4:].isdigit():   # a malformed cap is ignored, never fatal
                caps[f[0]] = int(x[4:])
    return act, drain, caps


def set_member(path, name, drain=None, remove=False):
    """Mark / unmark a member 'drain' (keeping its other words) or remove its line; atomic rewrite. No file: no-op."""
    if not Path(path).exists():
        return
    out = []
    for line in Path(path).read_text().splitlines():
        body, hash_, comment = line.partition('#')
        f = body.split()
        if f and f[0] == name:
            if remove:
                continue
            words = [w for w in f[1:] if w != 'drain'] + (['drain'] if drain else [])
            line = ' '.join([name] + words) + (f'   #{comment}' if hash_ else '')
        out.append(line)
    tmp = Path(path).with_name(f'.{Path(path).name}.{os.getpid()}')
    tmp.write_text('\n'.join(out) + '\n')
    tmp.replace(path)


def comment_out(path, name, why):
    """Take a server out of a weighted members file ('NAME 0.75' -> '# NAME 0.75   (why)')."""
    p = Path(path)
    if not p.exists():
        return
    lines = [f'# {l}   ({why})' if l.split()[:1] == [name] else l for l in p.read_text().splitlines()]
    tmp = p.with_name(f'.{p.name}.{os.getpid()}')
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(p)


def endpoint(name):
    return _json(SERVING / name / 'endpoints.json', {}) or {}


def host_of(name):
    try:
        return endpoint(name)['urls'][0].split('//')[1].split('.')[0].split(':')[0]
    except (KeyError, IndexError):
        return None


def metrics(name, timeout=90):
    """{'t', 'gen' (generation tokens total), 'load' (running + waiting), 'job', 'healthy_at'} or None."""
    ep = endpoint(name)
    try:
        t = _op.open(ep['urls'][0].removesuffix('/v1') + '/metrics', timeout=timeout).read().decode()
    except Exception:   # noqa: BLE001
        return None
    gen = load = 0.0
    for m in re.finditer(r'^(vllm:[a-z_]+)(?:\{[^}]*\})? ([0-9.e+-]+)$', t, re.M):
        if m.group(1) == 'vllm:generation_tokens_total':
            gen += float(m.group(2))
        elif m.group(1) in ('vllm:num_requests_running', 'vllm:num_requests_waiting'):
            load += float(m.group(2))
    return {'t': time.time(), 'gen': gen, 'load': load, 'job': ep.get('job_id'), 'healthy_at': ep.get('healthy_at') or 0}


def _v1(u):
    u = (u or '').rstrip('/')
    return u if u.endswith('/v1') else u + '/v1'


def all_roots(extra=()):
    """Every Pi runs root of the campaign (generation, pilot, finishing) plus `extra`: a drain check must see all."""
    roots = [Path(r) for r in extra] + [RUNS, ROOT / 'pilot' / 'runs'] + sorted(ROOT.glob('fin/*/runs')) \
        + sorted(ROOT.glob('pilot/fin/*/runs'))
    return list(dict.fromkeys(r for r in roots if r.exists()))


def pinned(roots=(RUNS,), now=None):
    """Server URL (or 'serving:<name>' for per-server runs) -> live attempts pinned to it: fresh heartbeats' running
    keys, by the claim's replica.json (shared-registry runs) or the run's model_spec."""
    out, now = collections.Counter(), now or time.time()
    for root in roots:
        for run in runs(root):
            spec = (_json(run / 'config.json', {}) or {}).get('model_spec', '')
            for keys in heartbeats(run, now).values():
                for k in keys:
                    u = (_json(run / 'queue' / 'claims' / k / 'replica.json', {}) or {}).get('url')
                    out[_v1(u) if u else spec] += 1
    return out


def sessions_on(name, roots=(RUNS,)):
    """(live sessions that may be on this server, vLLM running + waiting or -1). Counted: attempts pinned to its URL,
    attempts of runs on 'serving:<name>', and attempts with no replica.json on a registry that lists its URL (an
    aggregate run without --replica-choice: they may be on any member, so every member counts them)."""
    urls = {_v1(u) for u in endpoint(name).get('urls') or []}
    n = 0
    for k, v in pinned(all_roots(roots)).items():
        if k in urls or k == f'serving:{name}':
            n += v
        elif k.startswith('serving:') and urls & {_v1(u) for u in endpoint(k[8:]).get('urls') or []}:
            n += v
    m = metrics(name)
    return n, int(m['load']) if m else -1


# ---------------------------------------------------------------------------------------------------------- commands
def _logger(path):
    path = Path(path)

    def log(msg):
        line = time.strftime('%F %T ') + msg
        print(line, flush=True)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a') as f:
                f.write(line + '\n')
        except OSError:
            pass
    return log


def cmd_workers(a, state):
    """Per live run: need = worker_need(cap, sessions, unclaimed, burst, slots) current-snapshot workers. Short:
    resubmit (pi_eval run --resubmit, at most once per run per 2 min). Over: remove idle current workers and queued
    jobs beyond the need. Stopped runs: their idle workers go (pi_eval workers only exit when their claims end).
    Idle = a FRESH heartbeat listing no attempt; a run with any stale heartbeat (/data stall, starved worker loop) has
    no trustworthy session count and loses no worker this tick. A live run with work left and no worker is reported
    (never resubmitted from nothing: an abandoned run must not come back)."""
    log = _logger(Path(a.log_dir) / 'workers.log')
    jobs = worker_jobs()
    rm, tot_req, tot_used = [], 0, 0.0
    for root in a.runs_root:
        for run in runs(root):
            bench, rid = run.parent.name, run.name
            js = jobs.get((bench, rid), [])
            stop = stop_state(run)
            if not js:
                if stop is None and not run_complete(run):
                    d, n = progress(run)
                    log(f'{bench}/{rid}: live, {n - d} of {n} items unresolved and NO worker (pi_eval run --resubmit N to revive)')
                continue
            cap, burst, slots, code = run_limits(run)
            hb = heartbeats(run)
            cur = [j for j in js if not code or snapshot(j['Args']) == code]
            running = [j for j in cur if j['JobStatus'] == '2']
            sess = sum(len(hb.get(j['id'], [])) for j in running)
            need = 0 if stop == 'stop' else worker_need(cap, sess, unclaimed(run), burst, slots)
            idle = [j['id'] for j in running if j['id'] in hb and not hb[j['id']]]
            stale = [j['id'] for j in js if j['JobStatus'] == '2' and j['id'] not in hb]
            queued = [j['id'] for j in cur if j['JobStatus'] == '1']
            over = max(0, len(running) + len(queued) - need)
            drop = queued + idle if stop == 'stop' else (queued + idle)[:over]
            if stale:
                drop = []
            req = sum(int(j['RequestCpus']) for j in js if j['JobStatus'] == '2')
            used = 0.0
            for j in js:
                if j['JobStatus'] == '2':
                    u = cpu_use(run, j['id'], j['RequestCpus'], window=600, min_rows=1)
                    used += (u or 0) * int(j['RequestCpus'])
            tot_req, tot_used = tot_req + req, tot_used + used
            short = need - len(running) - len(queued)
            act = ''
            if short > 0 and stop != 'stop' and time.time() - state.get(f'{bench}/{rid}', 0) > 120:
                act = f' resubmit +{short}'
                if a.apply:
                    env = {**os.environ, 'AA_RUNS_ROOT': str(root), 'PYTHONPATH': a.code, 'PYTHONDONTWRITEBYTECODE': '1'}
                    r = subprocess.run([a.py, '-m', 'aa_evals.common.pi_eval.run', '--bench', bench, '--run-id', rid,
                                        '--resubmit', str(short)], cwd=a.code, env=env, capture_output=True, text=True)
                    act += f' (rc {r.returncode})'
                    state[f'{bench}/{rid}'] = time.time()
            if drop:
                act += f' remove {len(drop)}'
                rm += drop
            log(f'{bench}/{rid}: {"stopped" if stop == "stop" else "drain" if stop else "live"} cap {cap} slots {slots} '
                f'sessions {sess} workers {len(running)}+{len(queued)}q need {need} cores {used:.0f}/{req}'
                f' ({used / max(1, req):.0%}){act}' + (f' ({len(stale)} stale heartbeats: no removal)' if stale else ''))
    log(f'TOTAL cores used {tot_used:.0f} of {tot_req} requested ({tot_used / max(1, tot_req):.0%}); remove {len(rm)}')
    if rm and a.apply:
        condor_rm(rm, log)


def cmd_kill_sparse(a, state):
    """Workers of STOPPED runs, and of a draining run's old snapshots (STOP_WORKERS 'drain <prefix>'; never the
    current snapshot), at <= --max-occ of their slots or < --min-cpu of their cores over 20 min: removed (their
    sessions become infra; a --missing relaunch regenerates them). Each is checked at kill time: ours, running,
    fresh heartbeat."""
    log = _logger(Path(a.log_dir) / 'kill_sparse.log')
    kill, cores, sess = [], 0, 0
    for (bench, rid), js in worker_jobs().items():
        run = next((Path(r) / bench / rid for r in a.runs_root if (Path(r) / bench / rid / 'queue').exists()), None)
        if run is None:
            continue
        stop = stop_state(run)
        if stop is None:
            continue
        cap, burst, slots, code = run_limits(run)
        hb = heartbeats(run)
        for j in js:
            if j['JobStatus'] != '2' or j['id'] not in hb:
                continue
            if isinstance(stop, tuple):
                snap = snapshot(j['Args'])
                if not snap or snap == code or not any(snap.startswith(p[:12]) for p in stop[1]):
                    continue
            s = len(hb[j['id']])
            if sparse(s, slots, cpu_use(run, j['id'], j['RequestCpus']), a.max_occ, a.min_cpu):
                kill.append(j['id'])
                cores += int(j['RequestCpus'])
                sess += s
    log(f'{"" if a.apply else "DRY "}sparse workers of stopped/drained runs: {len(kill)} jobs, {cores} cores, '
        f'{sess} sessions: {" ".join(kill)}')
    if kill and a.apply:
        condor_rm(kill, log)


def _spawn_drain(a, names, why):
    if not a.apply:
        return
    cmd = [sys.executable, '-m', 'm5.ds.ops', 'drain-release', *names, '--reason', why, '--apply',
           '--members', str(a.members), '--flat-members', str(a.flat_members), '--log-dir', str(a.log_dir)]
    for r in a.runs_root:
        cmd += ['--runs-root', str(r)]
    subprocess.Popen(['setsid', 'nohup'] + cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     cwd=Path(__file__).resolve().parents[2])


def _draining_now(log_dir):
    """A drain-release in progress (its pid file names a live process)."""
    for f in Path(log_dir).glob('drain_release.*.pid'):
        try:
            os.kill(int(f.read_text()), 0)
            return True
        except (OSError, ValueError):
            f.unlink(missing_ok=True)
    return False


def cmd_downsize(a, state):
    """One tick (--loop: every 10 min). Rates = own /metrics counters between ticks (servers restarted < 20 min ago
    are not judged). Rules, one release at a time, >= 1 server kept:
      30% rule: a draining server < 30% of the best after 20 min of draining -> release-now file (drain-release stops
        waiting);
      demand: live sessions + unclaimed items < (servers - 1) x N* for 2 ticks -> drain + release the least loaded
        server, or a co-located pair in one condor_rm when the demand also fits on two servers fewer;
      lone laggard: one server < 60% of the best while the others are >= 85% for 2 ticks -> that server."""
    log = _logger(Path(a.log_dir) / 'downsize.log')
    act, drain, _ = members(a.members)
    cur = {n: metrics(n) for n in act + drain}
    prev, rates = state.get('prev', {}), {}
    for n, x in cur.items():
        p = prev.get(n)
        if x and p and p.get('job') == x['job'] and x['t'] - p['t'] >= 300:
            rates[n] = (x['gen'] - p['gen']) / (x['t'] - p['t']) / GPUS
    state['prev'] = {n: x for n, x in cur.items() if x}
    best = max(rates.values()) if rates else 0
    log('gen tok/s/GPU: ' + (' '.join(f'{n}={r / 1000:.1f}k' + ('(drain)' if n in drain else '') for n, r in sorted(rates.items()))
                             or 'n/a') + f'; active {len(act)}')
    since = state.setdefault('drain_since', {})
    for n in drain:
        t0 = since.setdefault(n, time.time())
        flag = Path(a.log_dir) / f'release_now.{n}'
        if n in rates and rule_30(rates[n], best, time.time() - t0) and not flag.exists():
            log(f'30% rule: {n} at {rates[n] / 1000:.1f}k < 30% of the best after {(time.time() - t0) / 60:.0f} min draining')
            if a.apply:
                flag.write_text(time.strftime('%F %T'))
    state['drain_since'] = {n: v for n, v in since.items() if n in drain}
    elig = {n: r for n, r in rates.items() if n in act and time.time() - (cur[n]['healthy_at'] or 0) > 1200}
    if len(act) <= 1 or drain or _draining_now(a.log_dir):
        state['dlow'] = state['slow'] = 0
        return
    dem = sum(pinned(a.runs_root).values()) + sum(unclaimed(r) for root in a.runs_root for r in runs(root)
                                                  if stop_state(r) is None)
    state['dlow'] = state.get('dlow', 0) + 1 if demand_low(dem, len(act), a.n_star) else 0
    log(f'demand {dem} vs (servers - 1) x {a.n_star} = {(len(act) - 1) * a.n_star}: low tick {state["dlow"]}')
    if state['dlow'] >= 2:
        load = {n: (cur.get(n) or {}).get('load', 0) for n in act}
        victim, partner = pick_release(act, load, {n: host_of(n) for n in act},
                                       allow_pair=demand_low(dem, len(act) - 1, a.n_star))
        why = f'demand {dem} < (servers - 1) x {a.n_star} for 2 ticks' + (f'; co-located with {partner}' if partner else '')
        log(f'DOWNSIZE {victim}' + (f' + {partner} (one condor_rm)' if partner else '') + f': {why}')
        state['dlow'] = 0
        _spawn_drain(a, [victim] + ([partner] if partner else []), why)
        return
    slow = laggard(elig)
    state['slow'] = state.get('slow', 0) + 1 if slow else 0
    if slow and state['slow'] >= 2:
        why = f'{slow} at {elig[slow] / 1000:.1f}k < 60% of the best while the others are >= 85% (2 ticks)'
        log(f'DOWNSIZE {slow}: {why}')
        state['slow'] = 0
        _spawn_drain(a, [slow], why)


def cmd_drain_release(a, state):
    """Mark the servers 'drain' in the aggregate (listed, never open: running attempts keep their URL) and out of the
    single-turn filler; wait until EVERY one is verified drained (0 pinned sessions and 0 vLLM running + waiting, twice
    60 s apart), has a release-now file written during this drain (30% rule: released with its sessions, which retry
    elsewhere), or its job left the queue; then release them in ONE condor_rm (co-located servers free their node
    together) and drop the released ones from the members file. A release that fails is retried 3 times, then the
    server stays marked 'drain' (still listed: something must watch it). After --max-drain-min the drain gives up and
    leaves the servers marked 'drain' for a decision. Without --apply: print the state once."""
    from tbshared import serving
    log = _logger(Path(a.log_dir) / 'downsize.log')
    names = a.names
    if not a.apply:
        for n in names:
            log(f'{n}: pinned/vLLM {sessions_on(n, a.runs_root)} (dry run: nothing marked)')
        return []
    pid = Path(a.log_dir) / f'drain_release.{"+".join(names)}.pid'
    pid.write_text(str(os.getpid()))
    try:
        for n in names:
            (Path(a.log_dir) / f'release_now.{n}').unlink(missing_ok=True)   # a flag from an earlier drain is stale
            set_member(a.members, n, drain=True)
            comment_out(a.flat_members, n, 'drain-release')
        log(f'draining {" + ".join(names)}: {a.reason}')
        ok, t0 = dict.fromkeys(names, 0), time.time()
        while True:
            for n in names:
                if (Path(a.log_dir) / f'release_now.{n}').exists() or serving.state(n, SERVING)['state'] == 'stopped':
                    ok[n] = DRAINED_TICKS
                    continue
                p, rw = sessions_on(n, a.runs_root)
                ok[n] = ok[n] + 1 if (p, rw) == (0, 0) else 0
            if all(v >= DRAINED_TICKS for v in ok.values()):
                break
            if time.time() - t0 > a.max_drain_min * 60:
                log(f'drain of {" + ".join(names)} NOT finished after {a.max_drain_min:.0f} min: left marked drain, '
                    'nothing released (decide: wait, or the 30% rule)')
                return []
            time.sleep(60)
        left = {n: sessions_on(n, a.runs_root) for n in names}
        todo, recs = list(names), []
        for attempt in range(3):
            got = serving.release_together(todo, a.reason, SERVING)
            recs += [r for r in got if r['action'] == 'removed' or r.get('why') == 'not in the queue']
            todo = [r['name'] for r in got if r not in recs]
            if not todo:
                break
            time.sleep(30)
        for r in recs:
            set_member(a.members, r['name'], remove=True)
            (Path(a.log_dir) / f'release_now.{r["name"]}').unlink(missing_ok=True)
        log(f'released {" + ".join(r["name"] for r in recs) or "none"} in one condor_rm: '
            + ', '.join(f"{r['name']} {r['action']} {r.get('why') or ''} (in flight pinned/vLLM {left[r['name']]})" for r in recs)
            + (f'; RELEASE FAILED for {todo}: still marked drain' if todo else ''))
        return [r['name'] for r in recs]
    finally:
        pid.unlink(missing_ok=True)


def cmd_sweep(a, state):
    """Every --every s per member server: gen tok/h (own counters), live pinned sessions, units/h = SERVER_UNITS +
    sessions x (all running Pi workers' units / all live sessions), tokens per unit. The cap sweep sets 'NAME cap=N' in
    the members file (aggregate.py) and compares tokens/unit across caps; the knee was ~400 sessions per server."""
    log = _logger(Path(a.log_dir) / 'sweep.log')
    act, drain, caps = members(a.members)
    names = act + drain
    prev = {n: metrics(n) for n in names}
    for _ in range(a.ticks):
        time.sleep(a.every)
        wu = sum(units(j['RequestCpus'], int(j['RequestMemory']) / 1024) for js in worker_jobs().values() for j in js
                 if j['JobStatus'] == '2')
        pin = pinned(a.runs_root)
        ups = wu / max(1, sum(pin.values()))
        rows = []
        for n in names:
            x, p = metrics(n), prev.get(n)
            prev[n] = x
            if not x or not p or x['job'] != p['job'] or x['gen'] < p['gen']:
                continue
            tok_h = (x['gen'] - p['gen']) / (x['t'] - p['t']) * 3600
            s = sum(v for k, v in pin.items() if k in {_v1(u) for u in endpoint(n).get('urls') or []})
            rows.append(f'{n} cap {caps.get(n)} sessions {s} {tok_h / GPUS / 3600 / 1000:.1f}k/GPU '
                        f'{tok_h / 1e6:.1f}M tok/h -> {tokens_per_unit(tok_h, s, ups) / 1000:.0f}k tok/unit')
        log(f'worker units {wu:.0f} ({ups:.3f}/session) | ' + ' | '.join(rows))


INFRA_CLASS = {'userns_setup': 'sandbox start', 'AgentSetupTimeoutError': 'sandbox start', 'BuildError': 'sandbox start',
               'no_harbor_result': 'readiness/proxy', 'pi_backend_unreachable': 'readiness/proxy',
               'worker_stopped': 'churn', 'endpoint_moved': 'churn', 'stale_claim': 'churn', 'hung_session': 'hung',
               'response_budget_accounting': 'accounting'}


def _tool_sec(tar):
    """Environment seconds per model call of one finished attempt (agent/env_clock.json), or None."""
    try:
        with runpack.open_tar(tar) as t:
            n = next(x for x in t.getnames() if x.endswith('agent/env_clock.json'))
            j = json.loads(t.extractfile(n).read())
        return j['env_sec'] / j['model_requests'] if j.get('model_requests') else None
    except Exception:   # noqa: BLE001
        return None


def cmd_contention(a, state):
    """Per suite over the last --minutes: infra rate by type (done files), tool time per call (p50/p90 of 30 sampled
    finished attempts), worker run-queue wait (res samples). Contention shows as tool s/call rising (TB-Sci-lite calm
    ~5 s, 10-15 s contended) and run-queue wait > a few %: give that suite headroom (fewer slots per worker)."""
    t0, now = time.time() - a.minutes * 60, time.time()
    infra, tars, rq = collections.defaultdict(collections.Counter), collections.defaultdict(list), collections.defaultdict(list)
    for root in a.runs_root:
        for run in runs(root):
            suite = run.parent.name.removeprefix(BENCH)
            for f in (run / 'queue' / 'done').glob('*.json') if (run / 'queue' / 'done').exists() else []:
                try:
                    if f.stat().st_mtime < t0:
                        continue
                    r = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                infra[suite]['done'] += 1
                if r.get('infrastructure_failure'):
                    why = r.get('infrastructure_reason') or r.get('error_type') or '?'
                    infra[suite][INFRA_CLASS.get(why, 'other:' + why)] += 1
                elif (run / 'attempts' / f.name[:-5] / 'trial.tar.gz').exists():
                    tars[suite].append(str(run / 'attempts' / f.name[:-5] / 'trial.tar.gz'))
            for f in (run / 'jobs').glob('res.*.jsonl'):
                try:
                    if f.stat().st_mtime < t0:
                        continue
                    for line in f.read_text().splitlines():
                        r = json.loads(line)
                        if r.get('t', 0) >= t0 and r.get('ncpu'):
                            rq[suite].append(r.get('cpu_runq_wait_ms', 0) / (60000 * r['ncpu']))
                except (OSError, ValueError):
                    continue
    rnd = random.Random(0)
    picks = {s: rnd.sample(v, min(30, len(v))) for s, v in tars.items()}
    with ProcessPoolExecutor(8) as ex:
        tool = {s: sorted(x for x in ex.map(_tool_sec, v) if x is not None) for s, v in picks.items()}
    for s in sorted(set(infra) | set(rq)):
        k, tl, r = infra[s], tool.get(s, []), rq[s]
        q = lambda p: f'{tl[min(len(tl) - 1, int(p * len(tl)))]:.1f}' if tl else 'n/a'   # noqa: E731
        types = ', '.join(f'{t} {v / max(1, k["done"]):.1%}' for t, v in k.most_common() if t != 'done') or 'none'
        print(f'{s}: done {k["done"]} infra {types}; tool s/call p50 {q(.5)} p90 {q(.9)} (n={len(tl)}); '
              f'run-queue wait {sum(r) / max(1, len(r)):.1%} of core-time (n={len(r)})')


def cmd_cut_tail(a, state):
    """No tails (feedback_cut_campaign_tails): STOP_WORKERS=stop in every generation run under --runs-root (finishing
    runs live under fin/ and are not touched) and remove the workers of exactly those runs (batch
    aa-pi-<bench>-<run>, never *_fin). Stop the workers/downsize loops first (no resubmits). The cut attempts leave no trial: their tasks lose
    M=2 and are dropped by assemble.py (count them after the records)."""
    log = _logger(Path(a.log_dir) / 'cut_tail.log')
    live = sum(len(k) for root in a.runs_root for r in runs(root) for k in heartbeats(r).values())
    mine = {(r.parent.name, r.name) for root in a.runs_root for r in runs(root)}   # only runs under --runs-root
    ids = [j['id'] for (bench, rid), js in worker_jobs().items() if (bench, rid) in mine and not bench.endswith('_fin')
           for j in js]
    log(f'{"" if a.apply else "DRY "}cut: {live} live attempts, {len(ids)} generation worker jobs')
    if not a.apply:
        return
    for root in a.runs_root:
        for r in runs(root):
            tmp = r / '.STOP_WORKERS.cut'
            tmp.write_text('stop\n')
            tmp.replace(r / 'STOP_WORKERS')
    condor_rm(ids, log)
    log('cut done: STOP_WORKERS=stop in every generation run, generation workers removed')


COMMANDS = {'workers': cmd_workers, 'kill-sparse': cmd_kill_sparse, 'downsize': cmd_downsize,
            'drain-release': cmd_drain_release, 'sweep': cmd_sweep, 'contention': cmd_contention, 'cut-tail': cmd_cut_tail}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=sorted(COMMANDS))
    ap.add_argument('names', nargs='*', help='drain-release: the server(s), released together')
    ap.add_argument('--apply', action='store_true', help='act (default: report only)')
    ap.add_argument('--loop', action='store_true', help='workers / downsize: repeat every --every s')
    ap.add_argument('--every', type=float, default=0, help='s between ticks (workers 60, downsize 600, sweep 300)')
    ap.add_argument('--ticks', type=int, default=6, help='sweep: number of ticks')
    ap.add_argument('--minutes', type=float, default=30, help='contention: window')
    ap.add_argument('--reason', default='', help='drain-release: recorded with the release')
    ap.add_argument('--runs-root', action='append', default=[], help=f'Pi runs root (repeatable; default {RUNS})')
    ap.add_argument('--members', default=str(MEMBERS))
    ap.add_argument('--flat-members', default=str(FLAT_MEMBERS))
    ap.add_argument('--log-dir', default=str(LOGS))
    ap.add_argument('--n-star', type=int, default=N_STAR)
    ap.add_argument('--max-occ', type=float, default=0.25)
    ap.add_argument('--min-cpu', type=float, default=0.5)
    ap.add_argument('--max-drain-min', type=float, default=180, help='drain-release: give up after this many minutes')
    ap.add_argument('--code', default=str(Path(__file__).resolve().parents[2]), help='checkout for pi_eval resubmits')
    ap.add_argument('--py', default='/opt/aai/venvs/harbor/bin/python')
    a = ap.parse_args(argv)
    a.runs_root = [Path(r) for r in a.runs_root] or [RUNS]
    if a.command == 'drain-release' and (not a.names or not a.reason):
        ap.error('drain-release needs NAME(s) and --reason')
    a.every = a.every or {'workers': 60, 'downsize': 600, 'sweep': 300}.get(a.command, 60)
    sf = Path(a.log_dir) / f'ops_{a.command}_state.json'
    state = _json(sf, {}) if a.command == 'downsize' else {}
    while True:
        try:
            COMMANDS[a.command](a, state)
        except Exception as e:   # noqa: BLE001  (a loop survives a bad tick)
            if not a.loop:
                raise
            _logger(Path(a.log_dir) / 'ops.log')(f'{a.command} tick failed: {e!r}')
        if a.command == 'downsize' and a.apply:
            sf.write_text(json.dumps(state))
        if not a.loop:
            return
        time.sleep(a.every)


if __name__ == '__main__':
    main()
