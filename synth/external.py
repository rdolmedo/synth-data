"""[serving] external: run a campaign on shared model servers of the task-synthesis registry (tbshared.serving,
serve_teacher's <root>/<name>/endpoints.json) instead of its own serving jobs.

  [serving]
  external = ["sbp-analysis", "sbp-analysis-b"]   # registry names, or
  external = "/data/aai/tbench/tasksynth/ds-pool.json"   # a pool file {"names": [...]}: members rotate (a
                                                  # replacement server gets a new name), re-read every tick
  external_max_agents = 125                       # concurrent attempts per server (ops/admission-policy.json
                                                  # max_agents_per_backend overrides it live)

The controller then never submits, scales, drains or releases serving (nor adopts or retains any). Each registry URL is a
backend x<i>r<k>: i is the server's number in this campaign, given the first time the name is listed and kept for good
(names come and go, a backend name must not move to another server), k the URL's place in its endpoints.json. New
attempts go only to listed servers whose endpoints.json is fresh (<= STALE_SEC). Attempts already on a server that
went stale or left the list (being retired) continue while its endpoints.json exists. Once it is gone (removed, or
naming another job, or stale for 5 min) they MOVE to the listed server with the most room (Controller.follow_external):
each attempt's guard reads raw/<uid>/endpoint.txt before every request and answers 503 while its server is
unreachable, which the continuation proxy holds and retries, so the session continues on the new server with its
history (cold prefix cache). Attempts started without an endpoint file are interrupted after 90 s as before. A
dp_internal server (one URL, vLLM
--data-parallel-size N) is one backend with dp_size N: each attempt is pinned to its least-loaded rank by
X-data-parallel-rank (Controller.assign), so its prefix cache stays on one rank; the pin ends with the attempt.

A server is used only when it serves this campaign's teacher exactly: served name, weights revision, the request block
(client model, Pi thinking, sampling overrides, Pi env) and a --max-model-len that holds the protocol's context.
"""
import json
import time
from pathlib import Path

from tbshared import serving as registry

DEFAULT_MAX_AGENTS = 125


def configured(config):
    return bool(config.get('serving', {}).get('external'))


def pool(config):
    """(names, registry root or None): the configured names, or the pool file's "names" and "registry" ([] while the
    file is unreadable: no new attempts, running ones go on)."""
    ext = config.get('serving', {}).get('external') or []
    if isinstance(ext, str):
        try:
            data = json.loads(Path(ext).read_text())
            return [str(n) for n in data.get('names', [])], data.get('registry')
        except (OSError, ValueError, AttributeError):
            return [], None
    return list(ext), None


def names(config):
    return pool(config)[0]


def launch_argv(endpoints_path):
    try:
        return json.loads((Path(endpoints_path).parent / 'launch.json').read_text())['argv']
    except (OSError, ValueError, KeyError, TypeError):
        return None


def flag(argv, name):
    try:
        return argv[argv.index(name) + 1]
    except (ValueError, IndexError, AttributeError):
        return None


def dp_size(rec, argv):
    """DP ranks behind the one URL of a dp_internal server (1 if unknown or another layout), as the pool client reads
    it (task_synthesis/pipeline/llm.py Endpoint._dp_size)."""
    if len(rec.get('urls') or []) != 1 or not argv:
        return 1
    if any(a in argv for a in ('--data-parallel-external-lb', '--data-parallel-hybrid-lb', '--data-parallel-rank')):
        return 1
    try:
        return max(1, int(flag(argv, '--data-parallel-size') or 1))
    except ValueError:
        return 1


def mismatch(rec, argv, teacher, protocol):
    """Why this server cannot serve the campaign (None when it can)."""
    if rec.get('served_name') != teacher.get('served_name'):
        return f'serves {rec.get("served_name")!r}, not {teacher.get("served_name")!r}'
    if rec.get('weights_revision') not in (None, teacher.get('revision')):
        return f'weights revision {rec.get("weights_revision")} != {teacher.get("revision")}'
    if (rec.get('request') or {}) != (teacher.get('request') or {}):
        return 'request block (client model, thinking, sampling overrides or Pi env) differs from the teacher\'s'
    if argv is None:
        return 'launch.json is missing or unreadable'
    try:
        max_len = int(flag(argv, '--max-model-len'))
    except (TypeError, ValueError):
        return 'launch.json has no --max-model-len'
    if max_len < protocol['context_tokens']:
        return f'--max-model-len {max_len} < the protocol context {protocol["context_tokens"]}'
    return None


def backends(config, protocol, ids, include_stale=False, now=None, root=None):
    """(ready, notes): backend name -> record like Controller.backends' for every usable server URL, and registry
    name -> why it is left out. ids (registry name -> number, the controller's state) gets a number for every newly
    listed name. include_stale (the view for attempts already running): also servers whose endpoints.json is stale
    and servers no longer listed (retiring) that still publish one."""
    now = time.time() if now is None else now
    listed, pool_root = pool(config)
    root = root or pool_root
    for name in listed:
        if name not in ids:
            ids[name] = max(ids.values(), default=-1) + 1
    ready, notes = {}, {}
    members = list(dict.fromkeys(listed + (sorted(ids, key=ids.get) if include_stale else [])))
    for name in members:
        i = ids[name]
        path = registry.path(name, root)
        try:
            rec = registry.record(name, root)
        except (OSError, ValueError):
            notes[name] = 'no endpoints.json (stopped or not started)'
            continue
        if not rec.get('healthy_at') or not rec.get('urls'):
            notes[name] = 'starting (not healthy yet)'
            continue
        stale = registry.age(rec, now) > registry.STALE_SEC
        if stale and not include_stale:
            notes[name] = f'endpoints.json is {registry.age(rec, now):.0f} s old'
            continue
        argv = launch_argv(path)
        why = mismatch(rec, argv, config['teacher'], protocol)
        if why:
            notes[name] = why
            continue
        dp = dp_size(rec, argv)
        for k, url in enumerate(rec['urls']):
            backend = f'x{i}r{k}'
            ready[backend] = {'name': backend, 'url': url, 'phase': 'healthy', 'dp_size': dp, 'external': name,
                              'job_id': rec.get('job_id'), 'healthy_at': rec['healthy_at'],
                              'identity': f'{rec.get("job_id")}/{name}/{url}/{rec["healthy_at"]}',
                              'kv_capacity_tokens': None, 'kv_block_tokens': None, 'kv_offload_tokens': 0,
                              'publisher_stale': stale}
    return ready, notes
