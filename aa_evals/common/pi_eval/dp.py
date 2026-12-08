"""vLLM data-parallel ranks behind a registry URL (m5ds #578, 2026-11-22). A dp_internal launch serves its ranks behind
one URL and each rank keeps its own prefix cache, so a multi-turn attempt must stay on one rank (eval_q35 PI_DP_RANK ->
the Pi proxy --dp-rank -> X-data-parallel-rank). Detected only for task-synthesis launches; any other registry (aa-serving
evals, url: specs), an unreadable launch.json or an unknown member is 1 = vLLM balances each request, as before."""
from __future__ import annotations

import json
from pathlib import Path

LOCAL_FLAGS = ('--data-parallel-size-local', '--data-parallel-hybrid-lb', '--data-parallel-external-lb')


def launch_dp_size(registry_dir: Path) -> int:
    """--data-parallel-size of a task-synthesis registry's launch.json; 1 for anything else."""
    try:
        launch = json.loads((Path(registry_dir) / 'launch.json').read_text())
    except (OSError, ValueError):
        return 1
    if launch.get('pipeline') != 'task-synthesis':
        return 1
    argv = [str(x) for x in launch.get('argv') or []]
    if any(f in argv or any(a.startswith(f + '=') for a in argv) for f in LOCAL_FLAGS):
        return 1   # hybrid / external LB: ranks are not all behind this URL
    for i, a in enumerate(argv):
        try:
            if a == '--data-parallel-size':
                return max(1, int(argv[i + 1]))
            if a.startswith('--data-parallel-size='):
                return max(1, int(a.split('=', 1)[1]))
        except (ValueError, IndexError):
            return 1
    return 1


def member_dirs(ep: dict) -> list[Path] | None:
    """Registry dirs behind a resolved endpoint: itself, or an aggregate's members (url_info); None if any is unknown."""
    if not ep.get('registry'):
        return None
    reg = Path(ep['registry']).parent
    if not ep.get('aggregate'):
        return [reg]
    info = ep.get('url_info') or {}
    if not info or any(not (i or {}).get('registry') for i in info.values()):
        return None
    return list(dict.fromkeys(reg.parent / i['registry'] for i in info.values()))


def detect(ep: dict) -> int:
    """The run's data_parallel_size: the largest member size (> 1 turns pinning on; each attempt then uses its own
    server's size, url_size); 1 when any member is unknown."""
    dirs = member_dirs(ep)
    if not dirs:
        return 1
    return max(launch_dp_size(d) for d in dirs)


def url_size(url: str, url_info: dict, registry_dir: str | None, default: int, cache: dict) -> int:
    """DP ranks behind `url` at attempt time: an aggregate member's launch.json (cached per registry and job), else the
    run's size. An aggregate URL with no member info: 1 (no pin rather than an out-of-range rank)."""
    info = (url_info or {}).get(url)
    if info is None:
        return 1 if url_info else default
    if not info.get('registry') or not registry_dir:
        return 1
    key = (info['registry'], info.get('job_id'))
    if key not in cache:
        cache[key] = launch_dp_size(Path(registry_dir).parent / info['registry'])
    return cache[key]
