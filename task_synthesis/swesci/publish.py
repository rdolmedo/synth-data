"""Publish authored SWE-bench-Science-style tasks into a synth task stream, for the trace campaigns ([train.stream]).

Each pass takes the rounds' successful tasks not published yet, strips what the trace agent must never see (the
upstream fix in solution/ and the authoring record swesci.json), and publishes them as one immutable chunk
(synth.stream.publish). Both trace campaigns (sample 1: eval protocol; sample 2: up to 2 compactions) read the same
stream. With --follow it repeats every --interval seconds and ends the stream once every spec of the rounds has a
record (or <stream>/producer/STOP exists). A round that plans as it goes (author --follow) is complete only once
its DONE file exists too (--wait-done). --exclude: task-id lists (one per line) never published, e.g. the pilot's
tasks (already traced) or ones a spirit check rejected; --exclude-repo drops a repo's tasks (task id prefix).

  python -m task_synthesis.swesci.publish <stream> --rounds r1,r2,a1 --wait-done a1 --exclude pilot/tasks.txt \
      --exclude-repo openqasm__openqasm [--follow] [--interval 600] [--min-chunk 25]
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from synth import stream as synth_stream

from .author import ROUNDS
from .common import read_json, write_json

PRIVATE = ('solution', 'swesci.json')
CRASH_CAP = 0.10   # crash_or_exception tasks in the stream (benchmark ~72% silent; a1 spirit check)


def symptom(task):
    return (read_json(Path(task) / 'swesci.json', {}) or {}).get('spec', {}).get('symptom')


def ready(rounds, published, skip=lambda tid: False):
    """[(task_id, task_dir, round)] of successful tasks not yet published, in record order."""
    out = []
    for rd in rounds:
        for rec_path in sorted((ROUNDS / rd / 'work').glob('*/record.json')):
            r = read_json(rec_path, {})
            tid = r.get('task_id')
            task = ROUNDS / rd / 'tasks' / str(tid)
            if r.get('status') == 'ok' and tid not in published and not skip(str(tid)) \
                    and (task / 'instruction.md').exists():
                out.append((tid, task, rd))
    return out


def all_recorded(rounds, wait_done=()):
    for rd in rounds:
        if rd in wait_done and not (ROUNDS / rd / 'DONE').exists():
            return False
        specs = [json.loads(x)['task_id'] for x in open(ROUNDS / rd / 'specs.jsonl')]
        if any(not (ROUNDS / rd / 'work' / t / 'record.json').exists() for t in specs):
            return False
    return True


def capped(new, prod):
    """new minus crash tasks over CRASH_CAP of everything published (held back in producer/crash_held.json; they go
    out later as silent tasks make room)."""
    counts = read_json(prod / 'counts.json', {}) or {'crash': 0, 'other': 0}
    out = []
    for item in sorted(new, key=lambda x: symptom(x[1]) == 'crash_or_exception'):   # silent ones first
        if symptom(item[1]) == 'crash_or_exception':
            if counts['crash'] + 1 > CRASH_CAP * (counts['crash'] + counts['other'] + 1):
                continue
            counts['crash'] += 1
        else:
            counts['other'] += 1
        out.append(item)
    held = sorted({tid for tid, _, _ in new} - {tid for tid, _, _ in out})
    write_json(prod / 'crash_held.json', held)
    return out, counts


def publish_once(stream, rounds, min_chunk=1, force=False, skip=lambda tid: False):
    prod = Path(stream) / 'producer'
    prod.mkdir(parents=True, exist_ok=True)
    published = set(read_json(prod / 'published.json', []))
    new, counts = capped(ready(rounds, published, skip), prod)
    if not new or (len(new) < min_chunk and not force):
        return 0
    tmp = Path(tempfile.mkdtemp(prefix='dsw-stream-'))
    try:
        for tid, task, _ in new:
            shutil.copytree(task, tmp / tid, ignore=lambda d, names: [n for n in names if n in PRIVATE])
        names = [tid for tid, _, _ in new]
        synth_stream.publish(stream, tmp, names=names,
                             source={'producer': 'task_synthesis.swesci.publish', 'rounds': rounds, 'issue': 712},
                             meta={tid: {'round': rd} for tid, _, rd in new})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    write_json(prod / 'published.json', sorted(published | set(names)))
    write_json(prod / 'counts.json', counts)
    print(f'[publish] {len(names)} tasks -> {stream}', flush=True)
    return len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stream')
    ap.add_argument('--rounds', required=True)
    ap.add_argument('--follow', action='store_true')
    ap.add_argument('--interval', type=int, default=600)
    ap.add_argument('--min-chunk', type=int, default=25)
    ap.add_argument('--wait-done', default='', help='rounds complete only once their DONE file exists (follow rounds)')
    ap.add_argument('--exclude', action='append', default=[], help='file of task ids never to publish')
    ap.add_argument('--exclude-repo', action='append', default=[], help='repo (task id prefix, owner__name) to drop')
    a = ap.parse_args()
    rounds = [r.strip() for r in a.rounds.split(',') if r.strip()]
    wait_done = {r.strip() for r in a.wait_done.split(',') if r.strip()}
    excluded = {x.strip() for f in a.exclude for x in open(f) if x.strip()}
    repos = tuple(f'{r}-' for r in a.exclude_repo)
    skip = lambda tid: tid in excluded or tid.startswith(repos)   # noqa: E731
    stop = Path(a.stream) / 'producer' / 'STOP'
    while True:
        done = all_recorded(rounds, wait_done) or stop.exists()
        publish_once(a.stream, rounds, a.min_chunk, force=done, skip=skip)
        if not a.follow:
            return
        if done:
            synth_stream.end(a.stream, reason='all author specs recorded' if not stop.exists() else 'STOP')
            print('[publish] stream ended', flush=True)
            return
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
