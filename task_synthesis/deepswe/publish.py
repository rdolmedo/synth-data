"""Publish authored DeepSWE-style tasks into a synth task stream (#708), for the trace campaigns ([train.stream]).

Each pass takes the rounds' successful tasks not published yet, strips what the trace agent must never see (the
private plan in solution/ and the authoring record deepswe.json), brings the copy to DeepSWE v1.1's conventions (the
"commit everything" instruction line; test.sh records the committed diff: author.benchmark_conventions), and publishes
them as one immutable chunk
(synth.stream.publish). Both trace campaigns (sample 1: eval protocol; sample 2: up to 2 compactions) read the same
stream. With --follow it repeats every --interval seconds and ends the stream once every spec of the rounds has a
record (or <stream>/producer/STOP exists).

  python -m task_synthesis.deepswe.publish <stream> --rounds r2,p1 [--follow] [--interval 600] [--min-chunk 25]
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from synth import stream as synth_stream

from .author import ROUNDS, benchmark_conventions
from .common import read_json, write_json

PRIVATE = ('solution', 'deepswe.json')


def ready(rounds, published):
    """[(task_id, task_dir, round)] of successful tasks not yet published, in record order."""
    out = []
    for rd in rounds:
        for rec_path in sorted((ROUNDS / rd / 'work').glob('*/record.json')):
            r = read_json(rec_path, {})
            tid = r.get('task_id')
            task = ROUNDS / rd / 'tasks' / str(tid)
            if r.get('status') == 'ok' and tid not in published and (task / 'instruction.md').exists():
                out.append((tid, task, rd))
    return out


def all_recorded(rounds):
    for rd in rounds:
        specs = [json.loads(x)['task_id'] for x in open(ROUNDS / rd / 'specs.jsonl')]
        if any(not (ROUNDS / rd / 'work' / t / 'record.json').exists() for t in specs):
            return False
    return True


def publish_once(stream, rounds, min_chunk=1, force=False):
    prod = Path(stream) / 'producer'
    prod.mkdir(parents=True, exist_ok=True)
    published = set(read_json(prod / 'published.json', []))
    new = ready(rounds, published)
    if not new or (len(new) < min_chunk and not force):
        return 0
    tmp = Path(tempfile.mkdtemp(prefix='dsw-stream-'))
    try:
        for tid, task, _ in new:
            shutil.copytree(task, tmp / tid, ignore=lambda d, names: [n for n in names if n in PRIVATE])
            benchmark_conventions(tmp / tid)   # tasks authored before the commit line (12-04) get it when published
        names = [tid for tid, _, _ in new]
        synth_stream.publish(stream, tmp, names=names,
                             source={'producer': 'task_synthesis.deepswe.publish', 'rounds': rounds, 'issue': 708},
                             meta={tid: {'round': rd} for tid, _, rd in new})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    write_json(prod / 'published.json', sorted(published | set(names)))
    print(f'[publish] {len(names)} tasks -> {stream}', flush=True)
    return len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stream')
    ap.add_argument('--rounds', required=True)
    ap.add_argument('--follow', action='store_true')
    ap.add_argument('--interval', type=int, default=600)
    ap.add_argument('--min-chunk', type=int, default=25)
    a = ap.parse_args()
    rounds = [r.strip() for r in a.rounds.split(',') if r.strip()]
    stop = Path(a.stream) / 'producer' / 'STOP'
    while True:
        done = all_recorded(rounds) or stop.exists()
        publish_once(a.stream, rounds, a.min_chunk, force=done)
        if not a.follow:
            return
        if done:
            synth_stream.end(a.stream, reason='all author specs recorded' if not stop.exists() else 'STOP')
            print('[publish] stream ended', flush=True)
            return
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
