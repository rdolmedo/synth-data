"""Publish packaged SWE-bench-Pro-like tasks into a synth task stream, for the production trace campaign
([train.stream], internal issue 711).

Each pass takes the rounds' packaged tasks not published yet (minus tasks that failed the sampled environment check),
strips what the trace agent must never see (solution/ = the PR's diff, sbp.json = the authoring record), and
publishes them as one immutable chunk (synth.stream.publish). With --follow it repeats every --interval seconds; the
stream ends when <stream>/producer/END_AFTER exists and a pass finds nothing new (or <stream>/producer/STOP exists).

  python -m task_synthesis.swebenchpro.publish <stream> --rounds p1,p2 [--follow] [--interval 300] [--min-chunk 50]
"""
import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

from synth import stream as synth_stream

from task_synthesis.swebenchpro.author import LEAKY_ENV_REPOS, PRIVATE
from task_synthesis.swebenchpro.mine import ROOT


BUG_TARGET = 0.36   # Pro V2: bug 34% + security 3%; rounds run 42-55% bug fixes -> each round's bug_fix tasks are kept
                    # with the probability that brings it to this share


def kinds(task_dir):
    meta = json.loads((task_dir / 'sbp.json').read_text())
    return meta['candidate']['repo'], meta['author'].get('task_kind')


def bug_keep(share, target=BUG_TARGET):
    """P(keep a bug_fix task) so that a round with this bug_fix share publishes `target` bug fixes."""
    if share <= target:
        return 1.0
    return target * (1 - share) / (share * (1 - target))


def kept(task_dir, keep):
    """Bug-fix tasks are downsampled (deterministically, by task id) towards Pro's kind mix."""
    repo, kind = kinds(task_dir)
    if repo in LEAKY_ENV_REPOS:
        return False
    if kind != 'bug_fix':
        return True
    return int(hashlib.sha256(task_dir.name.encode()).hexdigest()[:8], 16) / 16 ** 8 < keep


def ready(rounds, published):
    """[(task_id, task_dir, round)] of packaged tasks not yet published, in round then name order."""
    out = []
    for rd in rounds:
        rdir = ROOT / 'rounds' / rd
        cpath = rdir / 'checks.jsonl'
        failed = {json.loads(x)['id'] for x in (cpath.read_text().splitlines() if cpath.exists() else [])
                  if json.loads(x)['ok'] is False}   # None = tree not verified (GitHub rate limit)
        dirs = [d for d in sorted((rdir / 'tasks').iterdir()) if (d / 'instruction.md').exists()
                and (d / 'environment' / 'Dockerfile').exists() and (d / 'environment' / 'prepare.sh').exists()] \
            if (rdir / 'tasks').exists() else []
        ks = [kinds(d)[1] for d in dirs]
        keep = bug_keep(ks.count('bug_fix') / max(1, len(ks)))
        for d in dirs:
            if d.name not in published and d.name not in failed and kept(d, keep):
                out.append((d.name, d, rd))
    return out


def publish_once(stream, rounds, min_chunk=1, force=False):
    prod = Path(stream) / 'producer'
    prod.mkdir(parents=True, exist_ok=True)
    pub_path = prod / 'published.json'
    published = set(json.loads(pub_path.read_text())) if pub_path.exists() else set()
    new = ready(rounds, published)
    if not new or (len(new) < min_chunk and not force):
        return 0
    tmp = Path(tempfile.mkdtemp(prefix='sbp-stream-'))
    try:
        for tid, task, _ in new:
            shutil.copytree(task, tmp / tid, ignore=lambda d, names: [n for n in names if n in PRIVATE])
        names = [tid for tid, _, _ in new]
        synth_stream.publish(stream, tmp, names=names,
                             source={'producer': 'task_synthesis.swebenchpro.publish', 'rounds': rounds, 'issue': 711},
                             meta={tid: {'round': rd} for tid, _, rd in new})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    tmp_pub = pub_path.with_suffix('.tmp')
    tmp_pub.write_text(json.dumps(sorted(published | set(names))))
    tmp_pub.replace(pub_path)
    print(f'[publish] {len(names)} tasks -> {stream}', flush=True)
    return len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stream')
    ap.add_argument('--rounds', required=True)
    ap.add_argument('--follow', action='store_true')
    ap.add_argument('--interval', type=int, default=300)
    ap.add_argument('--min-chunk', type=int, default=50)
    a = ap.parse_args()
    prod = Path(a.stream) / 'producer'
    while True:
        rounds = [r.strip() for r in a.rounds.split(',') if r.strip()]
        extra = prod / 'rounds.txt'   # more rounds can be added while following, one per line
        if extra.exists():
            rounds += [r for r in extra.read_text().split() if r not in rounds]
        ending = (prod / 'END_AFTER').exists() or (prod / 'STOP').exists()
        n = publish_once(a.stream, rounds, a.min_chunk, force=ending)
        if not a.follow:
            return
        if (prod / 'STOP').exists() or (ending and n == 0):
            synth_stream.end(a.stream, reason='STOP' if (prod / 'STOP').exists() else 'END_AFTER: all rounds published')
            print('[publish] stream ended', flush=True)
            return
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
