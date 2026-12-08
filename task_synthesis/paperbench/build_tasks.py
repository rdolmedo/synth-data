"""Stage 3: Harbor tasks from authored addenda.

Task = /home/paper/{paper.md, paper.pdf, addendum.md, blacklist.txt} + PaperBench's Code-Dev instructions verbatim
(code_dev_instructions.txt, frontier-evals b78dab1d) + an environment note (offline CPU sandbox, per-command CPU cap;
the eval harness uses the same note). No rubric and no verifier: tests/test.sh only snapshots the submission.

Usage: python -m task_synthesis.paperbench.build_tasks --round ROUND_DIR --papers PAPERS_DIR --pool candidates.parquet
"""
import argparse
import json
import re
import shutil
import tomllib
from pathlib import Path

import pandas as pd

from task_synthesis.paperbench import audit

HERE = Path(__file__).resolve().parent
BASE = 'local/paperbench-base:3'
CPU_CAP_SEC = 300
ENV_NOTE = f"""
ENVIRONMENT
---
This machine has no GPU and no internet access. Each command you run is limited to {CPU_CAP_SEC} CPU-seconds, which is \
enough to check your code on tiny inputs but not to train models.
"""
MIN_CHARS, MAX_CHARS = 35_000, 220_000   # PaperBench test papers: 55k-190k chars
TEST_SH = """#!/bin/bash
# PaperBench-style synthetic tasks ship no grader (SFT on the traces): snapshot the submission; reward 0.
# The directory is the submission whether or not the agent committed it (an agent can reach the context cap before
# `git init`): list and archive it without .git and without files over 10 MB, plus the git view when there is one.
mkdir -p /logs/verifier
cd /home/submission 2>/dev/null && {
  find . -path ./.git -prune -o -type f -print | sort > /logs/verifier/all_files.txt
  find . -path ./.git -prune -o -type f -size -10M -print0 | tar --null -T - -czf /logs/verifier/submission_dir.tar.gz 2>/dev/null
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git ls-files > /logs/verifier/files.txt 2>&1
    git log --oneline > /logs/verifier/gitlog.txt 2>&1
    git archive --format=tar.gz -o /logs/verifier/submission.tar.gz HEAD 2>/dev/null
  fi
}
echo 0 > /logs/verifier/reward.txt
"""


def instruction():
    return (HERE / 'code_dev_instructions.txt').read_text().rstrip('\n') + '\n' + ENV_NOTE


def blacklist(row, paper_md):
    urls = []
    if isinstance(row.get('github'), str) and 'github.com' in row['github']:
        urls.append(row['github'].strip())
    urls += re.findall(r'https?://github\.com/[\w.-]+/[\w.-]+', paper_md)
    urls = list(dict.fromkeys(u.rstrip('.').rstrip(')') for u in urls))
    return '\n'.join(urls[:3]) if urls else 'none'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', required=True)
    ap.add_argument('--papers', required=True)
    ap.add_argument('--pool', required=True)
    ap.add_argument('--ids', help='only these paper ids (default: every authored record)')
    ap.add_argument('--out', help='task directory (default ROUND/tasks); node-local scratch is much faster than /data')
    ap.add_argument('--filter', action='store_true', help='skip records the audit flags (production)')
    a = ap.parse_args()
    rnd, papers = Path(a.round), Path(a.papers)
    pool = pd.read_parquet(a.pool).set_index('arxiv_id')
    out = Path(a.out) if a.out else rnd / 'tasks'
    out.mkdir(parents=True, exist_ok=True)
    only = {x.strip() for x in open(a.ids) if x.strip()} if a.ids else None
    gh = audit.own_repo_map(a.pool) if a.filter else {}
    built, skipped = [], {}
    for f in sorted((rnd / 'authored').glob('*.json')):
        if f.stat().st_size == 0:
            continue
        rec = json.loads(f.read_text())
        pid = rec['paper_id']
        if only is not None and pid not in only:
            continue
        if rec.get('decision') != 'SUITABLE' or not (rec.get('addendum') or '').strip():
            skipped[pid] = rec.get('decision') or 'failed'
            continue
        bad = audit.flags(rec, gh) if a.filter else []
        if bad:
            skipped[pid] = 'flag:' + ','.join(bad)
            continue
        pdir = papers / pid
        md = (pdir / 'paper.md').read_text()
        row0 = pool.loc[pid].to_dict() if pid in pool.index else {}
        if row0.get('title'):
            # Macros can mangle the LaTeX title; the venue's title is clean.
            md = re.sub(r'\\title\{\n.*?\n\}', lambda m: '\\title{\n' + str(row0['title']).strip() + '\n}', md, count=1, flags=re.S)
        if not MIN_CHARS <= len(md) <= MAX_CHARS:
            skipped[pid] = f'length {len(md)}'
            continue
        row = pool.loc[pid].to_dict() if pid in pool.index else {}
        name = 'pb-' + pid.replace('/', '_').replace('.', '_')
        t = out / name
        if t.exists():
            shutil.rmtree(t)
        (t / 'environment' / 'paper').mkdir(parents=True)
        (t / 'tests').mkdir()
        (t / 'environment' / 'paper' / 'paper.md').write_text(md)
        shutil.copy(pdir / 'paper.pdf', t / 'environment' / 'paper' / 'paper.pdf')
        (t / 'environment' / 'paper' / 'addendum.md').write_text(rec['addendum'].strip() + '\n')
        (t / 'environment' / 'paper' / 'blacklist.txt').write_text(blacklist(row, md) + '\n')
        (t / 'environment' / 'Dockerfile').write_text(f'FROM {BASE}\nCOPY paper/ /home/paper/\nWORKDIR /home\n')
        (t / 'instruction.md').write_text(instruction())
        (t / 'tests' / 'test.sh').write_text(TEST_SH)
        (t / 'tests' / 'test.sh').chmod(0o755)
        # ensure_ascii=False: a non-BMP character (math bold in 2206.06994's title) would become a JSON surrogate pair,
        # which TOML rejects; quotes, backslashes and control characters are still escaped TOML-compatibly.
        title = json.dumps(str(row.get('title', '')), ensure_ascii=False)
        (t / 'task.toml').write_text(f'''schema_version = "1.0"

[metadata]
author_name = "paperbench-synth"
category = "paper_replication_code_dev"
tags = ["paperbench", "code_dev", "{row.get('venue', '')}"]
title = {title}
arxiv_id = "{pid}"
venue = "{row.get('venue', '')}"
gs_citation = {int(row.get('gs_citation', 0) or 0)}
addendum_bucket = "{rec.get('bucket', '')}"

[verifier]
timeout_sec = 600.0

[agent]
timeout_sec = 10800.0

[environment]
network_mode = "no-network"
build_timeout_sec = 1800
cpus = 2
memory_mb = 8192
storage_mb = 20480
gpus = 0
''')
        try:
            tomllib.loads((t / 'task.toml').read_text())
        except tomllib.TOMLDecodeError as e:
            shutil.rmtree(t)
            skipped[pid] = f'task.toml: {e}'
            continue
        built.append(name)
    # Next to the round's records, never inside the task directory (synth.stream publish takes every entry there).
    summary = rnd / ('build_summary.json' if not a.out else f'build_summary-{out.name}.json')
    summary.write_text(json.dumps({'built': built, 'skipped': skipped}, indent=1))
    print(f'built {len(built)} tasks; skipped {len(skipped)}: {skipped}')


if __name__ == '__main__':
    main()
