"""Stage 1 of the DeepSWE-style pipeline (#708): agentic DeepSeek authors write original feature tasks in surveyed repos.

Each task spec assigns positive slots (no avoid-lists, no judge in the loop): a repo and one of its surveyed
subsystems, a change kind, an interface surface, a scope target, a spec style (structure, length, opening), and the
idea's source (author-invented, or seeded by a real open issue). Within a repo every task gets a distinct
(subsystem, change kind) pair. The author works OFFLINE in the repo's verified environment (the shared base the survey
published: the repo at its pinned commit, dependencies installed), explores the code, and writes
  /task/instruction.md  the spec (DeepSWE's genre, STYLE_GUIDE.md),
  /task/plan.md         a private implementation plan (files/modules, size, design; the trace agent never sees it),
  /task/meta.json       title, slots, the author's size estimate.
It does not implement the feature. The output is a Harbor task whose environment is FROM the repo's shared base.
Context rule: one 131k window, no compaction, finish warning at 80% (agent.Session).

  python -m task_synthesis.deepswe.author plan <round> --survey <survey_round> --tasks N [--issue-share 0.3]
  python -m task_synthesis.deepswe.author submit <round> --gen m5ds-abdec [--concurrency 64]
  python -m task_synthesis.deepswe.author run <round> ...      # inside the job
  python -m task_synthesis.deepswe.author report <round>
"""
import argparse
import asyncio
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import traceback
from collections import Counter, defaultdict
from pathlib import Path

from task_synthesis.pipeline.round import with_effort

from .agent import BASH_TOOL, Box, Done, Session, base_image, bash_handler, release_base, tool
from .common import ROOT, Admission, read_json, run_queue, slug, write_json
from .survey import CHANGE_KINDS, ROUNDS as SURVEYS

ROUNDS = ROOT / 'author'
STYLE = ROOT / 'style'
MAX_COMMANDS = 150
LANG_SHARE = {'typescript': 35, 'go': 35, 'python': 34, 'rust': 5, 'javascript': 4}   # DeepSWE (counts.json)
AUTHOR_CHOICE = 0.2      # share of tasks whose change kind is left to the author (open draws, the TB #25 recipe)
CHANGE_TEXT = {
    'new_library_api': 'new public functions, classes, methods or options on the library',
    'cross_cutting_behaviour': 'a behaviour that threads through many existing code paths (lifecycle, consistency, '
                               'limits, caching, cancellation, retries, observability, persistence)',
    'format_or_protocol': 'support for another file format, encoding, wire protocol or published standard',
    'language_construct': 'new syntax or semantics in an interpreter, DSL, template, query or markup language',
    'algorithmic_capability': 'a new algorithmic operation over the project\'s core data structures',
    'cli_capability': 'a new command, flag or output mode of the CLI',
    'analysis_or_lint_rule': 'a new analysis, check or lint rule',
    'bugfix_contract': 'a correctness repair of existing behaviour, stated as a behaviour contract',
}
SURFACE_TEXT = {'library_api': 'the library API', 'config_or_dsl_syntax': 'configuration or DSL syntax',
                'cli': 'the command line', 'wire_or_file_format': 'a byte or text format',
                'mixed': 'a mix of two surfaces (most often the library API plus a format)'}
STRUCTURE_TEXT = {'prose': 'prose (one to five paragraphs, no headings)',
                  'headed_sections': 'headed sections, each followed by numbered rules or bullets',
                  'mixed': 'prose with one or two bullet lists',
                  'bullets': 'bullets only'}
OPENER_TEXT = {'motivation': 'open with the gap: what users cannot do today and what that costs',
               'summary': 'open with a one-sentence summary of the capability',
               'direct': 'go straight into the contract'}


# ------------------------------------------------------------------------------------------------------ planning
def load_style():
    counts = json.loads((STYLE / 'counts.json').read_text())
    labels = [json.loads(x) for x in open(STYLE / 'labels.jsonl')]   # numeric/label fields only; never shown to the model
    return counts, labels


def kind_weights(counts):
    m = dict(counts['marginals']['change_kind'])
    m['analysis_or_lint_rule'] = m.pop('other', 0)        # 5 of the 7 "other" were lint/analysis rules
    m['bugfix_contract'] = m.pop('bugfix', 0)
    return {k: m.get(k, 0) + 1 for k in CHANGE_KINDS}       # +1 smoothing


def surface_given_kind(counts, kind):
    tab = counts['crosstabs']['change_kind_x_interface_surface']
    src = {'analysis_or_lint_rule': 'other', 'bugfix_contract': 'bugfix'}.get(kind, kind)
    row = tab.get(src, {})
    return {s: row.get(s, 0) + 0.5 for s in SURFACE_TEXT}


def pick(rng, weights):
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def good_repos(survey_round):
    out = []
    for p in sorted((SURVEYS / survey_round / 'work').glob('*/record.json')):
        r = read_json(p)
        if r and r.get('status') == 'good' and r.get('env_ref'):
            s = read_json(p.parent / 'survey.json')
            lang = (r['spec'].get('language') or s.get('language') or '').lower()
            out.append({'repo': r['repo'], 'sha': r['sha'], 'env_ref': r['env_ref'], 'language': lang,
                        'stars': r['spec'].get('stars'), 'survey': s, 'survey_dir': str(p.parent)})
    return out


def allocate(repos, n_tasks, rng):
    """Tasks per repo: language quotas (DeepSWE's mix), split evenly over a language's repos, capped by each repo's
    distinct (subsystem, change kind) pairs; leftovers go to repos with room, then to other languages."""
    by_lang = defaultdict(list)
    for r in repos:
        r['cap'] = sum(len(x.get('change_kinds') or []) for x in r['survey']['subsystems'] if not tooling(x)) - \
            len(r.get('used') or ())
        by_lang[r['language'] if r['language'] in LANG_SHARE else 'other'].append(r)
    total_w = sum(LANG_SHARE[l] for l in LANG_SHARE if by_lang.get(l))
    alloc = Counter()
    left = n_tasks
    for lang in LANG_SHARE:
        rs = by_lang.get(lang) or []
        if not rs:
            continue
        quota = round(n_tasks * LANG_SHARE[lang] / total_w)
        rs = sorted(rs, key=lambda r: -float(r.get('stars') or 0))
        i = 0
        while quota > 0 and any(alloc[r['repo']] < r['cap'] for r in rs):
            r = rs[i % len(rs)]
            if alloc[r['repo']] < r['cap']:
                alloc[r['repo']] += 1
                quota -= 1
                left -= 1
            i += 1
    pool = sorted(repos, key=lambda r: -float(r.get('stars') or 0))
    i = 0
    while left > 0 and any(alloc[r['repo']] < r['cap'] for r in pool):
        r = pool[i % len(pool)]
        if alloc[r['repo']] < r['cap']:
            alloc[r['repo']] += 1
            left -= 1
        i += 1
    return alloc


TOOLING_PREFIXES = ('scripts/', '.github/', 'docs/', 'doc/', 'tools/', 'bench', 'examples/', 'ci/', '.ci/', 'website/')


def tooling(sub):
    """A subsystem that is the repository's own tooling (every path under scripts/, CI, docs, ...): r1 authors put
    "features" there (a release-notes linter) that serve maintainers, not users."""
    paths = [p.removeprefix('./').lstrip('/') for p in sub.get('paths') or []]
    return bool(paths) and all(p.startswith(TOOLING_PREFIXES) for p in paths)


def repo_slots(r, k, counts, rng, used=()):
    """k distinct (subsystem, change kind) pairs for repo r, change kinds drawn by the fitted shares (restricted to
    what the repo's subsystems support), spreading over subsystems first."""
    subs = r['survey']['subsystems']
    pairs = {(i, ck) for i, s in enumerate(subs) if not tooling(s)
             for ck in (s.get('change_kinds') or []) if ck in CHANGE_KINDS} - set(used)
    w = kind_weights(counts)
    used_sub = Counter()
    out = []
    for _ in range(k):
        if not pairs:
            break
        author_choice = rng.random() < AUTHOR_CHOICE
        avail_kinds = {ck for _, ck in pairs}
        ck = pick(rng, {c: w[c] for c in avail_kinds})
        cands = [p for p in pairs if p[1] == ck]
        least = min(used_sub[i] for i, _ in cands)
        i, ck = rng.choice([p for p in cands if used_sub[p[0]] == least])
        pairs.discard((i, ck))
        used_sub[i] += 1
        out.append({'subsystem': i, 'change_kind': None if author_choice else ck, 'change_kind_hint': ck})
    return out


def style_slot(labels, rng):
    """Structure, length (from same-structure tasks), opener and scope, each drawn from the fitted tasks' numbers
    (labels.jsonl numeric/label fields only; nothing from a task's text reaches the model)."""
    structure = rng.choice([l['structure'] for l in labels])
    words = int(rng.choice([l['words'] for l in labels if l['structure'] == structure]))
    return {'structure': structure, 'words': max(80, min(500, words)),
            'opener': rng.choice([l['opener'] for l in labels]),
            'lines_target': int(rng.choice([l['src_lines_added'] for l in labels]))}


def fetch_issues(repo, limit=40):
    """Open issues that read like feature requests (not PRs), newest first: [{number, title, body, labels}]."""
    q = subprocess.run(['gh', 'api', '-X', 'GET', f'repos/{repo}/issues', '-f', 'state=open', '-f', 'per_page=100',
                        '-f', 'sort=created'], capture_output=True, text=True)
    if q.returncode != 0:
        return []
    out = []
    for it in json.loads(q.stdout or '[]'):
        if 'pull_request' in it:
            continue
        labels = [l['name'].lower() for l in it.get('labels', [])]
        title = it.get('title') or ''
        featureish = any(x in ' '.join(labels) for x in ('enhancement', 'feature', 'proposal', 'request')) or \
            re.match(r'(?i)^\s*(\[?feat|feature|add |support |allow |proposal|request)', title)
        if featureish and len(it.get('body') or '') > 80:
            out.append({'number': it['number'], 'title': title, 'body': (it.get('body') or '')[:3000],
                        'labels': labels, 'url': it.get('html_url')})
        if len(out) >= limit:
            break
    return out


def plan(a):
    rng = random.Random(a.seed)
    counts, labels = load_style()
    repos = good_repos(a.survey)
    if not repos:
        raise SystemExit(f'no good repos in survey round {a.survey}')
    used = defaultdict(set)   # slots taken by earlier rounds whose tasks join this set
    for rd in filter(None, (x.strip() for x in a.avoid_rounds.split(','))):
        for line in open(ROUNDS / rd / 'specs.jsonl'):
            sp = json.loads(line)
            used[sp['repo']].add((sp['subsystem'], sp['change_kind_hint']))
    for r in repos:
        r['used'] = used.get(r['repo'], set())
    alloc = allocate(repos, a.tasks, rng)
    d = ROUNDS / a.round
    d.mkdir(parents=True, exist_ok=True)
    specs = []
    for r in repos:
        k = alloc.get(r['repo'], 0)
        if not k:
            continue
        issues = fetch_issues(r['repo']) if a.issue_share > 0 else []
        rng.shuffle(issues)
        for j, slot in enumerate(repo_slots(r, k, counts, rng, r['used'])):
            ck = slot['change_kind'] or slot['change_kind_hint']
            spec = {'task_id': f'{slug(r["repo"]).lower()}-{a.round}-{j:02d}', 'repo': r['repo'], 'sha': r['sha'],
                    'env_ref': r['env_ref'], 'language': r['language'], 'survey_dir': r['survey_dir'],
                    'subsystem': slot['subsystem'], 'change_kind': slot['change_kind'], 'change_kind_hint': ck,
                    'interface_surface': pick(rng, surface_given_kind(counts, ck)), **style_slot(labels, rng)}
            if issues and rng.random() < a.issue_share:
                spec['issue'] = issues.pop()
            specs.append(spec)
    rng.shuffle(specs)
    efforts = [e.strip() for e in a.efforts.split(',') if e.strip()]
    for i, s in enumerate(specs):
        s['effort'] = efforts[i % len(efforts)]
    with open(d / 'specs.jsonl', 'w') as f:
        for s in specs:
            f.write(json.dumps(s) + '\n')
    write_json(d / 'plan.json', {'survey': a.survey, 'tasks': len(specs), 'repos': len([r for r in alloc if alloc[r]]),
                                 'alloc': dict(alloc), 'seed': a.seed, 'issue_share': a.issue_share,
                                 'by_language': dict(Counter(s['language'] for s in specs)),
                                 'by_change_kind': dict(Counter(s['change_kind'] or 'author_choice' for s in specs)),
                                 'with_issue': sum('issue' in s for s in specs),
                                 'by_effort': dict(Counter(s['effort'] for s in specs))})
    print(json.dumps(read_json(d / 'plan.json'), indent=1))


# ------------------------------------------------------------------------------------------------------ authoring
SYSTEM = """You are a senior engineer writing ONE original feature request for a real open-source repository that
you explore first. An engineer will later implement your spec, working only from what you write, in an offline
sandbox identical to yours. Hidden tests check the result, so the spec must define the behaviour precisely.

What you have: the repository at /app (a clean git checkout at a pinned commit, dependencies installed, its test
suite runnable offline), a bash tool, and no network. Read the code until you understand how the assigned part of
the project works, then design a capability that:
- the project does NOT have yet: verify by searching the code, tests, docs and changelog (and quick experiments if
  useful); a capability that already exists, even partly or under another name, is not acceptable;
- fits the project's purpose, architecture and conventions, so a maintainer could accept it as a feature PR;
- is substantial: about {lines_target} lines of production code across several files (typically 3 to 14, often a new
  module), a few hours for a strong engineer; not a toy, a refactor, a rename or a one-line change;
- is observable through the project's public surface and deterministic offline, so tests can pin it down;
- serves the project's USERS through its public library API, CLI, configuration/DSL syntax or file/wire formats:
  never the repository's own tooling (release or build scripts, CI, docs generation, benchmarks, dev scripts);
- extends what the project already has: do not invent a new standalone tool or CLI for a project that ships none.
The assignment below guides you; a natural fit matters more. If the assigned kind of change does not fit this part
of the project naturally, choose the closest kind that does and record it in meta.json.
Do NOT implement it. Do not modify /app: it must stay a clean checkout (`git status --porcelain` empty when you
submit); put scratch experiments under /tmp.

Then write three files and call submit:
- /task/instruction.md: the spec, following the genre guide below and your assigned style. Stay within 25% of the
  assigned length. Be selective: pin what an implementer and tests need (names, signatures, defaults, observable
  behaviour, the error contract where it matters), not every message, rule or corner; a spec that reads like a
  reference manual is too long.
- /task/plan.md (private, never shown to the implementer): the files and modules that would change or be added, the
  key design, a rough estimate of production lines, why the capability is absent today (what you checked), and how
  one would test it.
- /task/meta.json: {{"title": "...", "change_kind": one of {change_kinds}, "interface_surface": "...",
  "subsystem": "...", "est_files": int, "est_lines_added": int}} (the estimates come from your plan, not from the
  assignment)

You have one context window of about 131k tokens and up to {max_commands} commands; long command output is cut, so
read files in ranges and search with rg.

# Genre guide

{style_guide}"""

USER = """Repository: {repo} at commit {sha} (primary language: {language})

What the survey found:
{summary}

Conventions:
{conventions}

Subsystems: {subsystem_names}

Your assignment:
- Part of the project: {sub_name} ({sub_paths}). Public surface: {sub_surface}. Notes: {sub_notes}. Room to grow:
  {sub_room}
- Kind of change: {kind_line}
- Interface the tests will exercise: {surface}
- Spec style: {structure}; {words} words, within 25% (never more than 500); {opener}.
- Scope: about {lines_target} lines of production code.
{issue_block}
Start by exploring the code."""

ISSUE_BLOCK = """- Seed (optional inspiration): a real open issue in this repository. Use it only if it leads to a capability
  that meets every requirement above and is not already implemented; otherwise design your own. Do not mention the
  issue in the spec.
  Issue #{number}: {title}
  {body}
"""

FINISH = 'write /task/instruction.md, /task/plan.md and /task/meta.json, make sure /app is unchanged, and call submit.'


class Author:
    def __init__(self, rnd, spec, endpoint, store, style_guide):
        self.rnd, self.spec, self.endpoint, self.store, self.style_guide = rnd, spec, endpoint, store, style_guide
        self.out = rnd / 'work' / spec['task_id']
        self.submits = 0

    def prompts(self):
        s = self.spec
        survey = json.loads((Path(s['survey_dir']) / 'survey.json').read_text())
        sub = survey['subsystems'][s['subsystem']]
        conv = '\n'.join(f'- {k}: {v}' for k, v in (survey.get('conventions') or {}).items())
        kind_line = (CHANGE_TEXT[s['change_kind']] if s['change_kind'] else
                     f'your choice among what fits this part of the project (for example {CHANGE_TEXT[s["change_kind_hint"]]})')
        issue = s.get('issue')
        system = SYSTEM.format(lines_target=s['lines_target'], change_kinds=json.dumps(CHANGE_KINDS),
                               max_commands=MAX_COMMANDS, style_guide=self.style_guide)
        user = USER.format(repo=s['repo'], sha=s['sha'], language=s['language'], summary=survey.get('summary', ''),
                           conventions=conv, subsystem_names=', '.join(x['name'] for x in survey['subsystems']),
                           sub_name=sub['name'], sub_paths=', '.join(sub.get('paths') or []),
                           sub_surface=sub.get('public_surface', ''), sub_notes=sub.get('notes', ''),
                           sub_room=sub.get('room_to_grow', ''), kind_line=kind_line,
                           surface=SURFACE_TEXT[s['interface_surface']], structure=STRUCTURE_TEXT[s['structure']],
                           words=s['words'], opener=OPENER_TEXT[s['opener']], lines_target=s['lines_target'],
                           issue_block=ISSUE_BLOCK.format(**issue) if issue else '')
        return system, user

    async def submit(self, args):
        self.submits += 1
        rc, st, _ = await self.box.exec('git -C /app status --porcelain | head -20', timeout=60)
        ctx = Path(tempfile.mkdtemp(prefix='dsw-task-'))
        try:
            files = await self.box.export_dir('/task', ctx)
        except (FileNotFoundError, ValueError) as e:
            return f'submit: {e}'
        problems = []
        if st.strip():
            problems.append('/app is not a clean checkout (`git status --porcelain` lists changes): restore it '
                            '(e.g. `git -C /app checkout -- . && git -C /app clean -fd`; put scratch work under /tmp)')
        for f in ('instruction.md', 'plan.md', 'meta.json'):
            if f not in files:
                problems.append(f'/task/{f} is missing')
        if not problems:
            words = len((ctx / 'instruction.md').read_text().split())
            lo, hi = max(50, int(0.6 * self.spec['words'])), min(510, int(1.3 * self.spec['words']) + 10)
            if not lo <= words <= hi:
                problems.append(f'instruction.md has {words} words; the assigned length is {self.spec["words"]}, so '
                                f'it must be {lo} to {hi}: {"tighten it (pin what tests need, drop exhaustive lists)" if words > hi else "add the missing contract details"}')
            try:
                meta = json.loads((ctx / 'meta.json').read_text())
                if not isinstance(meta, dict) or not isinstance(meta.get('title'), str) or \
                        meta.get('change_kind') not in CHANGE_KINDS or not isinstance(meta.get('est_lines_added'), int):
                    problems.append('meta.json needs a title, a change_kind from the list and an integer est_lines_added')
            except ValueError as e:
                problems.append(f'meta.json is not valid JSON: {e}')
            if len((ctx / 'plan.md').read_text().split()) < 80:
                problems.append('plan.md is too short to be a plan (files, design, size, why absent, how to test)')
        if problems:
            shutil.rmtree(ctx, ignore_errors=True)
            return 'Not accepted yet:\n- ' + '\n- '.join(problems)
        return Done({'dir': str(ctx), 'meta': meta, 'words': words}, 'Submitted. Thank you.')

    def materialize(self, ctx, meta):
        s = self.spec
        task = self.rnd / 'tasks' / s['task_id']
        if task.exists():
            shutil.rmtree(task)
        (task / 'environment').mkdir(parents=True)
        (task / 'environment' / 'Dockerfile').write_text(f'FROM {s["env_ref"]}\nWORKDIR /app\n')
        (task / 'instruction.md').write_text(with_commit_line((ctx / 'instruction.md').read_text()))
        (task / 'solution').mkdir()
        shutil.copyfile(ctx / 'plan.md', task / 'solution' / 'plan.md')
        (task / 'tests').mkdir()
        (task / 'tests' / 'test.sh').write_text(test_sh(s['sha']))
        (task / 'task.toml').write_text(task_toml(s, meta))
        write_json(task / 'deepswe.json', {'spec': s, 'meta': meta, 'model': self.endpoint.model})
        return task

    async def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rec = {'task_id': self.spec['task_id'], 'repo': self.spec['repo'], 'start': t0}
        try:
            held = True
            _, rootfs, meta = await base_image(self.store, self.spec['env_ref'], hold=True)
            system, user = self.prompts()
            async with Box(self.store, rootfs, meta.env, internet=False, hostname='author') as self.box:
                await self.box.exec('mkdir -p /task', timeout=30, cwd='/')
                tools = [BASH_TOOL, tool('submit', 'Submit /task/instruction.md, /task/plan.md and /task/meta.json '
                                                   'as final.')]
                effort = self.spec.get('effort')
                sess = Session(self.endpoint, f'author-{self.spec["task_id"]}', tools,
                               {'bash': bash_handler(self.box), 'submit': self.submit}, FINISH, MAX_COMMANDS,
                               log_dir=self.out, extra=with_effort(self.endpoint.extra, effort) if effort else None)
                await sess.run([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
                sess.save(self.out / 'session.json')
                rec.update(session=sess.record(), submits=self.submits)
                if sess.end_reason == 'submitted':
                    ctx = Path(sess.result['dir'])
                    task = self.materialize(ctx, sess.result['meta'])
                    shutil.rmtree(ctx, ignore_errors=True)
                    rec.update(status='ok', task=str(task), words=sess.result['words'], meta=sess.result['meta'])
                else:
                    rec['status'] = sess.end_reason
        except Exception as e:  # noqa: BLE001
            rec.update(status='error', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-4000:])
        finally:
            if locals().get('held'):
                await release_base(self.store, self.spec['env_ref'])
        rec['seconds'] = round(time.time() - t0)
        write_json(self.out / 'record.json', rec)
        return rec


# DeepSWE v1.1 (upstream since 2026-08) ends every instruction with this line and grades only the agent's COMMITTED work
# (`git diff <base> HEAD`, applied in a pristine container). User, 2026-12-04: tasks published from now on carry the same
# line and record committed work the same way (benchmark_conventions); tasks already published stay as they are.
COMMIT_LINE = 'IMPORTANT: Please work on this in a new branch from main and commit everything when you are done.'


def with_commit_line(instruction):
    """The instruction ending in COMMIT_LINE after a blank line, as v1.1's do (idempotent)."""
    body = instruction.rstrip()
    return (body if body.endswith(COMMIT_LINE) else f'{body}\n\n{COMMIT_LINE}') + '\n'


def test_sh(base):
    """tests/test.sh. No verifier (SFT on the traces; the reward is always 0): it records the agent's work as v1.1's
    collect hook does. model.patch = the committed diff against the base (what v1.1 grades); worktree.patch = all work,
    committed or not, untracked files included."""
    if not re.fullmatch(r'[0-9a-f]{7,40}', str(base)):
        raise ValueError(f'base commit {base!r}')
    return f"""#!/bin/bash
# DeepSWE-style synthetic tasks ship no verifier (SFT on the traces): record the agent's work; the reward is always 0.
# model.patch: the COMMITTED diff against the base, as DeepSWE v1.1 collects it; worktree.patch: all work.
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
cd /app || exit 0
git config --global --add safe.directory /app 2>/dev/null
git diff --binary {base} HEAD > /logs/verifier/model.patch 2>/dev/null
git add -A >/dev/null 2>&1
git diff --cached --binary {base} > /logs/verifier/worktree.patch 2>/dev/null
git diff --cached --stat {base} > /logs/verifier/diffstat.txt 2>&1
"""


def benchmark_conventions(task):
    """In place and idempotent, on one task dir: the instruction ends with COMMIT_LINE and tests/test.sh records the
    committed work against task.toml's [metadata] base_commit (test_sh)."""
    task = Path(task)
    base = tomllib.loads((task / 'task.toml').read_text())['metadata']['base_commit']
    (task / 'instruction.md').write_text(with_commit_line((task / 'instruction.md').read_text()))
    (task / 'tests').mkdir(exist_ok=True)
    (task / 'tests' / 'test.sh').write_text(test_sh(base))
    return task


def task_toml(s, meta):
    q = json.dumps
    return f'''schema_version = "1.0"

[metadata]
author_name = "deepswe-synth"
category = {q(meta.get('change_kind', ''))}
tags = [{q(s['language'])}, {q(s['interface_surface'])}]
title = {q(meta.get('title', ''))}
repo = {q(s['repo'])}
base_commit = {q(s['sha'])}

[verifier]
timeout_sec = 120.0

[agent]
timeout_sec = 7200.0

[environment]
network_mode = "no-network"
build_timeout_sec = 1800
cpus = 2
memory_mb = 8192
storage_mb = 20480
gpus = 0
'''


async def run_round(a):
    from harbor_ns.cli import default_store
    from task_synthesis.pipeline.llm import Endpoint, wait_healthy
    d = ROUNDS / a.round
    specs = [json.loads(x) for x in open(d / 'specs.jsonl')]
    todo = [s for s in specs if not (d / 'work' / s['task_id'] / 'record.json').exists()]
    print(f'{len(todo)} of {len(specs)} tasks to author', flush=True)
    await wait_healthy(a.gen)
    endpoint = Endpoint(a.gen, max_in_flight=max(4, a.concurrency * 2))
    store = default_store()
    guide = (STYLE / 'STYLE_GUIDE.md').read_text()
    adm = Admission(endpoint, d, a.target_inflight)

    async def one(spec):
        rec = await Author(d, spec, endpoint, store, guide).run()
        print(f'[author] {spec["task_id"]}: {rec.get("status")} ({rec.get("seconds")} s)', flush=True)

    await run_queue(todo, lambda s: d / 'work' / s['task_id'], one, a.concurrency, adm, a.run_id, a.shard + a.shard_offset,
                    group_of=lambda s: s['repo'], shards=a.shards)
    if a.shard == 0:
        report(a)


def report(a):
    d = ROUNDS / a.round
    recs = [r for r in (read_json(p) for p in sorted((d / 'work').glob('*/record.json'))) if r]
    st = Counter(r.get('status') for r in recs)
    sess = [r['session'] for r in recs if r.get('session')]
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None   # noqa: E731
    summary = {'tasks': len(recs), 'status': dict(st),
               'completion_tokens_median': med([x['completion'] for x in sess]),
               'completion_tokens_total': sum(x['completion'] for x in sess),
               'prompt_max_median': med([x['prompt_max'] for x in sess]),
               'warned': sum(x['warned_at'] is not None for x in sess),
               'commands_median': med([x['commands'] for x in sess]),
               'words_median': med([r['words'] for r in recs if r.get('words')]),
               'est_lines_median': med([r['meta'].get('est_lines_added', 0) for r in recs if r.get('meta')]),
               'seconds_median': med([r['seconds'] for r in recs if r.get('seconds')]),
               'by_effort': {e: {'n': len(g), 'ok': sum(r.get('status') == 'ok' for r in g),
                                 'completion_median': med([r['session']['completion'] for r in g if r.get('session')])}
                             for e, g in groupby_effort(d, recs).items()}}
    write_json(d / 'summary.json', summary)
    print(json.dumps(summary, indent=1))


def groupby_effort(d, recs):
    specs = {json.loads(x)['task_id']: json.loads(x) for x in open(d / 'specs.jsonl')}
    out = defaultdict(list)
    for r in recs:
        out[specs.get(r['task_id'], {}).get('effort', 'default')].append(r)
    return out


def submit(a):
    from synth.common import PROXY_ENV, PYTHON
    from task_synthesis.common import frozen_checkout
    from tbshared import serving
    d = ROUNDS / a.round
    code = frozen_checkout()
    env = {'USER': os.environ.get('USER', 'user'), 'HOME': os.environ.get('HOME', '/home/user'),
           'PYTHONNOUSERSITE': '1', 'PATH': '/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin', 'PYTHONPATH': str(code),
           'HARBOR_NS_PERSIST_IMAGES': '0', 'HARBOR_NS_BUILD_CPUS': '2', 'DEEPSWE_ROOT': str(ROOT), **PROXY_ENV,
           **serving.forwarded()}
    environment = ' '.join(f"{k}='{v}'" for k, v in env.items())
    run_id = a.run_id or time.strftime('%Y%m%dT%H%M%S')   # join a running run: same id, shards past its own
    sub = d / 'job.sub'
    sub.write_text(f'''universe = vanilla
executable = /bin/bash
arguments = "-c 'export HARBOR_NS_LOCAL=$_CONDOR_SCRATCH_DIR/harbor_ns TMPDIR=$_CONDOR_SCRATCH_DIR/tmp; mkdir -p $_CONDOR_SCRATCH_DIR/tmp; exec {PYTHON} -u -m task_synthesis.deepswe.author run {a.round} --gen {a.gen} --concurrency {a.concurrency} --target-inflight {a.target_inflight} --run-id {run_id} --shard $(Process) --shard-offset {a.shard_offset} --shards {a.jobs + a.shard_offset}'"
initialdir = {code}
output = {d}/job.$(Cluster).$(Process).out
error = {d}/job.$(Cluster).$(Process).err
log = {d}/job.condor.log
request_cpus = {a.cpus}
request_memory = {a.memory_gib * 1024}
request_disk = {a.disk_gib}G
+JobBatchName = "deepswe-author-{a.round}"
+MaxRuntime = 172800
+BypassLXCfs = "true"
getenv = false
environment = "{environment}"
requirements = (TARGET.UtsnameNodename != "gpu132") && (TARGET.UtsnameNodename != "gpu110") && (TARGET.UtsnameNodename != "gpu123")
queue {a.jobs}
''')
    r = subprocess.run(['condor_submit_bid', str(a.bid), str(sub)], capture_output=True, text=True, check=True)
    print(r.stdout.strip(), 'run', run_id)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='op', required=True)
    p = sub.add_parser('plan')
    p.add_argument('round')
    p.add_argument('--survey', required=True)
    p.add_argument('--tasks', type=int, required=True)
    p.add_argument('--issue-share', type=float, default=0.3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--avoid-rounds', default='', help='earlier rounds whose slots are taken, e.g. r2')
    p.add_argument('--efforts', default='max', help='author reasoning efforts, assigned round-robin, e.g. max,high')
    for op in ('run', 'submit'):
        s = sub.add_parser(op)
        s.add_argument('round')
        s.add_argument('--gen', default='m5ds-abdec')
        s.add_argument('--concurrency', type=int, default=64)
        s.add_argument('--target-inflight', type=int, default=1200)
        if op == 'run':
            s.add_argument('--run-id', default='manual')
            s.add_argument('--shard', type=int, default=0)
            s.add_argument('--shard-offset', type=int, default=0)
            s.add_argument('--shards', type=int, default=1, help='total shards, for repo affinity')
        if op == 'submit':
            s.add_argument('--jobs', type=int, default=1)
            s.add_argument('--run-id', default='', help='join this running run (adds shards to its queue)')
            s.add_argument('--shard-offset', type=int, default=0)
            s.add_argument('--cpus', type=int, default=16)
            s.add_argument('--memory-gib', type=int, default=96)
            s.add_argument('--disk-gib', type=int, default=400)
            s.add_argument('--bid', type=int, default=35)
    r = sub.add_parser('report')
    r.add_argument('round')
    a = ap.parse_args()
    {'plan': plan, 'run': lambda a: asyncio.run(run_round(a)), 'submit': submit, 'report': report}[a.op](a)


if __name__ == '__main__':
    main()
