"""Stage C of the SWE-bench Science pipeline: agentic DeepSeek authors turn REAL scientific bug fixes into repair tasks.

Each spec is one mined upstream fix (select/round-*/picked.jsonl) placed on a historical snapshot of its repo (a commit
before the fix where the buggy code is unchanged), with a verified environment at that snapshot. The author works
OFFLINE in that environment, where the bug is naturally present, and is shown the fix itself: the diff, the pull
request and any linked issue. It builds the task materials next to the
source, as in the benchmark's task directories:
  /app/reproduce.py            an offline observation workbench (evidence of the symptom, not an oracle)
  /app/fixtures/ (or data/)    small scientific input
  /app/notes/... (assigned)    method material: definitions/conventions needed to judge correct behaviour
  /app/reproduction.md (opt.)  how to run the workbench and read its report
and writes /task/instruction.md (symptom-level statement, genre guide + assigned style slots) and /task/meta.json.
`compare` runs reproduce.py on the snapshot and with the fix's source diff applied; submit requires deterministic
observations that differ, a fixed run that exits 0, /app/source untouched, and no leak of the fix (faulty
paths/functions in the statement, fix code in the materials).

The materialized Harbor task builds FROM the snapshot's shared base: the materials copied to /app, the source's
history removed and /app committed as a single baseline (as in the benchmark). solution/ keeps the upstream fix
(private; stripped when publishing).

  python -m task_synthesis.swesci.author plan <round> --select r1 --survey s1 [--seed 0] [--efforts high,max]
  python -m task_synthesis.swesci.author submit <round> --gen sbp-analysis-b [--concurrency 48]
  python -m task_synthesis.swesci.author run <round> ...      # inside the job
  python -m task_synthesis.swesci.author report <round>
"""
import argparse
import asyncio
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path

from task_synthesis.deepswe.agent import BASH_TOOL, Box, Done, Session, base_image, release_base, tool
from task_synthesis.deepswe.common import run_queue
from task_synthesis.pipeline.check import drop_dir
from task_synthesis.pipeline.round import with_effort

from .common import ROOT, Admission, read_json, write_json
from .mine import MINE
from .select import ALLOWED_REPO_KINDS, DIFFS, SEL, license_ok, repo_science, split_diff
from .survey import ROUNDS as SURVEYS, bash_handler

ROUNDS = ROOT / 'author'
STYLE = ROOT / 'style'
MAX_COMMANDS = 120
RUN_TIMEOUT = 300
DIFF_CHARS = 12000
TEST_DIFF_CHARS = 4000
PRIVATE = '/task_private'

# Style slots, fitted to the benchmark (annotate/v1 labels over all 119 tasks; numbers only, no task text).
FRAMING = {'research_workflow': 77, 'plain_report': 14, 'snapshot_orientation': 9}
EXPLICIT = {'vague': 48, 'moderate': 43, 'explicit': 9}
METHOD_SHARE = 0.54
INVESTIGATE_SHARE = 0.54
REPRO_STYLE = {'workbench_json': 50, 'exit_code': 30, 'outputs_report': 20}
REPRO_MD_SHARE = 0.3
FIRST_PERSON_SHARE = 0.1
EQUIV_SHARE = 0.45      # framing hint: present the symptom as equivalent setups disagreeing, when the bug allows it
BENCH_WORDS = [56, 71, 75, 76, 79, 82, 83, 94, 95, 96, 98, 103, 103, 110, 113, 113, 113, 115, 116, 118, 119, 120, 121,
               121, 123, 125, 127, 127, 128, 128, 131, 131, 133, 133, 133, 134, 134, 135, 137, 137, 137, 137, 138, 138,
               139, 143, 144, 147, 149, 150, 151, 151, 151, 152, 152, 152, 153, 153, 155, 155, 156, 160, 162, 163, 163,
               165, 166, 168, 169, 169, 170, 170, 175, 175, 177, 179, 180, 181, 183, 184, 187, 188, 188, 190, 192, 193,
               193, 195, 196, 196, 199, 200, 201, 202, 206, 209, 212, 215, 217, 221, 221, 222, 224, 229, 236, 249, 250,
               251, 253, 257, 259, 265, 271, 273, 291, 309, 324, 343, 398]
CONTRACTS = ['representation_invariance', 'units_and_conventions', 'physical_invariant', 'numerical_stability',
             'boundary_or_edge_regime', 'file_format_or_data_model', 'statistical_or_inference',
             'missing_algorithmic_capability']

FRAMING_TEXT = {
    'research_workflow': 'research workflow: a group, lab, consortium, collaborator or analyst uses the supplied '
                         'historical snapshot for a concrete scientific purpose; the run completes but the result is '
                         'scientifically wrong, inconsistent or implausible{voice}',
    'plain_report': 'plain software report: a direct, neutral description of the workflow and what goes wrong, '
                    'with little narrative',
    'snapshot_orientation': 'snapshot orientation: open with "You are working on a pinned snapshot of `{repo}`, a '
                            '<one-line description> library ...", then the symptom',
}
EXPLICIT_TEXT = {
    'vague': 'vague: the correct behaviour is left to be inferred from the science and the method material ("so the '
             'workflow agrees with the documented definition"); state the symptom, not the target values',
    'moderate': 'moderate: name the property the repaired workflow must satisfy (an invariance, a range, a convention, '
                'a format rule) in one or two sentences, without numbers from the fix',
    'explicit': 'explicit: state the expected behaviour precisely (still without naming code or describing the fix)',
}
REPRO_TEXT = {
    'workbench_json': 'an "observation workbench": it prints a compact JSON report of the observations (the numbers or '
                      'fields that should agree but do not); it makes no pass/fail claim',
    'exit_code': 'a diagnostic: it prints its observations and exits 1 when the scientific inconsistency is present, 0 '
                 'when it is not, and 2 on a runner/environment failure (state this contract in the statement)',
    'outputs_report': 'a workflow run that writes its report files under /app/outputs/ (JSON or CSV) and prints where '
                      'they are; it exits nonzero only if the outputs are missing or non-finite',
}


# ------------------------------------------------------------------------------------------------------ planning
def pick(rng, w):
    k = list(w)
    return rng.choices(k, weights=[w[x] for x in k])[0]


def good_surveys(survey_rounds):
    """(repo, snapshot sha) -> verified environment, over the given survey rounds (comma-separated)."""
    out = {}
    rounds = survey_rounds.split(',')
    if survey_rounds in ('*', 'all'):   # every survey round but the smoke ones
        rounds = sorted(x.name for x in SURVEYS.iterdir() if (x / 'work').is_dir() and not x.name.startswith('s0'))
    for rnd in rounds:
        for p in sorted((SURVEYS / rnd.strip() / 'work').glob('*/record.json')):
            r = read_json(p)
            if r and r.get('status') == 'good' and r.get('env_ref'):
                out[(r['repo'], r['sha'])] = {'env_ref': r['env_ref'], 'sha': r['sha'], 'survey_dir': str(p.parent)}
    return out


def pr_text(repo, number):
    for line in open(MINE / 'prs' / f'{repo.replace("/", "__")}.jsonl'):
        r = json.loads(line)
        if r['number'] == number:
            return r
    return None


CRASH_CAP = 0.10   # crash_or_exception specs per plan (benchmark: ~72% silent; a1 spirit check: the cap must hold here)
CRASH_FEATURE = re.compile(r'^\s*(\[[^\]]*\]\s*)?(adds?|added|adding|support(s|ing)?|update[sd]?|updating)\b', re.I)
PLUMBING_PATH = re.compile(r'(_patch|compat|pickl)[^/]*\.py$', re.I)
PLUMBING_LINE = re.compile(r'__(set|get)state__|__reduce(_ex)?__|\bpickle\b|\bcopyreg\b')


def plumbing_only(repo, number):
    """True when the fix's source changes are a compatibility shim or serialization only (a1 spirit check: pyro
    "Update torch_patch.py", statsmodels pickle __setstate__): no scientific contract."""
    from .common import pr_diff
    from .select import split_diff
    try:
        src = split_diff(pr_diff(repo, number) or '')['src']
    except Exception:  # noqa: BLE001
        return False
    files = re.findall(r'(?m)^diff --git a/\S+ b/(\S+)', src)
    if not files:
        return False
    if all(PLUMBING_PATH.search(f) for f in files):
        return True
    changed = [x[1:] for x in src.splitlines() if x[:1] in '+-' and not x.startswith(('+++', '---')) and x[1:].strip()
               and not x[1:].strip().startswith('#')]
    return bool(changed) and len(changed) <= 40 and any(PLUMBING_LINE.search(x) for x in changed)


def plan(a):
    """Write <round>/specs.jsonl. Incremental: specs already in the file are kept as they are, and picks whose
    environment has appeared since are added; each spec's style slots come from its own seeded generator, so they do
    not depend on which other picks have an environment yet. Re-run it as surveys finish (author run --follow
    re-reads the file)."""
    surveys = good_surveys(a.survey)
    picked = [json.loads(x) for sel in a.select.split(',') for x in open(SEL / f'round-{sel.strip()}' / 'picked.jsonl')]
    d = ROUNDS / a.round
    d.mkdir(parents=True, exist_ok=True)
    efforts = [e.strip() for e in a.efforts.split(',') if e.strip()]
    old = [json.loads(x) for x in open(d / 'specs.jsonl')] if (d / 'specs.jsonl').exists() else []
    recorded = {s['task_id'] for s in old if (d / 'work' / s['task_id'] / 'record.json').exists()}
    # a spec not authored yet is re-judged by the current gates (a1 spirit check: crash-class features and plumbing);
    # a dropped spec comes back (with the same seeded slots) if it passes later, e.g. once the crash cap has room
    old = [s for s in old if s['task_id'] in recorded or not (
        (s.get('symptom') == 'crash_or_exception' and CRASH_FEATURE.search(s.get('title') or ''))
        or plumbing_only(s['repo'], s['number']))]
    have = {s['task_id'] for s in old}
    specs, skipped = [], Counter()
    kinds = repo_science()
    authored = set()      # PRs that already have a task (or an abstention) in another author round
    for rp in ROUNDS.glob('*/work/*/record.json'):
        r = read_json(rp)
        if r and rp.parts[-4] != a.round and r.get('status') in ('ok', 'rejected'):
            authored.add((r.get('repo') or r.get('spec', {}).get('repo'), r.get('number') or r.get('spec', {}).get('number')))
    lic = license_ok()
    for c in picked:
        if not lic.get(c['repo'], True):
            skipped['readme_restricted'] += 1
            continue
        if (c['repo'], c['number']) in authored:
            skipped['authored_elsewhere'] += 1
            continue
        if kinds.get(c['repo'], 'core_science') not in ALLOWED_REPO_KINDS:
            skipped['repo_kind'] += 1
            continue
        if a.min_science == 'medium' and c.get('science_knowledge') == 'low':
            skipped['low_science'] += 1
            continue
        sv = surveys.get((c['repo'], c['snapshot']))
        if not sv:
            skipped['no_env'] += 1
            continue
        task_id = f'{c["repo"].replace("/", "__").lower()}-{a.round}-pr{c["number"]}'
        if task_id in have:
            continue
        pr = pr_text(c['repo'], c['number'])
        if not pr:
            skipped['no_pr_text'] += 1
            continue
        if c.get('symptom') == 'crash_or_exception' and CRASH_FEATURE.search(pr['title'] or ''):
            skipped['crash_feature'] += 1   # "Add/Support/Update ...": a missing capability, not a broken contract
            continue
        if plumbing_only(c['repo'], c['number']):
            skipped['plumbing'] += 1
            continue
        rng = random.Random(f'{a.seed}:{task_id}')
        framing = pick(rng, FRAMING)
        spec = {'task_id': task_id, 'repo': c['repo'],
                'env_ref': sv['env_ref'], 'sha': sv['sha'], 'survey_dir': sv['survey_dir'], 'number': c['number'],
                'merged': pr['merged'], 'title': pr['title'], 'body': pr['body'], 'issues': pr['issues'],
                'snapshot_date': c['snapshot_date'], 'contract': c.get('contract') or [], 'symptom': c.get('symptom'),
                'symptom_sketch': c.get('symptom_sketch', ''), 'science_knowledge': c.get('science_knowledge'),
                'fixture': c.get('fixture'), 'task_fit': c.get('task_fit'),
                'framing': framing, 'first_person': framing == 'research_workflow' and rng.random() < FIRST_PERSON_SHARE,
                'explicit': pick(rng, EXPLICIT), 'method': rng.random() < METHOD_SHARE,
                'investigate': rng.random() < INVESTIGATE_SHARE, 'repro_style': pick(rng, REPRO_STYLE),
                'repro_md': rng.random() < REPRO_MD_SHARE, 'equiv_hint': rng.random() < EQUIV_SHARE,
                'words': rng.choice(BENCH_WORDS), 'effort': rng.choice(efforts)}
        specs.append(spec)
    random.Random(f'{a.seed}:{len(old)}').shuffle(specs)   # new specs in mixed repo order
    specs = old + specs
    # crash cap over the whole plan: authored crash specs count; pending ones are admitted in plan order while
    # crash <= CRASH_CAP of the plan (the rest wait for more non-crash specs)
    crash = lambda s: s.get('symptom') == 'crash_or_exception'   # noqa: E731
    room = int(CRASH_CAP / (1 - CRASH_CAP) * sum(not crash(s) for s in specs) + 1e-9)
    room -= sum(crash(s) and s['task_id'] in recorded for s in specs)
    kept = []
    for s in specs:
        if crash(s) and s['task_id'] not in recorded:
            if room <= 0:
                skipped['crash_cap'] += 1
                continue
            room -= 1
        kept.append(s)
    specs = kept
    added = len([s for s in specs if s['task_id'] not in {o['task_id'] for o in old}])
    tmp = d / f'.specs.jsonl.{os.getpid()}'
    with open(tmp, 'w') as f:
        for s in specs:
            f.write(json.dumps(s) + '\n')
    os.replace(tmp, d / 'specs.jsonl')   # runners re-read it while they work: never a half-written file
    write_json(d / 'plan.json', {'select': a.select, 'survey': a.survey, 'tasks': len(specs), 'added': added,
                                 'crash': sum(crash(s) for s in specs),
                                 'skipped': dict(skipped),
                                 'repos': len({s['repo'] for s in specs}),
                                 'framing': dict(Counter(s['framing'] for s in specs)),
                                 'explicit': dict(Counter(s['explicit'] for s in specs)),
                                 'method': sum(s['method'] for s in specs),
                                 'repro_style': dict(Counter(s['repro_style'] for s in specs)),
                                 'effort': dict(Counter(s['effort'] for s in specs))})
    print(json.dumps(read_json(d / 'plan.json'), indent=1))


# ------------------------------------------------------------------------------------------------------ authoring
SYSTEM = """You are writing ONE task for scientific-software engineers, built around a REAL bug that was once fixed in
a real scientific library. You are shown the upstream fix (the diff, the pull request and any linked issue). The
library in /app/source is in its state BEFORE that fix, so the bug is present. Engineers will later receive a task
directory like /app and the statement you write, with no access to the fix, and must diagnose and repair the bug
offline.

Your job:
1. Understand the bug scientifically. Read the fix and the code around it in /app/source. Work out which scientific
   contract it breaks (what a researcher would see go wrong and why that is wrong) and which public workflow exposes it.
2. Build the task materials in /app, next to source/ and never inside it:
   - /app/reproduce.py: a small, offline, deterministic workflow that runs the library's PUBLIC API the way a
     researcher would, on realistic scientific input, and reports what it observes. Style: {repro_style}. It must run
     in under 2 minutes on 2 CPUs. It is evidence, not an oracle: no expected correct values, no assertion of the fix,
     no calls to private helpers of the faulty code, and no hints about the cause. Any independent figure it shows
     next to the faulty one must come from a SECOND PUBLIC ROUTE of the same library (another function, estimator or
     code path that should agree), never from a reference you compute yourself (hand-written formula, high-precision
     `decimal`/`mpmath` column, values copied from elsewhere). No `matches_*`/`same_as_*`/`agrees` booleans and no
     comments saying what a value "should" be; per-check lines report what was observed, not the expected behaviour.
   - Input data under /app/fixtures/ (or /app/data/): small (well under 5 MB in total) and realistic for the field.
     Synthetic data generated by you or data files shipped with the library are both fine.
{method_block}{repro_md_block}3. Call `compare`. It runs `python reproduce.py` from /app twice: on the library as it is (buggy) and with the
   upstream fix applied. The observations must differ in the way your statement describes. Iterate until they do.
4. Write /task/instruction.md (the statement: genre guide below plus your assignment) and /task/meta.json, then call
   submit.

Rules:
- Do not modify anything under /app/source; it must stay exactly as given (`git -C /app/source status --porcelain`
  empty). Scratch work goes under /tmp.
- Nothing you write may reveal the fix. The statement names no faulty file, function or line, does not describe the
  cause, and gives no expected values from the fix; the materials contain no code from the fix. The statement
  describes the observed symptom in scientific terms and asks for a general repair.
- The statement must stand on its own for someone who never saw the pull request: never mention the pull request,
  the issue, an upstream or later version, or a bug report.
- Every contract, invariant and generalisation you state (in the statement, the notes or workbench comments) must be
  TRUE of the correctly fixed library over the whole scope you name, not just on your fixture: an engineer who
  implements the right science must be able to satisfy every sentence. If a property holds only under a condition
  (e.g. only for AUC above 0.5, only for exact solvers, only away from a boundary), state the condition or leave the
  claim out; never require agreement between methods that the science does not guarantee (a greedy method need not
  match an exact one). When unsure, check the claim on extra inputs with the fix applied to a copy under /tmp.
- Build the task on the behaviour change only. When the fix also renames, adds or removes parameters or other API
  (e.g. a new keyword, a decorator that changes accepted arguments), the workbench calls only API that exists before
  the fix, without probing signatures or names for the new API, and the statement does not ask for new parameters or
  renames. If the bug cannot be shown without the new API, reject.
- Abstain with `reject` (one sentence why) when, after reading the fix and the code, this is not a fit: the fix does
  not change scientific behaviour (parser or syntax validation, error messages, UI, plotting, configuration,
  packaging, plumbing with no scientific contract), or the bug cannot be shown offline at this snapshot (compare
  never differs, or the fixed run cannot work). Also reject when the fix only adds a missing capability (a feature
  that raised NotImplementedError or a lookup error before), only changes serialization or pickling state, only
  parses names, aliases or strings (e.g. frequency or unit aliases) with no scientific computation behind them, or
  only removes or edits a compatibility shim / monkey-patch. Do not reject merely because the task takes effort.
- The statement always says the repair must be general: it must not hard-code or special-case the supplied inputs,
  their values, names or shapes (use the words "hard-code" or "special-case"; `submit` checks for them).
- No network. You have bash (cwd /app), `compare`, `submit` and `reject`; one context window of about 131k tokens; up to
  {max_commands} commands. Long outputs are cut: read files in ranges and search with rg.

/task/meta.json: {{"title": "...", "contract": [1 to 3 of {contracts}], "symptom": "one sentence",
  "workflow": "the public workflow that exposes the bug", "fixture_source": "synthetic" | "library_data" | "other",
  "method_material": true | false}}

# Genre guide

{style_guide}"""

METHOD_BLOCK = """   - Method material, as one short Markdown file (for example /app/notes/method.md or /app/reference.md, 150-600
     words): the scientific definitions, conventions and contracts a careful engineer would look up to judge the
     correct behaviour (what the quantity means, its units and frames, the invariance or the format rule), written in
     your own words from textbook knowledge and the library's own documentation. It explains the science, not the
     code, and must not point at the bug or the fix.
"""
REPRO_MD_BLOCK = """   - /app/reproduction.md: a few lines on how to run the workbench and what each field of its report means.
"""

USER = """Repository: {repo}
Library: {summary}
Field: {field}
Main workflows (from a survey of the code):
{workflows}
{rebuild_line}
The upstream fix: pull request #{number} ({merged}): {title}
{body}
{issues}
Fix diff (library source; /app/source is the snapshot BEFORE this fix, so the bug is present there):
{diff}
{test_diff}
Classifier notes on this fix (may be wrong): contract {contract}; symptom {symptom}; sketch: {sketch}

Your assignment for the statement:
- Framing: {framing}
- How explicit: {explicit}
- Length: {words} words, within 25%.
- Title: `# <Verb> ...` with a verb that fits (Repair, Restore, Complete, Investigate, ...).{investigate}
{equiv}- Method material: {method}
- Reproduction: {repro}

Start by reading the fix and the code around it."""


class Author:
    def __init__(self, rnd, spec, endpoint, store, style_guide):
        self.rnd, self.spec, self.endpoint, self.store, self.style_guide = rnd, spec, endpoint, store, style_guide
        self.out = rnd / 'work' / spec['task_id']
        self.submits, self.compares, self.last_compare = 0, 0, None
        self.scm_version = None
        stem = DIFFS / f'{spec["repo"].replace("/", "__")}__{spec["number"]}'
        self.parts = split_diff(Path(f'{stem}.diff').read_text())
        self.fix = self.parts['src']        # applies forward at the snapshot (select.place_repo checked it)
        sv = read_json(Path(spec['survey_dir']) / 'survey.json', {})
        self.survey = sv
        rb = Path(spec['survey_dir']) / 'env' / 'rebuild.sh'
        self.rebuild = rb.read_text() if rb.exists() else 'true\n'
        self.compiled = bool(sv.get('compiled')) and self.rebuild.strip() not in ('true', '', ':')

    def prompts(self):
        s, sv = self.spec, self.survey
        wfs = '\n'.join(f'- {w.get("name")}: {w.get("what")} (API: {w.get("public_api")})'
                        for w in (sv.get('workflows') or [])[:12])
        iss = ''.join(f'\nLinked issue #{i["number"]}: {i["title"]}\n{i["body"][:2500]}\n' for i in s['issues'][:2])
        diff = self.parts['src']
        tdiff = self.parts['tests'] if self.parts['tests'].strip() else ''
        voice = ' (write it in the first person, as the researcher)' if s['first_person'] else ''
        system = SYSTEM.format(repro_style=REPRO_TEXT[s['repro_style']], max_commands=MAX_COMMANDS,
                               contracts=json.dumps(CONTRACTS), style_guide=self.style_guide,
                               method_block=METHOD_BLOCK if s['method'] else '',
                               repro_md_block=REPRO_MD_BLOCK if s['repro_md'] else '')
        user = USER.format(
            repo=s['repo'], summary=sv.get('summary', ''), field=sv.get('field', ''), workflows=wfs or '(none)',
            rebuild_line=(f'Compiled code: after editing compiled sources, `bash {PRIVATE}/rebuild.sh` (from '
                          f'/app/source) rebuilds them; compare does this itself.\n' if self.compiled else ''),
            number=s['number'], merged=s['merged'][:10], title=s['title'], body=s['body'][:3000] or '(no description)',
            issues=iss,
            diff=diff[:DIFF_CHARS] + ('\n[... diff truncated]' if len(diff) > DIFF_CHARS else ''),
            test_diff=(f'\nThe fix also changed these tests (for understanding only; do not copy their values):\n'
                       f'{tdiff[:TEST_DIFF_CHARS]}\n' if tdiff else ''),
            contract=', '.join(s['contract']) or '-', symptom=s.get('symptom') or '-', sketch=s.get('symptom_sketch') or '-',
            framing=FRAMING_TEXT[s['framing']].format(voice=voice, repo=s['repo']),
            explicit=EXPLICIT_TEXT[s['explicit']], words=s['words'],
            investigate=(' Ask the engineer to investigate and determine the cause before repairing.'
                         if s['investigate'] else ''),
            equiv=('- If the bug allows it, present the symptom as two equivalent setups (equivalent inputs, '
                   'representations, units, orderings or routes) that should agree but do not.\n'
                   if s['equiv_hint'] else ''),
            method='yes (see the system message)' if s['method'] else 'no separate method document',
            repro=REPRO_TEXT[s['repro_style']] + ('; plus /app/reproduction.md' if s['repro_md'] else ''))
        return system, user

    # ---------------------------------------------------------------------------------------------- tools
    async def run_repro(self):
        rc, out, to = await self.box.exec(f'cd /app && rm -rf outputs && timeout {RUN_TIMEOUT} python reproduce.py',
                                          timeout=RUN_TIMEOUT + 60, cwd='/app')
        _, files, _ = await self.box.exec(
            'cd /app && test -d outputs && find outputs -type f -size -300k | sort | head -20 | '
            'while read f; do echo "== $f"; head -c 3000 "$f"; echo; done', timeout=60, cwd='/app')
        return rc, out.split('\n[stderr]')[0], out, files, to

    async def compare(self, args=None, check_det=False):
        self.compares += 1
        rc0, stdout0, out0, files0, to0 = await self.run_repro()
        det = True
        if check_det:     # a second buggy run: the observations must be reproducible, or "differ" means nothing
            rc0b, stdout0b, _, files0b, _ = await self.run_repro()
            det = (rc0, stdout0.strip(), files0.strip()) == (rc0b, stdout0b.strip(), files0b.strip())
        rc, msg, _ = await self.box.exec(f'cd /app/source && git apply {PRIVATE}/fix.diff' +
                                         (f' && bash {PRIVATE}/rebuild.sh >/tmp/rebuild.log 2>&1' if self.compiled else ''),
                                         timeout=1500, cwd='/app/source')
        if rc != 0:
            await self.restore()
            return f'compare: applying the fix failed: {msg[-1500:]}'
        rc1, stdout1, out1, files1, to1 = await self.run_repro()
        await self.restore()
        same = (rc0, stdout0.strip(), files0.strip()) == (rc1, stdout1.strip(), files1.strip())
        self.last_compare = {'differ': not same, 'rc_buggy': rc0, 'rc_fixed': rc1, 'timeout': to0 or to1,
                             'deterministic': det}
        self.buggy_run = {'rc': rc0, 'stdout': stdout0}
        clip = lambda t: t if len(t) <= 5000 else t[:2500] + '\n[...]\n' + t[-2500:]   # noqa: E731
        return (f'BUGGY library (as given): exit {rc0}{" (timed out)" if to0 else ""}\n{clip(out0)}\n{clip(files0)}\n'
                f'\nWITH THE FIX applied: exit {rc1}{" (timed out)" if to1 else ""}\n{clip(out1)}\n{clip(files1)}\n'
                f'\nResult: the observations are {"IDENTICAL: reproduce.py does not show the bug yet" if same else "DIFFERENT"}.'
                f' (/app/source has been restored to the buggy state.)')

    async def restore(self):
        await self.box.exec('cd /app/source && git checkout -q -- . && git clean -qfd' +
                            (f' && bash {PRIVATE}/rebuild.sh >/tmp/rebuild.log 2>&1' if self.compiled else ''),
                            timeout=1500, cwd='/app/source')

    def leak_problems(self, instruction, materials):
        probs = []
        files = re.findall(r'(?m)^diff --git a/\S+ b/(\S+)', self.parts['src'])
        low = instruction.lower()
        for f in files:
            base = f.rsplit('/', 1)[-1]
            stem = base.rsplit('.', 1)[0]
            if f.lower() in low or (base.lower() in low and stem not in ('__init__',)):
                probs.append(f'the statement names the faulty file {base!r}: describe the workflow instead')
        funcs = set(re.findall(r'(?m)^@@[^@]*@@.*?\bdef (\w+)', self.parts['src']))
        funcs |= set(re.findall(r'(?m)^[+-]\s*def (\w+)', self.parts['src']))
        for fn in funcs:
            if len(fn) > 3 and not fn.startswith('__') and re.search(rf'\b{re.escape(fn)}\b', instruction):
                probs.append(f'the statement names the function {fn!r} that the fix changes: describe the symptom '
                             f'and the public workflow instead')
        added = [l[1:].strip() for l in self.parts['src'].splitlines()
                 if l.startswith('+') and not l.startswith('+++') and len(l[1:].strip()) >= 30]
        for l in added:
            if l in materials:
                probs.append(f'a line of the upstream fix appears in your materials: {l[:80]!r}')
                break
        if re.search(r'(?i)\b(pull request|upstream fix|the fix in|bug report|issue #\d+|later version|github)\b',
                     instruction):
            probs.append('the statement refers to the pull request / issue / upstream history: remove it')
        return probs

    async def reject(self, args):
        reason = str((args or {}).get('reason') or '').strip()
        if len(reason) < 10:
            return 'reject needs a "reason" (one sentence).'
        return Done({'rejected': reason}, 'Recorded. Thank you.')

    async def submit(self, args):
        self.submits += 1
        _, st, _ = await self.box.exec('git -C /app/source status --porcelain | head -20', timeout=60, cwd='/app')
        ctx = Path(tempfile.mkdtemp(prefix='ssc-task-'))
        problems = []
        try:
            files = await self.box.export_dir('/task', ctx / 'task')
        except (FileNotFoundError, ValueError) as e:
            return f'submit: {e}'
        await self.box.exec('mkdir -p /tmp/ws && rm -rf /tmp/ws/* && cd /app && tar cf - --exclude=./source '
                            '--exclude=./outputs --exclude=__pycache__ --exclude=.pytest_cache . | tar xf - -C /tmp/ws',
                            timeout=300, cwd='/app')
        try:
            ws = await self.box.export_dir('/tmp/ws', ctx / 'workspace', max_bytes=6_000_000)
        except (FileNotFoundError, ValueError) as e:
            ws = []
            problems.append(f'task materials in /app could not be exported: {e} (keep them well under 5 MB)')
        if st.strip():
            problems.append('/app/source was modified (`git -C /app/source status --porcelain` lists changes): restore '
                            'it with `git -C /app/source checkout -- . && git -C /app/source clean -fd`')
        for f in ('instruction.md', 'meta.json'):
            if f not in files:
                problems.append(f'/task/{f} is missing')
        if 'reproduce.py' not in ws:
            problems.append('/app/reproduce.py is missing')
        meta, words = {}, 0
        if not problems:
            instr = (ctx / 'task' / 'instruction.md').read_text()
            words = len(instr.split())
            lo, hi = max(45, int(0.7 * self.spec['words'])), int(1.3 * self.spec['words']) + 10
            if not lo <= words <= hi:
                problems.append(f'instruction.md has {words} words; it must be {lo} to {hi} (assigned {self.spec["words"]})')
            if not instr.lstrip().startswith('# '):
                problems.append('instruction.md must start with a `# Title` line')
            try:
                meta = json.loads((ctx / 'task' / 'meta.json').read_text())
                if not isinstance(meta, dict) or not isinstance(meta.get('title'), str) or \
                        not set(meta.get('contract') or ['x']) <= set(CONTRACTS):
                    problems.append(f'meta.json needs a title and contract values from {CONTRACTS}')
            except ValueError as e:
                problems.append(f'meta.json is not valid JSON: {e}')
            materials = '\n'.join((ctx / 'workspace' / f).read_text(errors='ignore') for f in ws
                                  if (ctx / 'workspace' / f).stat().st_size < 2_000_000)
            problems += self.leak_problems(instr, materials)
            if not re.search(r'(?i)hard-?cod|special-?cas', instr):
                problems.append('the statement has no anti-hard-coding clause: say the repair must not hard-code or '
                                'special-case the supplied inputs (their values, names or shapes)')
            repro = (ctx / 'workspace' / 'reproduce.py').read_text(errors='ignore') if 'reproduce.py' in ws else ''
            if re.search(r'\b(matches|same_as)_\w+|["\'](matches|same_as)\w*["\']', repro):
                problems.append('reproduce.py reports a match/agreement flag: report the observed figures only (it is '
                                'evidence, not an oracle)')
            if self.spec['method'] and not any(f.endswith('.md') and f not in ('reproduction.md',) for f in ws):
                problems.append('the assignment asks for a method-material Markdown file in /app (e.g. notes/method.md)')
        if not problems:
            res = await self.compare(check_det=True)
            if not self.last_compare['deterministic']:
                problems.append('two runs of reproduce.py on the same (buggy) library printed different output: make it '
                                'deterministic (fixed seeds; no timings, dates, memory addresses or temp paths in the '
                                'output)')
            elif not self.last_compare['differ']:
                problems.append('compare shows IDENTICAL observations with and without the fix: reproduce.py does not '
                                'show the bug.\n' + res[-3000:])
            elif self.last_compare['rc_fixed'] != 0:
                problems.append(f'with the fix applied reproduce.py exits {self.last_compare["rc_fixed"]}: the fixed '
                                f'library must run the workflow cleanly (exit 0); a crash there means the workbench '
                                f'uses something the snapshot lacks, or the fix needs code from after the snapshot')
            elif self.last_compare['timeout']:
                problems.append('reproduce.py timed out in compare: it must finish in under 2 minutes on 2 CPUs')
        if problems:
            shutil.rmtree(ctx, ignore_errors=True)
            return 'Not accepted yet:\n- ' + '\n- '.join(problems)
        return Done({'dir': str(ctx), 'meta': meta, 'words': words, 'workspace': ws,
                     'compare': self.last_compare}, 'Submitted. Thank you.')

    async def scm_pretend_version(self):
        """The snapshot's setuptools-scm version (None when the project does not use it or it cannot be read)."""
        rc, out, _ = await self.box.exec(
            'grep -rqsE "setuptools[_-]scm" pyproject.toml setup.py setup.cfg meson.build || exit 3; '
            'python -c "import setuptools_scm; print(setuptools_scm.get_version())"', timeout=120, cwd='/app/source')
        v = out.split('\n[stderr]')[0].strip().splitlines()[-1].strip() if rc == 0 and out.strip() else ''
        return v if re.fullmatch(r'[0-9A-Za-z.+_-]{1,80}', v) else None

    def materialize(self, ctx, meta):
        s = self.spec
        task = self.rnd / 'tasks' / s['task_id']
        if task.exists():
            shutil.rmtree(task)
        env = task / 'environment'
        env.mkdir(parents=True)
        shutil.copytree(ctx / 'workspace', env / 'workspace')
        # the task drops source/.git; setuptools-scm builds (e.g. statsmodels' meson rebuild on import) then cannot
        # find a version (r2: 2 verify failures), so pin the version the snapshot had
        scm_env = f'ENV SETUPTOOLS_SCM_PRETEND_VERSION={self.scm_version}\n' if self.scm_version else ''
        (env / 'Dockerfile').write_text(DOCKERFILE.format(env_ref=s['env_ref'], scm_env=scm_env))
        shutil.copyfile(ctx / 'task' / 'instruction.md', task / 'instruction.md')
        (task / 'solution').mkdir()
        (task / 'solution' / 'fix.patch').write_text(self.fix)
        (task / 'tests').mkdir()
        (task / 'tests' / 'test.sh').write_text(TEST_SH)
        (task / 'task.toml').write_text(task_toml(s, meta))
        write_json(task / 'swesci.json', {'spec': {k: v for k, v in s.items() if k not in ('body', 'issues')},
                                         'meta': meta, 'model': self.endpoint.model})
        return task

    async def verify(self, task, expect):
        """Build the materialized task exactly as a trace run will, run the workbench offline in a fresh sandbox, and
        check it reproduces the buggy observations seen in compare. -> dict (ok, ...)."""
        pin = f'ssc-task-{os.getpid()}-{secrets.token_hex(4)}'
        res = {'ok': False}
        try:
            key, rootfs, meta = await asyncio.wait_for(
                self.store.build_pinned(task / 'environment', label=f'swescitask-{self.spec["task_id"][:40]}', token=pin),
                1800)
        except Exception as e:  # noqa: BLE001
            return {'ok': False, 'stage': 'build', 'error': str(e)[-1500:]}
        try:
            async with Box(self.store, rootfs, meta.env, internet=False, hostname='verify') as vb:
                _, st, _ = await vb.exec('cd /app && git status --porcelain | head; git log --oneline | wc -l; '
                                         'test -d /app/source/.git && echo HAS_SOURCE_GIT', timeout=120, cwd='/app')
                rc, out, to = await vb.exec(f'cd /app && timeout {RUN_TIMEOUT} python reproduce.py',
                                            timeout=RUN_TIMEOUT + 60, cwd='/app')
            stdout = out.split('\n[stderr]')[0]
            lines = [x for x in st.split('\n[stderr]')[0].strip().splitlines() if x.strip()]
            clean = lines == ['1']
            same = (rc, stdout.strip()) == (expect['rc'], expect['stdout'].strip())
            res = {'ok': clean and same and not to, 'stage': 'run', 'rc': rc, 'same_as_compare': same,
                   'git_state': lines, 'timed_out': to, 'tail': out[-1500:]}
        except Exception as e:  # noqa: BLE001
            res = {'ok': False, 'stage': 'sandbox', 'error': str(e)[-1500:]}
        finally:
            try:
                self.store.unmark_in_use(self.store.image_dir(key), pin)
                drop_dir(self.store.image_dir(key))
            except Exception:  # noqa: BLE001
                pass
        return res

    async def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        s = self.spec
        rec = {'task_id': s['task_id'], 'repo': s['repo'], 'number': s['number'], 'start': t0}
        held = False
        try:
            _, rootfs, meta = await base_image(self.store, s['env_ref'], hold=True)
            held = True
            system, user = self.prompts()
            priv = Path(tempfile.mkdtemp(prefix='ssc-priv-'))
            (priv / 'fix.diff').write_text(self.fix)
            (priv / 'rebuild.sh').write_text(self.rebuild)
            async with Box(self.store, rootfs, meta.env, internet=False, hostname='author',
                           binds=[(str(priv), PRIVATE)]) as self.box:
                rc, out, _ = await self.box.exec(
                    f'set -e; cd /app/source && test -z "$(git status --porcelain)" && git apply --check '
                    f'{PRIVATE}/fix.diff && mkdir -p /task', timeout=300, cwd='/app/source')
                if rc != 0:
                    rec.update(status='setup_failed', error=out[-2000:])
                    raise _Stop()
                tools = [dict(BASH_TOOL, function=dict(BASH_TOOL['function'], description=BASH_TOOL['function'][
                    'description'].replace('cwd /app, the repository', 'cwd /app, the task directory; the library is '
                                           'in /app/source'))),
                         tool('compare', 'Run `python reproduce.py` from /app on the buggy library and again with the '
                                         'upstream fix applied; returns both outputs (and /app/outputs files).'),
                         tool('submit', 'Submit /task/instruction.md, /task/meta.json and the materials in /app.'),
                         REJECT_TOOL]
                sess = Session(self.endpoint, f'ssc-author-{s["task_id"]}', tools,
                               {'bash': bash_handler(self.box, cwd='/app'), 'compare': self.compare,
                                'submit': self.submit, 'reject': self.reject},
                               'make sure reproduce.py shows the bug in compare, write /task/instruction.md and '
                               '/task/meta.json, keep /app/source unchanged, and call submit.',
                               MAX_COMMANDS, log_dir=self.out,
                               extra=with_effort(self.endpoint.extra, s['effort']) if s.get('effort') else None)
                await sess.run([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
                sess.save(self.out / 'session.json')
                rec.update(session=sess.record(), submits=self.submits, compares=self.compares)
                if sess.end_reason == 'submitted' and 'rejected' in (sess.result or {}):
                    rec.update(status='rejected', reason=sess.result['rejected'])
                elif sess.end_reason == 'submitted':
                    ctx = Path(sess.result['dir'])
                    self.scm_version = await self.scm_pretend_version()
                    task = self.materialize(ctx, sess.result['meta'])
                    shutil.rmtree(ctx, ignore_errors=True)
                    rec.update(task=str(task), words=sess.result['words'], meta=sess.result['meta'],
                               workspace=sess.result['workspace'], compare=sess.result['compare'])
                    ver = await self.verify(task, self.buggy_run)
                    rec.update(status='ok' if ver['ok'] else 'verify_failed', verify=ver)
                else:
                    rec['status'] = sess.end_reason
            shutil.rmtree(priv, ignore_errors=True)
        except _Stop:
            pass
        except Exception as e:  # noqa: BLE001
            rec.update(status='error', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-4000:])
        finally:
            if held:
                await release_base(self.store, s['env_ref'])
        rec['seconds'] = round(time.time() - t0)
        write_json(self.out / 'record.json', rec)
        return rec


REJECT_TOOL = {'type': 'function', 'function': {
    'name': 'reject',
    'description': 'Abstain: this fix is not a scientific-behaviour bug, or it cannot be shown offline at this snapshot.',
    'parameters': {'type': 'object', 'properties': {'reason': {'type': 'string', 'description': 'one sentence'}},
                   'required': ['reason']}}}


class _Stop(Exception):
    pass


DOCKERFILE = """FROM {env_ref}
{scm_env}COPY workspace/ /app/
RUN set -e; rm -rf /app/source/.git \\
    && cd /app && printf 'outputs/\\n__pycache__/\\n.pytest_cache/\\n' >> .gitignore \\
    && git init -q && git checkout -q -b main && git add -A \\
    && GIT_AUTHOR_DATE=2025-01-01T00:00:00Z GIT_COMMITTER_DATE=2025-01-01T00:00:00Z \\
       git -c user.name='Task baseline' -c user.email=baseline@example.invalid commit -qm baseline \\
    && git reflog expire --expire=now --all && git gc -q --prune=now
WORKDIR /app
"""


TEST_SH = """#!/bin/bash
# SWE-bench-Science-style synthetic tasks ship no verifier (SFT on the traces): record the agent's change; reward 0.
mkdir -p /logs/verifier
cd /app && git add -A >/dev/null 2>&1 && git diff --cached --stat > /logs/verifier/diffstat.txt 2>&1
git -C /app diff --cached > /logs/verifier/model.patch 2>/dev/null
echo 0 > /logs/verifier/reward.txt
"""


def task_toml(s, meta):
    q = json.dumps
    return f'''schema_version = "1.0"

[metadata]
author_name = "swesci-synth"
category = {q((meta.get('contract') or ['repair'])[0])}
tags = [{q(s['framing'])}, {q(s['explicit'])}]
title = {q(meta.get('title', ''))}
repo = {q(s['repo'])}
base_commit = {q(s['sha'])}

[verifier]
timeout_sec = 120.0

[agent]
timeout_sec = 5400.0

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
    await wait_healthy(a.gen)
    endpoint = Endpoint(a.gen, max_in_flight=max(4, a.concurrency * 2))
    store = default_store()
    guide = (STYLE / 'STYLE_GUIDE.md').read_text()
    adm = Admission(endpoint, d, a.target_inflight, override=a.admission_file)

    ran = [0]

    async def one(spec):
        ran[0] += 1
        rec = await Author(d, spec, endpoint, store, guide).run()
        print(f'[author] {spec["task_id"]}: {rec.get("status")} ({rec.get("seconds")} s)', flush=True)

    # --follow: specs.jsonl grows while surveys finish (author plan, incremental: shard 0 re-plans every 15 min with
    # --plan-select/--plan-survey); stop once <round>/DONE exists and nothing is left to author
    async def planner():
        pa = argparse.Namespace(round=a.round, select=a.plan_select, survey=a.plan_survey, seed=0,
                                efforts=a.plan_efforts, min_science='medium')
        while True:
            try:
                await asyncio.to_thread(plan, pa)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            await asyncio.sleep(900)

    if a.follow and a.plan_select and a.shard == 0:
        planner_task = asyncio.create_task(planner())   # noqa: F841 (kept referenced for the life of the loop)
        await asyncio.sleep(5)
    while True:
        specs = [json.loads(x) for x in open(d / 'specs.jsonl')]
        todo = [s for s in specs if not (d / 'work' / s['task_id'] / 'record.json').exists()]
        print(f'{len(todo)} of {len(specs)} tasks to author', flush=True)
        n0 = ran[0]
        if todo:
            await run_queue(todo, lambda s: d / 'work' / s['task_id'], one, a.concurrency, adm, a.run_id,
                            a.shard + a.shard_offset, group_of=lambda s: s['repo'], shards=a.shards)
        if not a.follow or (not todo and (d / 'DONE').exists()):
            break
        if ran[0] == n0:   # nothing this shard could take (the rest is claimed by other shards, or no new specs)
            await asyncio.sleep(300)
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
               'commands_median': med([x['commands'] for x in sess]),
               'submits_median': med([r.get('submits', 0) for r in recs if r.get('session')]),
               'compares_median': med([r.get('compares', 0) for r in recs if r.get('session')]),
               'words_median': med([r['words'] for r in recs if r.get('words')]),
               'seconds_median': med([r['seconds'] for r in recs if r.get('seconds')])}
    write_json(d / 'summary.json', summary)
    print(json.dumps(summary, indent=1))


# nodes with broken or slow /data I/O, or bad hardware (memory: gpu132/gpu110/gpu123/gpu143/gpu166/gpu103/gpu180/gpu108; cpu305, cpu201,
# cpu205, cpu407, cpu307, cpu208, gpu201)
BAD_NODES = ['gpu132', 'gpu110', 'gpu123', 'gpu143', 'gpu166', 'gpu103', 'gpu180', 'gpu108', 'cpu305', 'cpu201', 'cpu205', 'cpu407', 'cpu307',
             'cpu208', 'gpu201']
REQUIREMENTS = ' && '.join(f'(TARGET.UtsnameNodename != "{n}")' for n in BAD_NODES)


def submit(a):
    from synth.common import PROXY_ENV, PYTHON
    from task_synthesis.common import frozen_checkout
    from tbshared import serving
    d = ROUNDS / a.round
    code = frozen_checkout()
    env = {'USER': os.environ.get('USER', 'user'), 'HOME': os.environ.get('HOME', '/home/user'),
           'PYTHONNOUSERSITE': '1', 'PATH': '/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin', 'PYTHONPATH': str(code),
           'HARBOR_NS_PERSIST_IMAGES': '0', 'HARBOR_NS_BUILD_CPUS': '2', 'SWESCI_ROOT': str(ROOT), **PROXY_ENV,
           **serving.forwarded()}
    environment = ' '.join(f"{k}='{v}'" for k, v in env.items())
    run_id = a.run_id or time.strftime('%Y%m%dT%H%M%S')
    sub = d / 'job.sub'
    sub.write_text(f'''universe = vanilla
executable = /bin/bash
arguments = "-c 'export HARBOR_NS_LOCAL=$_CONDOR_SCRATCH_DIR/harbor_ns TMPDIR=$_CONDOR_SCRATCH_DIR/tmp; mkdir -p $_CONDOR_SCRATCH_DIR/tmp; exec {PYTHON} -u -m task_synthesis.swesci.author run {a.round} --gen {a.gen} --concurrency {a.concurrency} --target-inflight {a.target_inflight} --admission-file {a.admission_file} --run-id {run_id} --shard $(Process) --shard-offset {a.shard_offset} --shards {a.jobs + a.shard_offset}{' --follow' if a.follow else ''}{(' --plan-select ' + a.plan_select + ' --plan-survey ' + a.plan_survey + ' --plan-efforts ' + a.plan_efforts) if a.plan_select else ''}'"
initialdir = {code}
output = {d}/job.$(Cluster).$(Process).out
error = {d}/job.$(Cluster).$(Process).err
log = {d}/job.condor.log
request_cpus = {a.cpus}
request_memory = {a.memory_gib * 1024}
request_disk = {a.disk_gib}G
+JobBatchName = "swesci-author-{a.round}"
+MaxRuntime = 172800
+BypassLXCfs = "true"
getenv = false
environment = "{environment}"
requirements = {REQUIREMENTS}
queue {a.jobs}
''')
    r = subprocess.run(['condor_submit_bid', str(a.bid), str(sub)], capture_output=True, text=True, check=True)
    print(r.stdout.strip(), 'run', run_id)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='op', required=True)
    p = sub.add_parser('plan')
    p.add_argument('round')
    p.add_argument('--select', required=True)
    p.add_argument('--survey', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--efforts', default='high')
    p.add_argument('--min-science', default='medium', choices=['low', 'medium'])
    for op in ('run', 'submit'):
        s = sub.add_parser(op)
        s.add_argument('round')
        s.add_argument('--gen', default='sbp-analysis')
        s.add_argument('--concurrency', type=int, default=48)
        s.add_argument('--target-inflight', type=int, default=1200)
        s.add_argument('--admission-file', default='admission.json', help='the round\'s live override file')
        if op == 'run':
            s.add_argument('--run-id', default='manual')
            s.add_argument('--shard', type=int, default=0)
            s.add_argument('--shard-offset', type=int, default=0)
            s.add_argument('--shards', type=int, default=1)
        s.add_argument('--follow', action='store_true')
        s.add_argument('--plan-select', default='')
        s.add_argument('--plan-survey', default='all')
        s.add_argument('--plan-efforts', default='high')
        if op == 'submit':
            s.add_argument('--jobs', type=int, default=1)
            s.add_argument('--run-id', default='')
            s.add_argument('--shard-offset', type=int, default=0)
            s.add_argument('--cpus', type=int, default=24)
            s.add_argument('--memory-gib', type=int, default=128)
            s.add_argument('--disk-gib', type=int, default=400)
            s.add_argument('--bid', type=int, default=35)
    r = sub.add_parser('report')
    r.add_argument('round')
    a = ap.parse_args()
    {'plan': plan, 'run': lambda a: asyncio.run(run_round(a)), 'submit': submit, 'report': report}[a.op](a)


if __name__ == '__main__':
    main()
