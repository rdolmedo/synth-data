"""Stages 2-4 of the SWE-bench-Pro-like synthesis: select mined PRs, fetch their diffs, have DeepSeek write one task
per PR (or reject it), and package accepted tasks as Harbor task directories.

  python -m task_synthesis.swebenchpro.author select  --round R --target N [--per-repo K] [--seed S]
  python -m task_synthesis.swebenchpro.author diffs   --round R
  python -m task_synthesis.swebenchpro.author trim    --round R --target N [--per-repo K]
  python -m task_synthesis.swebenchpro.author write   --round R --serving NAME [--concurrency C]
  python -m task_synthesis.swebenchpro.author package --round R
  python -m task_synthesis.swebenchpro.author check   --round R [--concurrency C]   (build envs, verify parent tree)
  python -m task_synthesis.swebenchpro.author bundle  --round R[,R2] --out DIR [--only ids.txt]   (trace campaign inputs)

Round directory: ROOT/rounds/<R>/ with candidates.jsonl, diffs/<id>.diff, final.jsonl, authored/<id>.json, tasks/<id>/ (Harbor).

Design (user 2026-12-03): tasks come from real merged PRs of the DeepSWE pool repos; one shared environment per repo
(the DeepSWE survey image) checked out at the PR's parent commit with git history stripped; no verifier (SFT on
traces); the instruction is the SWE-bench Pro V2 opening line + <pr_description> + Pro's Constraints block (pilot2 A/B: hunting -86%;
`package --no-constraints` drops it). See README.md.
The only test-set-derived text in the author prompt is the reviewed, content-free style guide (STYLE).
"""
import argparse
import asyncio
import collections
import json
import random
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from task_synthesis.swebenchpro.mine import ROOT, gh_json

STYLE = ROOT / 'analysis' / 'r1' / 'style_v1.md'
OPENING = ('A code repository is available in the `/app` directory. Your task is to implement the changes necessary to '
           'satisfy the following Pull Request (PR) description:')
TEST = re.compile(r'(^|/)(tests?|__tests__|spec|specs|testdata|fixtures?|e2e)/|_test\.(go|py)$|(^|/)test_[^/]*\.py$'
                  r'|\.(test|spec)\.[cm]?[jt]sx?$|conftest\.py$')
NONSRC = re.compile(r'\.(md|mdx|rst|txt|lock|sum|svg|png|jpg|jpeg|gif|ico|snap|json|ya?ml|toml|cfg|ini|po|pot|csv|html'
                    r'|css|scss|less)$|(^|/)(docs?|vendor|\.github|node_modules|examples?)/|^(dist|build)/|(^|/)CHANGELOG[^/]*$|^(website|site|www)/|\.astro$'
                    r'|package-lock|yarn\.lock|pnpm-lock|go\.mod$')
FIX_TITLE = re.compile(r'^\W*(fix|bug|hotfix)\b', re.I)   # r3: 55% bug fixes vs Pro's 34%: select fewer
BOT = re.compile(r'bot\b|\[bot\]|dependabot|renovate|github-actions|copilot', re.I)
SKIP_TITLE = re.compile(r'^\W*(chore\(deps|build\(deps|fix\(deps|deps[:(]|bump\b|update dependency|\[?release|release\b'
                        r'|v?\d+\.\d+\.\d+$|docs?[:(]|ci[:(]|revert\b|merge (branch|pull)|translations?\b|i18n[:(])', re.I)
# SWE-bench Pro V2 source-line bins (same source-only filter on both sides): share of tasks per bin
PRO_BINS = [((20, 30), 0.04), ((30, 60), 0.30), ((60, 120), 0.27), ((120, 250), 0.20), ((250, 500), 0.12),
            ((500, 1500), 0.07)]
LANG_TARGET = {'go': 0.40, 'python': 0.37, 'ts': 0.12, 'js': 0.11}   # Pro V2: go 40%, python 37%, js/ts 23%


def diff_stats(diff):
    """(source files, source lines changed, test files) of a unified diff, with the same filters as the Pro analysis."""
    files, cur = {}, None
    for line in diff.splitlines():
        m = re.match(r'diff --git a/(\S+)', line)
        if m:
            cur = m.group(1)
            files[cur] = 0
        elif cur and ((line.startswith('+') and not line.startswith('+++')) or
                      (line.startswith('-') and not line.startswith('---'))):
            files[cur] += 1
    src = {f: n for f, n in files.items() if not TEST.search(f) and not NONSRC.search(f)}
    return len(src), sum(src.values()), sum(1 for f in files if TEST.search(f))


def parent_of(pr):
    """The PR's base state: the merge commit's first parent, when the merge commit carries the whole PR (a merge
    commit, a squash, or a one-commit rebase). None for multi-commit rebase merges (base state unknown)."""
    mc = pr.get('mergeCommit') or {}
    parents = [p['oid'] for p in (mc.get('parents') or {}).get('nodes') or []]
    if not parents:
        return None
    if len(parents) == 2:
        return parents[0]
    if (pr.get('commits') or {}).get('totalCount', 0) == 1:
        return parents[0]
    if mc.get('additions') == pr.get('additions') and mc.get('deletions') == pr.get('deletions'):
        return parents[0]   # squash merge: the merge commit's diff equals the PR's
    return None


# Repos whose environment installs the repository's own package NON-editable in site-packages, built or released at a
# later commit than the PR (the solution is readable there). Found by scanning all 350 env bases (12-03).
LEAKY_ENV_REPOS = {'Kozea/WeasyPrint', 'keras-team/keras', 'numpy/numpy', 'onnx/onnx', 'python-poetry/poetry',
                   'tirth8205/code-review-graph', 'pytest-dev/pytest',
                   'scikit-learn/scikit-learn'}   # not leaky: its meson editable install rebuilds from the ignored build/ we drop


def eligible(pr):
    """Cheap filters on the PR's totals (the mined listing has no file lists; source-only sizes come from the diff)."""
    if pr.get('repo') in LEAKY_ENV_REPOS:
        return None
    if pr.get('changedFiles', 0) > 100 or not pr.get('mergeCommit'):
        return None
    login = ((pr.get('author') or {}).get('login') or '')
    if BOT.search(login) or SKIP_TITLE.search(pr.get('title') or ''):
        return None
    total = pr.get('additions', 0) + pr.get('deletions', 0)
    if not (25 <= total < 4000):
        return None
    parent = parent_of(pr)
    if not parent:
        return None
    return {'total_lines': total, 'parent': parent}


def bin_of(lines):
    for i, ((lo, hi), _) in enumerate(PRO_BINS):
        if lo <= lines < hi:
            return i
    return None


def cmd_select(a):
    rd = ROOT / 'rounds' / a.round
    rd.mkdir(parents=True, exist_ok=True)
    repos = {r['repo']: r for r in json.loads((ROOT / 'mining' / 'repos.json').read_text())}
    used = set()
    for prev in (ROOT / 'rounds').glob('*/candidates.jsonl'):
        if prev.parent.name != a.round:
            used |= {json.loads(x)['id'] for x in prev.read_text().splitlines()}
    rng = random.Random(a.seed)
    by_lang = collections.defaultdict(list)   # lang -> [(repo, [cands])]
    for f in sorted((ROOT / 'mining').glob('*.jsonl')):
        prs = [json.loads(x) for x in f.read_text().splitlines()]
        if not prs or prs[0]['repo'] not in repos:
            continue
        repo = prs[0]['repo']
        cands = []
        for pr in prs:
            e = eligible(pr)
            cid = f"{repo.replace('/', '__')}-{pr['number']}"
            if e and cid not in used and not (FIX_TITLE.search(pr.get('title') or '') and rng.random() > a.fix_keep):
                cands.append({**e, 'id': cid, 'repo': repo, 'number': pr['number'], 'pr': pr})
        if cands:
            by_lang[repos[repo]['language']].append((repo, cands))
    out = []
    for lang, share in LANG_TARGET.items():
        n_lang = round(a.target * share)
        groups = by_lang.get(lang, [])
        rng.shuffle(groups)
        # spread over repos (at most per_repo each), and match Pro's size mix within the language
        quota = {i: round(a.oversample * n_lang * s) for i, (_, s) in enumerate(PRO_BINS)}
        taken = collections.Counter()
        pools = {repo: {i: [c for c in cands if bin_of(int(c['total_lines'] * 0.4)) == i] for i in quota}
                 for repo, cands in groups}
        for p in pools.values():
            for lst in p.values():
                rng.shuffle(lst)
        progress = True
        while progress and sum(quota.values()) > 0:
            progress = False
            for repo, _ in groups:
                if taken[repo] >= a.per_repo * a.oversample:
                    continue
                for i in sorted(quota, key=lambda i: -quota[i]):
                    if quota[i] > 0 and pools[repo][i]:
                        c = pools[repo][i].pop()
                        out.append({**c, 'language': lang, 'env_ref': repos[repo]['env_ref'], 'env_sha': repos[repo]['sha'],
                                    'bin': i})
                        quota[i] -= 1
                        taken[repo] += 1
                        progress = True
                        break
        print(f'{lang}: {sum(1 for c in out if c["language"] == lang)} selected from {len(groups)} repos '
              f'(unfilled bins: { {PRO_BINS[i][0]: q for i, q in quota.items() if q > 0} })', flush=True)
    with open(rd / 'candidates.jsonl', 'w') as f:
        for c in out:
            f.write(json.dumps(c) + '\n')
    print(f'{len(out)} candidates -> {rd / "candidates.jsonl"}')


def fetch_diff(c, dst):
    """The PR's change as parent...merge-commit diff (REST compare). Waits out the REST rate limit."""
    if dst.exists():
        return True
    for attempt in range(6):
        p = subprocess.run(['gh', 'api', f"repos/{c['repo']}/compare/{c['parent']}...{c['pr']['mergeCommit']['oid']}",
                            '-H', 'Accept: application/vnd.github.diff'], capture_output=True, text=True,
                           encoding='utf-8', errors='replace', timeout=300)
        if p.returncode == 0 and p.stdout.startswith('diff --git'):
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(p.stdout)
            tmp.replace(dst)
            return True
        if 'rate limit' in p.stderr.lower():
            try:
                q = subprocess.run(['gh', 'api', 'rate_limit'], capture_output=True, text=True, timeout=60)
                wait = max(30, json.loads(q.stdout)['resources']['core']['reset'] - time.time() + 30)
            except (ValueError, KeyError, subprocess.SubprocessError):
                wait = 600
            print(f"rate limited; sleeping {wait:.0f}s", flush=True)
            time.sleep(wait)
            continue
        if p.returncode == 0 or 'not found' in p.stderr.lower() or 'too large' in p.stderr.lower() \
                or '406' in p.stderr or '422' in p.stderr:
            break   # empty/odd diff or a permanent error
        time.sleep(10 * (attempt + 1))
    print(f"{c['id']}: diff failed: {p.stderr[-200:]}", flush=True)
    return False


def cmd_diffs(a):
    import concurrent.futures as cf
    rd = ROOT / 'rounds' / a.round
    (rd / 'diffs').mkdir(exist_ok=True)
    cands = [json.loads(x) for x in (rd / 'candidates.jsonl').read_text().splitlines()]
    with cf.ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda c: fetch_diff(c, rd / 'diffs' / f"{c['id']}.diff"), cands))
    print(f'diffs: {sum(ok)}/{len(cands)}')


def cmd_trim(a):
    """Exact source-only sizes from the diffs; keep `target` candidates matching Pro's language and size mix."""
    rd = ROOT / 'rounds' / a.round
    rng = random.Random(a.seed)
    cands = []
    for x in (rd / 'candidates.jsonl').read_text().splitlines():
        c = json.loads(x)
        dp = rd / 'diffs' / f"{c['id']}.diff"
        if not dp.exists():
            continue
        nsrc, lines, ntest = diff_stats(dp.read_text())
        if nsrc >= 1 and ntest >= 1 and bin_of(lines) is not None:   # Pro tasks all have tests; r1: no-test PRs 13/15 rejected
            cands.append({**c, 'nsrc': nsrc, 'src_lines': lines, 'ntest': ntest, 'bin': bin_of(lines)})
    rng.shuffle(cands)
    out, per_repo = [], collections.Counter()
    for lang, share in LANG_TARGET.items():
        quota = {i: round(a.target * share * s) for i, (_, s) in enumerate(PRO_BINS)}
        for c in cands:
            if c['language'] == lang and quota[c['bin']] > 0 and per_repo[c['repo']] < a.per_repo:
                out.append(c)
                quota[c['bin']] -= 1
                per_repo[c['repo']] += 1
        short = {PRO_BINS[i][0]: q for i, q in quota.items() if q > 0}
        print(f"{lang}: {sum(1 for c in out if c['language'] == lang)} kept; unfilled bins {short}")
    with open(rd / 'final.jsonl', 'w') as f:
        for c in out:
            f.write(json.dumps(c) + '\n')
    print(f'{len(out)} final candidates (of {len(cands)} with diffs) -> {rd / "final.jsonl"}')


BULKY = re.compile(r'(go\.sum|package-lock\.json|yarn\.lock|pnpm-lock\.yaml|\.snap|/testdata/|/fixtures?/|__snapshots__'
                   r'|\.min\.js|\.svg|\.po$|\.pot$|vendor/|\.lock$)')


def clip_diff(diff, cap=70000):
    parts = [p for p in re.split(r'(?m)^(?=diff --git )', diff) if p.strip()]
    out = []
    for p in parts:
        head = p.split('\n', 1)[0]
        if BULKY.search(head) and len(p) > 2000:
            out.append(f'{head}\n[... {p.count(chr(10))} lines of a generated/data file omitted ...]\n')
        else:
            out.append(p)
    if sum(len(p) for p in out) <= cap:
        return ''.join(out)
    share = max(1500, cap // max(1, len(out)))
    return ''.join(p if len(p) <= share else p[:share] + f'\n[... {len(p) - share} chars omitted ...]\n' for p in out)


AUTHOR_PROMPT = """You turn a real, merged pull request into a benchmark task in the style of SWE-bench Pro.

The solver of the task gets the repository checked out at the commit just BEFORE this pull request (with no git \
history and no network) and only the instruction you write. A strong engineer reading your instruction and exploring \
the repository should be able to implement the change (all of it, or the coherent part you choose to specify) so that \
the pull request's own tests would pass. The solver never sees the pull request, its diff or its tests.

Repository: {repo} ({language}) - {description}

=== PULL REQUEST TITLE ===
{title}
=== PULL REQUEST DESCRIPTION ===
{body}
=== LINKED ISSUES ===
{issues}
=== DIFF (source and tests; the solver will NOT see it) ===
{diff}

STEP 1 - decide. Reject (decision "reject") when the change cannot make a good task: dependency or version bumps, \
generated or vendored code, docs/CI/build/packaging-only changes, translations, pure formatting or mechanical \
renames, reverts, test-only changes, changes whose effect cannot be observed without external services, credentials, \
special hardware or a GUI, changes that need a third-party package the repository does not already depend on \
(the solver is offline), trivial one-liners, or changes so diffuse that specifying them means dictating the code. \
Otherwise accept. You may specify a coherent SLICE of a large or mixed pull request (e.g. the behaviour change \
without an unrelated cleanup), as long as the slice is what the tests in the diff mostly exercise.

STEP 2 - write the task, following this style guide, which describes the real benchmark:
---------------- STYLE GUIDE ----------------
{style}
---------------- END STYLE GUIDE ----------------

Rules on top of the style guide:
- Write as an issue/PR description of the CHANGE TO MAKE, from the point of view of the code before the pull \
request: describe the problem or the missing capability, the expected behaviour and the contract.
- Derive the requirements from what the tests in the diff check and from the behaviour the source change \
introduces. State the main contract precisely (names, signatures, exact values, errors, ordering where the tests \
pin them). Leave conventions implicit when the repository reveals them; list those in "implicit".
- Name new public symbols in the interfaces list exactly as the tests and callers use them, one symbol per entry. \
Existing symbols that are only modified, moved or re-exported are described in the requirements, not in the interfaces.
- Never paste code from the diff, never describe the implementation step by step, and never mention the pull \
request, its number, commits, authors, issue numbers, links, test file names or test function names.
- Do not put the requirements or the interfaces inside the problem statement.

FORMAT OF THIS TASK (sampled from the real benchmark's mix of formats; follow it):
{format}

Answer with ONE JSON object and nothing else:
{{
 "decision": "accept" or "reject",
 "reject_reason": "<= 20 words, empty if accepted",
 "task_kind": one of "bug_fix","feature","enhancement","refactor","api_change","performance","security_fix","compat_or_migration",
 "framing": one of "bug_report","feature_request","refactor_request","mixed",
 "scope": "whole" or "slice", "scope_note": "<= 25 words: what the task covers if a slice",
 "problem_statement": "markdown",
 "requirements": ["one requirement per string, without the leading dash"],
 "interfaces": [{{"path": "...", "name": "...", "type": "function|method|class|interface|struct|type|constant|...", "input": "...", "output": "...", "description": "..."}}],
 "implicit": ["checked behaviours you deliberately left unstated because the repository reveals them"],
 "difficulty_1to5": integer
}}"""


# SWE-bench Pro V2 format mix (aggregate counts over the 642 tasks; no task content): title line, section sets,
# section heading level, modal verb of the requirements, problem statement length (deciles of words).
TITLE_FORMS = [('`## Title: <title>`', 27), ('`# Title: <title>`', 26), ('`# <title>` (a heading that is the title itself)', 18),
               ('`## Title` on its own line, then the title as a plain line', 10),
               ('`# Title` on its own line, then the title as a plain line', 10), ('`**Title:** <title>`', 5),
               ('`## <title>` (a heading that is the title itself)', 2)]
SECTION_SETS = [((), 10), (('Description',), 44), (('Description', 'Expected behavior', 'Actual behavior'), 20),
                (('Description', 'Expected behavior', 'Actual behavior', 'Steps to reproduce'), 8),
                (('Description', 'Expected behavior'), 4), (('Description', 'Expected behavior', 'Impact'), 2),
                (('Description', 'Expected behavior', 'Steps to reproduce'), 1),
                (('Description', 'Expected behavior', 'Additional context'), 1), (('Expected behavior', 'Actual behavior'), 2),
                (('Description', 'Expected behavior', 'Actual behavior', 'Steps to reproduce', 'Impact'), 2),
                (('Description', 'Additional context'), 1), (('Description', 'Impact'), 1)]
HEADING_LEVELS = [('##', 64), ('###', 22), ('####', 5)]
# Statement words by number of sections (0..4+) at quantiles 0, .1, .3, .5, .7, .9, 1 (Pro V2, ends extrapolated).
WORDS_BY_SECTIONS = {0: [80, 99, 142, 162, 183, 254, 320], 1: [35, 48, 73, 93, 121, 183, 240],
                     2: [70, 89, 121, 148, 166, 249, 300], 3: [90, 112, 146, 165, 199, 255, 320],
                     4: [110, 137, 173, 201, 246, 303, 380]}
WORD_QUANTILES = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1]
# Pro V2 by source lines changed: (upper bound, requirement-count range around the bin's median, share without new
# interfaces). Requirement count grows with patch size (median 6 -> 12); statement length does not.
SIZE_PLANS = [(80, (3, 8), 0.65), (160, (4, 10), 0.5), (320, (6, 14), 0.42), (10 ** 9, (8, 17), 0.31)]


def pick(rng, options):
    return rng.choices([o for o, _ in options], weights=[w for _, w in options])[0]


def format_plan(cid, src_lines=100):
    """A per-task format, drawn (seeded by the task id) from Pro V2's measured mix -> (plan dict, prompt text)."""
    rng = random.Random(f'sbp-format-{cid}')
    _, (rlo, rhi), no_iface = next(x for x in SIZE_PLANS if src_lines < x[0])
    plan = {'title': pick(rng, TITLE_FORMS), 'sections': list(pick(rng, SECTION_SETS)),
            'level': pick(rng, HEADING_LEVELS), 'title_case': rng.random() < 0.55,
            'modal': 'should' if rng.random() < 0.2 else 'must',
            'words': 0,
            'requirements': rng.randint(rlo, rhi), 'no_iface_share': no_iface}
    pts, u = WORDS_BY_SECTIONS[min(len(plan['sections']), 4)], rng.random()
    k = next(j for j in range(len(WORD_QUANTILES) - 1) if u <= WORD_QUANTILES[j + 1])
    plan['words'] = round(pts[k] + (pts[k + 1] - pts[k]) * (u - WORD_QUANTILES[k]) / (WORD_QUANTILES[k + 1] - WORD_QUANTILES[k]))
    secs = [(x.title() if plan['title_case'] else x) for x in plan['sections']]
    lines = [f"- First line of the problem statement: {plan['title']}."]
    if secs:
        cur, act = ('Current Behavior', 'Actual Behavior') if plan['title_case'] else ('Current behavior', 'Actual behavior')
        notes = []
        if 'Actual behavior' in plan['sections']:
            notes.append(f'use "{cur}" instead of "{act}" if the change is not a bug fix')
        if 'Steps to reproduce' in plan['sections']:
            notes.append('leave out the steps to reproduce if they cannot be meaningful')
        lines.append(f"- Then these sections, in this order, each under a `{plan['level']} ` heading: "
                     + ', '.join(f'"{x}"' for x in secs) + '.' + (' Exception: ' + '; '.join(notes) + '.' if notes else ''))
    else:
        lines.append('- Then no section headings: the description follows the title as plain paragraphs (a short '
                     'list is fine).')
    lines.append(f"- Problem statement length: about {plan['words']} words.")
    lines.append(f"- About {plan['requirements']} requirement bullets: merge closely related checks rather than listing "
                 "every assertion separately.")
    lines.append(f'- Phrase most requirement bullets with "{plan["modal"]}".')
    lines.append(f"- Interfaces: list only NEW symbols that the tests or other modules call directly. For a change of this "
                 f"size about {round(100 * no_iface)}% of the benchmark's tasks list none (\"No new interfaces are "
                 "introduced\"): an empty list is normal.")
    return plan, '\n'.join(lines)


# Pro V2's prompt ends with this block. Dropped by default (user, 12-03); pilot2 A/B-tests it: pilot1 agents hunted
# for the upstream solution (filesystem, network, git objects) in most traces.
CONSTRAINTS = ('\nConstraints:\n\n* Do not reference, look up, or copy existing solutions, external PRs, or online '
               'workarounds. The implementation must be entirely your own independent work.\n')


def render_instruction(t, constraints=False):
    reqs = '\n\n'.join('- ' + r.strip().lstrip('-').strip() for r in t['requirements'] if r.strip())
    if t.get('interfaces'):
        items = []
        for i in t['interfaces']:
            items.append('\n'.join([f"- Path: `{i.get('path', '')}`", f"- Name: `{i.get('name', '')}`",
                                    f"- Type: {i.get('type', '')}", f"- Input: `{i.get('input', '') or 'NA'}`",
                                    f"- Output: `{i.get('output', '') or 'NA'}`",
                                    f"- Description: {i.get('description', '')}"]))
        iface = '\n\n'.join(items)
    else:
        iface = 'No new interfaces are introduced.'
    return (f"{OPENING}\n\n<pr_description>\n{t['problem_statement'].strip()}\n\n## Requirements\n{reqs}\n\n"
            f"## New Interfaces\n{iface}\n</pr_description>\n" + (CONSTRAINTS if constraints else ''))


LEAK = re.compile(r'(github\.com/[^/\s]+/[^/\s]+/(pull|issues|commit)s?/|#\d{2,}\b|\bpull request\b|\bthis PR\b|\bcommit [0-9a-f]{7,}|\b[0-9a-f]{40}\b)', re.I)


def check_task(t, c):
    """Cheap automatic checks on an authored task -> list of problems."""
    probs = []
    if not t.get('problem_statement') or len(t['problem_statement'].split()) < 30:
        probs.append('statement too short')
    if not t.get('requirements'):
        probs.append('no requirements')
    text = t.get('problem_statement', '') + '\n'.join(t.get('requirements', []))
    if LEAK.search(text):
        probs.append(f'reference to PR/issue/commit: {LEAK.search(text).group(0)}')
    test_files = {m.split('/')[-1] for m in re.findall(r'^diff --git a/(\S+)', c.get('_diff', ''), re.M) if TEST.search(m)}
    for tf in test_files:
        if tf and len(tf) > 6 and tf in text:
            probs.append(f'mentions test file {tf}')
    if '```' in text and text.count('\n') > 0:
        code = re.findall(r'```.*?```', text, re.S)
        if sum(len(x) for x in code) > 600:
            probs.append('long code blocks')
    return probs


def parse_json(text):
    text = (text or '').strip()
    m = re.search(r'```(?:json)?\s*(\{.*\})\s*```', text, re.S)
    if m:
        text = m.group(1)
    return json.loads(text[text.find('{'):text.rfind('}') + 1])


async def cmd_write_async(a):
    from task_synthesis.pipeline.llm import Endpoint, wait_healthy
    rd = ROOT / 'rounds' / a.round
    (rd / 'authored').mkdir(exist_ok=True)
    style = STYLE.read_text()
    cands = [json.loads(x) for x in (rd / 'final.jsonl').read_text().splitlines()]
    # --serving a,b splits the PRs round-robin over several servers, each with --concurrency in flight
    names = [x for x in a.serving.split(',') if x]
    for name in names:
        await wait_healthy(name)
    eps = [Endpoint(name, max_in_flight=a.concurrency) for name in names]
    sems = [asyncio.Semaphore(a.concurrency) for _ in names]
    stats = collections.Counter()
    t0 = time.time()

    async def one(k, c):
        ep, sem = eps[k % len(eps)], sems[k % len(eps)]
        dst = rd / 'authored' / f"{c['id']}.json"
        dpath = rd / 'diffs' / f"{c['id']}.diff"
        if dst.exists() or not dpath.exists():
            return
        diff = dpath.read_text()
        pr = c['pr']
        fmt, fmt_text = format_plan(c['id'], c.get('src_lines', 100))
        issues = '\n\n'.join(f"{i['title']}\n{(i.get('body') or '')[:4000]}"
                             for i in ((pr.get('closingIssuesReferences') or {}).get('nodes') or [])) or '(none)'
        repo_meta = json.loads((ROOT / 'mining' / 'repos.json').read_text())
        desc = next((r['description'] for r in repo_meta if r['repo'] == c['repo']), '')
        prompt = AUTHOR_PROMPT.format(repo=c['repo'], language=c['language'], description=desc[:300],
                                      title=pr['title'], body=(pr.get('body') or '(empty)')[:6000], issues=issues,
                                      diff=clip_diff(diff), style=style, format=fmt_text)
        async with sem:
            for attempt in range(3):
                try:
                    content, reasoning, usage = await ep.chat([{'role': 'user', 'content': prompt}], max_tokens=48000,
                                                              affinity=c['id'])
                    t = parse_json(content)
                    break
                except Exception as e:   # one bad reply or request must not stop the round
                    print(f"{c['id']}: attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                finally:
                    ep.release(c['id'])
            else:
                stats['failed'] += 1
                return
        t['_problems'] = check_task(t, {**c, '_diff': diff}) if t.get('decision') == 'accept' else []
        rec = {'id': c['id'], 'candidate': {k: v for k, v in c.items() if k != 'pr'},
               'pr': {k: pr.get(k) for k in ('number', 'title', 'mergedAt', 'additions', 'deletions', 'changedFiles')},
               'author': t, 'usage': usage, 'format': fmt}
        await asyncio.to_thread(dst.write_text, json.dumps(rec, indent=1))
        stats[t.get('decision', '?')] += 1
        n = sum(stats.values())
        if n % 20 == 0:
            print(f'authored {n}: {dict(stats)} ({time.time() - t0:.0f}s)', flush=True)

    await asyncio.gather(*(one(k, c) for k, c in enumerate(cands)))
    print(f'write done: {dict(stats)} in {time.time() - t0:.0f}s', flush=True)


DOCKERFILE = """FROM {env_ref}
WORKDIR /app
COPY prepare.sh /tmp/sbp-prepare.sh
RUN bash /tmp/sbp-prepare.sh {parent} {language}
"""
# The repository at the pull request's parent commit, on the repo's shared environment. That environment was built at a
# LATER commit, so anything it compiled, generated or cached can hold the solution: pilot1 agents disassembled it from
# the Go build cache, and an ignored generated test in /app held the solution's identifiers (a plain grep -r finds it).
PREPARE_SH = r"""#!/bin/bash
set -e
parent=$1; lang=$2; locks=/tmp/sbp-locks
# a base image whose ENV sets the proxy variables to "" (prettier's) cuts this build step off the network: take the
# build's proxy back from harbor_ns's other proxy setting (this step only; the image ENV is unchanged)
if [ -z "${https_proxy:-}" ] && [ -n "${UPCC_FLAGS:-}" ]; then
  px=${UPCC_FLAGS#-http-proxy=}
  export http_proxy=$px https_proxy=$px HTTP_PROXY=$px HTTPS_PROXY=$px YARN_HTTP_PROXY=$px YARN_HTTPS_PROXY=$px
fi
cd /app; mkdir -p $locks
for f in package-lock.json yarn.lock pnpm-lock.yaml go.sum; do [ -f "$f" ] && cp "$f" $locks/ || true; done
git fetch -q --depth 1 origin "$parent"
git checkout -q -f FETCH_HEAD
git clean -fdq -e node_modules -e .venv -e venv -e .tox -e .yarn -e .pnpm-store -e .cache || true

# caches of the later commit's code: Go build cache, the repo's own modules in the module cache (case-encoded paths),
# VCS clones, /tmp (node compile cache, jest), the npm cache
if [ "$lang" = go ] && command -v go >/dev/null; then
  mods=$(find . -name go.mod -not -path '*/vendor/*' -not -path '*/node_modules/*' -exec awk '$1=="module"{print $2; exit}' {} \;)
  c=$(go env GOCACHE); case "$c" in /*) rm -rf "$c";; esac
  m=$(go env GOMODCACHE)
  case "$m" in /*)
    rm -rf "$m/cache/vcs"
    for mp in $mods; do
      e=$(printf %s "$mp" | sed -E 's/([A-Z])/!\L\1/g')
      rm -rf "$m/cache/download/$e" "$m/$e@"*
    done;;
  esac
  # the repo's own binaries installed at the later commit (go version -m names the module): removed here, rebuilt
  # from this commit after the history strip
  for f in /root/bin/* /root/go/bin/* /go/bin/* "$(go env GOPATH 2>/dev/null)"/bin/* /usr/local/bin/*; do
    [ -f "$f" ] && [ -x "$f" ] || continue
    info=$(go version -m "$f" 2>/dev/null) || continue
    pkg=$(printf '%s\n' "$info" | awk '$1=="path"{print $2; exit}')
    for mp in $mods; do
      case "$pkg/" in "$mp"/*) printf '%s %s\n' "$f" "$pkg" >> /tmp/sbp-bins; rm -f "$f"; break;; esac
    done
  done
fi
rm -rf /root/.cache/go-build "$HOME/.cache/go-build" 2>/dev/null || true
# Python: unpacked wheels of the repo's OWN packages in the uv cache (a PyPI release newer than the commit; the venv
# uses the editable install) and the pip download cache
if [ "$lang" = python ]; then
  rm -rf /root/.cache/pip "$HOME/.cache/pip" 2>/dev/null || true
  for p in $(ls -d /app/*/__init__.py /app/src/*/__init__.py 2>/dev/null | sed -E 's#^/app/(src/)?##; s#/__init__\.py$##' \
             | grep -vxE 'tests?|docs?|examples?|scripts?|benchmarks?' | sort -u); do
    for a in /root/.cache/uv/archive-v*/*/"$p" "$HOME"/.cache/uv/archive-v*/*/"$p"; do
      if [ -d "$a" ]; then rm -rf "$(dirname "$a")"; fi
    done
  done
fi
find /tmp /var/tmp -mindepth 1 -maxdepth 1 ! -name sbp-locks ! -name sbp-prepare.sh ! -name sbp-bins -exec rm -rf {} + 2>/dev/null || true
rm -rf /root/.npm/_cacache "$HOME/.npm/_cacache" 2>/dev/null || true
# build-system and tool caches holding outputs of the later commit: Bazel outputs (fetched externals stay), Nx/turbo
# computation caches, compiler caches, formatter/linter caches
for h in /root "$HOME"; do
  find "$h/.cache/bazel" -type d -name bazel-out -prune -exec rm -rf {} + 2>/dev/null || true
  rm -rf "$h"/.nx/*/cache "$h/.cache/turbo" "$h/.cache/nx" "$h/.ccache" "$h/.cache/ccache" "$h/.cache/sccache" \
         "$h/.cache/black" "$h/.cache/ruff" "$h/.cache/mypy" "$h/.cache/pylint" 2>/dev/null || true
done

# dependencies at this commit, best effort (the build has network; the agent does not)
case "$lang" in
  go) if [ -f go.mod ]; then go mod download || true; fi;;
  js|ts)
    if [ -f pnpm-lock.yaml ] && ! cmp -s pnpm-lock.yaml $locks/pnpm-lock.yaml; then pnpm install --frozen-lockfile || pnpm install || true
    elif [ -f yarn.lock ] && ! cmp -s yarn.lock $locks/yarn.lock; then yarn install --frozen-lockfile || yarn install || true
    elif [ -f package-lock.json ] && ! cmp -s package-lock.json $locks/package-lock.json; then npm ci || npm install || true
    fi;;
esac
git checkout -q -- . 2>/dev/null || true   # refreshes may rewrite tracked files (go mod download adds go.sum lines)

# every ignored file goes but dependency dirs, egg-info, native extensions and version files (an ignored directory is
# listed whole: inside it only the kept kinds stay)
KEEP_DIR='(^|/)(node_modules|\.venv|venv|\.tox|\.nox|\.yarn|\.pnpm-store|\.cache|\.eggs|[^/]*\.egg-info|\.env[^/]*)(/|$)'
KEEP_FILE='\.(so|pyd|dylib|node)$|(^|/)_?version\.py$'
git ls-files -o -i --exclude-standard --directory 2>/dev/null | grep -vE "$KEEP_DIR" | while read -r p; do
  case "$p" in
    */) find "$p" -type f 2>/dev/null | grep -vE "$KEEP_DIR|$KEEP_FILE" | xargs -r -d '\n' rm -f --
        find "$p" -depth -type d -empty -delete 2>/dev/null || true;;
    *) printf '%s\n' "$p" | grep -qE "$KEEP_FILE" || rm -f -- "$p";;
  esac
done
find . \( -path '*/node_modules/.cache' -o -path '*/node_modules/.vite' \) -prune -exec rm -rf {} + 2>/dev/null || true
# egg-info stays for editable installs, but its SOURCES.txt lists the later commit's files (unused at runtime)
find . -path '*/node_modules' -prune -o -path '*.egg-info/SOURCES.txt' -type f -exec sh -c ': > "$1"' _ {} \; 2>/dev/null || true

# a single commit of the parent's tree: no later commit (the solution) reachable; the build log gets both trees'
# listings hashed (submodule gitlinks excluded: never fetched) for `author check`
pt=$(git ls-tree -r HEAD | grep -v '^160000' | sha256sum | cut -c1-16)
git ls-files -z > $locks/tracked
rm -rf .git; git init -q; git add -A
git add -f --pathspec-from-file=$locks/tracked --pathspec-file-nul
git -c user.name=dev -c user.email=dev@localhost commit -q -m "Initial commit"
rm -rf $locks
echo "SBPTREE parent=$pt app=$(git ls-tree -r HEAD | grep -v '^160000' | sha256sum | cut -c1-16)"

# re-warm the Go build cache at this commit (export data only: nothing is written to /app)
if [ "$lang" = go ] && [ -f go.mod ] && command -v go >/dev/null; then
  timeout 1200 go list -export -deps -test ./... >/dev/null 2>&1 || true
  if [ -f /tmp/sbp-bins ]; then
    while read -r f pkg; do timeout 600 go build -o "$f" "$pkg" >/dev/null 2>&1 || true; done < /tmp/sbp-bins
  fi
fi
find /tmp /var/tmp -mindepth 1 -maxdepth 1 -exec rm -rf {} + 2>/dev/null || true
"""
TEST_SH = """#!/bin/bash
# SWE-bench-Pro-like synthetic tasks ship no verifier (SFT on the traces): record the agent's change; reward is 0.
mkdir -p /logs/verifier
cd /app && git add -A >/dev/null 2>&1 && git diff --cached --stat > /logs/verifier/diffstat.txt 2>&1
git -C /app diff --cached > /logs/verifier/model.patch 2>/dev/null
echo 0 > /logs/verifier/reward.txt
"""


def cmd_package(a):
    rd = ROOT / 'rounds' / a.round
    out = rd / 'tasks'
    out.mkdir(exist_ok=True)
    n = 0
    for f in sorted((rd / 'authored').glob('*.json')):
        rec = json.loads(f.read_text())
        t, c = rec['author'], rec['candidate']
        if c['repo'] in LEAKY_ENV_REPOS:
            continue
        if t.get('decision') != 'accept' or check_task(t, {**c, '_diff': (rd / 'diffs' / f"{rec['id']}.diff").read_text()}):
            continue
        d = out / rec['id']
        (d / 'environment').mkdir(parents=True, exist_ok=True)
        (d / 'tests').mkdir(exist_ok=True)
        (d / 'solution').mkdir(exist_ok=True)
        (d / 'instruction.md').write_text(render_instruction(t, constraints=a.constraints))
        (d / 'environment' / 'Dockerfile').write_text(DOCKERFILE.format(env_ref=c['env_ref'], parent=c['parent'],
                                                                         language=c['language']))
        (d / 'environment' / 'prepare.sh').write_text(PREPARE_SH)
        (d / 'tests' / 'test.sh').write_text(TEST_SH)
        (d / 'tests' / 'test.sh').chmod(0o755)
        diff = (rd / 'diffs' / f"{rec['id']}.diff").read_text()
        (d / 'solution' / 'reference.patch').write_text(diff)
        title = re.sub(r'^#+\s*(Title:)?\s*', '', t['problem_statement'].strip().splitlines()[0]).strip()[:120]
        (d / 'task.toml').write_text(f'''schema_version = "1.0"

[metadata]
author_name = "swebenchpro-synth"
category = {json.dumps(t.get('task_kind', ''))}
tags = [{json.dumps(c['language'])}, {json.dumps(t.get('framing', ''))}]
title = {json.dumps(title)}
repo = {json.dumps(c['repo'])}
base_commit = {json.dumps(c['parent'])}
source_pr = {c['number']}

[verifier]
timeout_sec = 120.0

[agent]
timeout_sec = 7200.0

[environment]
network_mode = "no-network"
build_timeout_sec = 3600
cpus = 2
memory_mb = 8192
storage_mb = 20480
gpus = 0
''')
        (d / 'sbp.json').write_text(json.dumps({k: rec[k] for k in ('id', 'candidate', 'pr', 'usage')} |
                                               {'author': {k: v for k, v in t.items()
                                                           if k not in ('problem_statement', 'requirements', 'interfaces')}},
                                               indent=1))
        n += 1
    print(f'packaged {n} tasks -> {out}')


IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]{9,}')


def leak_scan(rootfs, patch_text, max_files=60):
    """Does the built image hold the solution anywhere? Tokens: identifiers (>= 10 chars) that the reference patch adds
    and that occur nowhere in the parent tree (the files committed in /app). Every file of the rootfs (ignored build
    outputs in /app, caches, site-packages, the Go build cache, ...) is grepped for them. pilot1: agents found the
    solution compiled into the env's Go build cache (built at a later commit) and disassembled it.
    -> {'tokens': n, 'files': [[path, distinct tokens matched, sample]]}; a dependency that merely defines a symbol
    the PR starts to use matches one token, a copy of the solution many."""
    import os
    rootfs = Path(rootfs)
    plus, other = set(), set()
    for line in patch_text.splitlines():
        if line.startswith(('+++', '---', 'diff --git', '@@')):
            continue
        toks = set(IDENT.findall(line))
        (plus if line.startswith('+') else other).update(toks)
    cand = plus - other
    app = rootfs / 'app'
    ls = subprocess.run(['git', '-c', f'safe.directory={app}', '-C', str(app), 'ls-files', '-z'], capture_output=True)
    tracked = [r for r in ls.stdout.decode(errors='replace').split('\0') if r]
    for rel in tracked:
        p = app / rel
        if not cand:
            break
        cand -= set(IDENT.findall(rel))   # file and directory names of the old tree count as present
        try:
            if rel and p.is_file() and not p.is_symlink() and p.stat().st_size < 20_000_000:
                cand -= set(IDENT.findall(p.read_bytes().decode('utf-8', 'replace')))
        except OSError:
            pass
    if not cand:
        return {'tokens': 0, 'files': [], 'tracked': len(tracked)}
    tok_file = rootfs.parent / 'sbp-leak-tokens.txt'
    tok_file.write_text('\n'.join(sorted(cand)) + '\n')
    # one streaming pass: every (file, token) pair, deduplicated as it goes (no file is read twice)
    g = subprocess.run(f"grep -rHoFaw -f {shlex.quote(str(tok_file))} {shlex.quote(str(rootfs))} | awk '!s[$0]++'",
                       shell=True, capture_output=True, timeout=3600)
    tok_file.unlink()
    by_file = collections.defaultdict(set)
    n = len(str(rootfs))
    for line in g.stdout.decode(errors='replace').splitlines():
        path, _, tok = line.rpartition(':')
        if tok in cand:
            by_file[path[n:]].add(tok)
    # a token found in any dependency or system source is a symbol the PR starts using (external); a file is suspect
    # when it matches a token found nowhere but in caches, compiled artifacts or /app leftovers
    external = {t for path, hit in by_file.items() if EXTERNAL_SRC.search(path) for t in hit}
    suspect = sorted(([path, sorted(hit - external)[:5]] for path, hit in by_file.items() if hit - external),
                     key=lambda x: -len(x[1]))
    return {'tokens': len(cand), 'hit_files': len(by_file), 'external_tokens': len(external),
            'suspect': suspect[:max_files], 'tracked': len(tracked), 'ls_err': ls.stderr.decode(errors='replace')[-300:]}


EXTERNAL_SRC = re.compile(r'^/usr/|^/go/pkg/mod/(?!cache/vcs/)|^/root/go/pkg/mod/(?!cache/vcs/)|/(site-packages|dist-packages|'
                          r'node_modules)/|^/opt/(?!venv/bin)|^/root/\.(rustup|cargo)/|^/usr/local/')


def cmd_check(a):
    """Build a SAMPLE of the round's task environments (a.sample per language; harbor_ns, local store) and check that
    /app holds exactly the PR parent's tree in a single commit (no later commit, i.e. no solution, reachable)
    -> <round>/checks.jsonl. Each task image (3-6 GB as a local rootfs) is deleted right after its check, and the
    local bases at the end: a full round would not fit on a node's /tmp. Trace workers build every task anyway."""
    import concurrent.futures as cf
    import os
    rd = ROOT / 'rounds' / a.round
    cpath = rd / (a.checks or 'checks.jsonl')
    done = {json.loads(x)['id'] for x in cpath.read_text().splitlines()} if cpath.exists() else set()
    rng = random.Random(f'check-{a.round}')
    only = set(a.ids.split(',')) if a.ids else None
    by_lang = collections.defaultdict(list)
    for d in sorted((rd / 'tasks').iterdir()):
        by_lang[json.loads((d / 'sbp.json').read_text())['candidate']['language']].append(d)
    tasks = []
    for lang, ds in sorted(by_lang.items()):
        rng.shuffle(ds)
        tasks += [d for d in (ds if only else ds[:a.sample]) if d.name not in done and (not only or d.name in only)]
    local = Path(os.environ.get('HARBOR_NS_LOCAL') or f"/tmp/{os.environ.get('USER', 'user')}/harbor_ns")
    env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[2]), 'HARBOR_NS_LOCAL': str(local)}
    probe = ('cd /app; echo "SBPCHECK commits=$(git rev-list --all | wc -l) tree=$(git rev-parse HEAD^{tree})"; '
             'git ls-tree -r HEAD | sed "s/^/SBPTREE /"')

    def same_files(repo, sha, out, diff_out):
        """Tree hashes differ only by submodules (gitlinks, mode 160000, never fetched)? Compare blob lists; the
        differing paths go to diff_out."""
        t = gh_json(['api', f'repos/{repo}/git/trees/{sha}?recursive=1'])
        if t.get('truncated'):
            return False
        want = {(x['mode'], x['sha'], x['path']) for x in t['tree'] if x['type'] == 'blob'}
        got = set()
        for line in out.splitlines():
            if line.startswith('SBPTREE '):
                meta, path = line[8:].split('\t', 1)
                mode, typ, obj = meta.split()
                if typ == 'blob':
                    got.add((mode, obj, path))
        diff_out += sorted({('-' if x in want else '+') + x[2] for x in want ^ got})[:12]
        return want == got

    def rm_tree(path):
        subprocess.run(['chmod', '-R', 'u+w', str(path)], capture_output=True)
        subprocess.run(['rm', '-rf', str(path)], capture_output=True)

    def one(d):
        meta = json.loads((d / 'sbp.json').read_text())['candidate']
        t0 = time.time()
        b = subprocess.run([sys.executable, '-m', 'harbor_ns.cli', 'build', str(d / 'environment')], capture_output=True,
                           text=True, timeout=3600, env=env)
        key = None
        for line in b.stdout.splitlines()[::-1]:
            if line.startswith('{') and '"key"' in line:
                key = json.loads(line)['key']
                break
        m, leaks, tree_diff, local_tree = None, None, [], None
        if key:
            p = subprocess.run([sys.executable, '-m', 'harbor_ns.cli', 'shell', str(d / 'environment'), '--', 'bash',
                                '-lc', probe], capture_output=True, text=True, timeout=1800, env=env)
            m = re.search(r'SBPCHECK commits=(\d+) tree=([0-9a-f]+)', p.stdout)
            blog = local / 'images' / key / 'build.log'
            local_tree = re.search(r'SBPTREE parent=(\w+) app=(\w+)', blog.read_text(errors='replace')) \
                if blog.exists() else None
            try:
                leaks = leak_scan(local / 'images' / key / 'rootfs', (d / 'solution' / 'reference.patch').read_text())
            except Exception as e:  # noqa: BLE001
                leaks = {'error': repr(e)[:300]}
            rm_tree(local / 'images' / key)
        if local_tree:
            tree_ok = bool(m) and local_tree.group(1) == local_tree.group(2)
        else:
            try:
                want = gh_json(['api', f"repos/{meta['repo']}/commits/{meta['parent']}", '--jq',
                                '{t: .commit.tree.sha}'])['t']
                tree_ok = bool(m and m.group(2) == want)
                if m and not tree_ok:
                    tree_ok = same_files(meta['repo'], meta['parent'], p.stdout, tree_diff)
            except Exception as e:  # noqa: BLE001  (GitHub secondary rate limits: keep the build and leak results)
                tree_ok = None
                leaks = {**(leaks or {}), 'tree_error': repr(e)[:200]}
        rec = {'id': d.name, 'language': meta['language'], 'built': bool(key), 'seconds': round(time.time() - t0),
               'commits': int(m.group(1)) if m else None, 'tree': m.group(2) if m else None, 'tree_ok': tree_ok,
               'error': '' if m else (b.stdout + b.stderr)[-1500:], 'leaks': leaks, 'tree_diff': tree_diff}
        rec['ok'] = rec['built'] and rec['commits'] == 1 and rec['tree_ok']
        return rec

    with cf.ThreadPoolExecutor(a.concurrency) as ex, open(cpath, 'a') as f:
        for rec in ex.map(one, tasks):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            lk = rec.get('leaks') or {}
            print(f"{rec['id']}: ok={rec['ok']} ({rec['seconds']}s) leak tokens={lk.get('tokens')} suspect:"
                  f" {[f[0] for f in lk.get('suspect', [])][:6]}"
                  f"{' ' + rec['error'][-300:] if not rec['ok'] else ''}", flush=True)
    rm_tree(local / 'bases')
    recs = [json.loads(x) for x in cpath.read_text().splitlines()]
    print(f"check: {sum(r['ok'] is True for r in recs)}/{len(recs)} ok, {sum(r['ok'] is None for r in recs)} unverified tree")


PRIVATE = ('solution', 'sbp.json')   # never shipped to the trace agent's campaign bundle


def cmd_bundle(a):
    """Campaign inputs for traces: <out>/tasks.txt and <out>/tasks.tar (tasks/<id>/... without PRIVATE), from the
    rounds' packaged tasks minus those that failed the (sampled) environment check (a.only: optional id file)."""
    import io
    import tarfile
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(Path(a.only).read_text().split()) if a.only else None
    ids, dirs = [], []
    for rnd in a.round.split(','):
        rd = ROOT / 'rounds' / rnd
        cpath = rd / 'checks.jsonl'
        failed = {json.loads(x)['id'] for x in (cpath.read_text().splitlines() if cpath.exists() else [])
                  if json.loads(x)['ok'] is False}   # None = tree not verified (GitHub rate limit)   # the check covers a sample: unchecked tasks are kept
        for d in sorted((rd / 'tasks').iterdir()):
            if d.name not in failed and (only is None or d.name in only) and d.name not in ids:
                ids.append(d.name)
                dirs.append(d)
    # a.ab_constraints: every task twice, <id> as packaged and <id>__c ending with Pro's Constraints block (pilot2 A/B)
    variants = ['', '__c'] if a.ab_constraints else ['']
    with tarfile.open(out / 'tasks.tar', 'w') as tf:
        for d in dirs:
            for v in variants:
                for f in sorted(d.rglob('*')):
                    rel = f.relative_to(d)
                    if rel.parts[0] in PRIVATE or not f.is_file():
                        continue
                    if v and str(rel) == 'instruction.md':
                        data = f.read_bytes() + CONSTRAINTS.encode()
                        ti = tarfile.TarInfo(f'tasks/{d.name}{v}/{rel}')
                        ti.size, ti.mode, ti.mtime = len(data), 0o644, int(f.stat().st_mtime)
                        tf.addfile(ti, io.BytesIO(data))
                    else:
                        tf.add(f, arcname=f'tasks/{d.name}{v}/{rel}')
    ids = [i + v for i in ids for v in variants]
    (out / 'tasks.txt').write_text(''.join(i + '\n' for i in ids))
    print(f'{len(ids)} tasks -> {out}/tasks.txt, tasks.tar')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['select', 'diffs', 'trim', 'write', 'package', 'check', 'bundle'])
    p.add_argument('--out', help='bundle: output directory')
    p.add_argument('--only', help='bundle: file of task ids to include')
    p.add_argument('--round', required=True)
    p.add_argument('--target', type=int, default=150)
    p.add_argument('--per-repo', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--fix-keep', type=float, default=0.6, help='select: keep this share of PRs titled fix/bug')
    p.add_argument('--oversample', type=int, default=3, help='select: candidates per final task (sizes are exact only after diffs)')
    p.add_argument('--serving', default='sbp-analysis')   # ds 12-03 ~21:30 UTC: -b to be released; <=150 on sbp-analysis
    p.add_argument('--concurrency', type=int, default=150, help='write: in flight per server')
    p.add_argument('--sample', type=int, default=3, help='check: tasks per language')
    p.add_argument('--ab-constraints', action='store_true', help='bundle: also <id>__c with the Constraints block')
    # pilot2 A/B (12-03, 40 paired tasks): the block cut solution-hunting commands ~85% at equal tokens per trace
    p.add_argument('--constraints', action=argparse.BooleanOptionalAction, default=True,
                   help="package: end instructions with Pro's Constraints block (default on; --no-constraints drops it)")
    p.add_argument('--ids', help='check: comma list of task ids (instead of the sample)')
    p.add_argument('--checks', help='check: results file name in the round dir (default checks.jsonl)')
    a = p.parse_args()
    if a.cmd == 'select':
        cmd_select(a)
    elif a.cmd == 'diffs':
        cmd_diffs(a)
    elif a.cmd == 'trim':
        cmd_trim(a)
    elif a.cmd == 'write':
        asyncio.run(cmd_write_async(a))
    elif a.cmd == 'bundle':
        cmd_bundle(a)
    elif a.cmd == 'check':
        cmd_check(a)
    else:
        cmd_package(a)


if __name__ == '__main__':
    main()
