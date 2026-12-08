"""Stage A of the SWE-bench Science pipeline: mine REAL scientific bug fixes from merged pull requests.

User 2026-12-03: prefer real upstream bugs, but only ones that fit the spirit of the benchmark's tasks (silent wrong or
inconsistent scientific results in a library's own code; see the test-set profile in annotate/v1). Planted bugs fill
gaps later. Steps, each resumable and writing under ROOT/mine/:

  pool      repos.csv: scientific-domain libraries (supply/repos_cls.jsonl), a licence (permissive, copyleft or
            custom/non-commercial: academic non-commercial project), not a benchmark repo
  list      prs/<owner__name>.jsonl: merged PRs since --since (GraphQL: text, labels, files, linked issues)
  triage    triage.jsonl: cheap filters, then a no-thinking DeepSeek call on title/body/issue/files
  classify  classify.jsonl: thinking DeepSeek call with the diff (REST patches) -> fit, contract, symptom, fixture
  report    counts by stage, fit and contract

  python -m task_synthesis.swesci.mine pool
  python -m task_synthesis.swesci.mine list --since 2022-01-01 [--workers 4]
  python -m task_synthesis.swesci.mine triage --gen sbp-analysis-b,sbp-analysis [--workers 96]
  python -m task_synthesis.swesci.mine classify --gen sbp-analysis-b,sbp-analysis [--workers 64]
  python -m task_synthesis.swesci.mine report
"""
import argparse
import concurrent.futures as cf
import csv
import json
import random
import re
import sys
import threading
from collections import Counter

from .common import LLM, ROOT, bench_repos, gh

MINE = ROOT / 'mine'
PERMISSIVE = {'MIT', 'BSD-3-Clause', 'BSD-2-Clause', 'Apache-2.0', 'ISC', 'MPL-2.0', 'Unlicense', 'CC0-1.0', 'Zlib',
              'PSF-2.0', 'BSD-3-Clause-Clear', '0BSD', 'BSL-1.0', 'NCSA'}
# user 12-03: the project is academic and non-commercial, so copyleft and non-commercial/custom licences are in too
# ("Let's also pull the GPL and non commercial ones"); NOASSERTION = a licence GitHub cannot name (custom terms, often
# non-commercial). A repo with no licence at all ('') grants nothing and stays out.
COPYLEFT_OR_CUSTOM = {'GPL-2.0', 'GPL-3.0', 'LGPL-2.1', 'LGPL-3.0', 'AGPL-3.0', 'EUPL-1.1', 'EUPL-1.2', 'EPL-2.0',
                      'CC-BY-4.0', 'NOASSERTION'}
ALLOWED_LICENSES = PERMISSIVE | COPYLEFT_OR_CUSTOM
CODE_EXT = ('.py', '.pyx', '.pxd', '.c', '.cc', '.cpp', '.cxx', '.h', '.hpp', '.f', '.f90', '.f95', '.F90', '.jl', '.rs',
            '.m')
TESTISH = re.compile(r'(^|/)(tests?|testing|test_data|benchmarks?|docs?|examples?|tutorials?|notebooks?|\.github|ci|'
                     r'scripts|tools|devtools|asv_bench)(/|$)|(^|/)(test_[^/]*|[^/]*_test\.py|conftest\.py)$', re.I)
BOT = re.compile(r'\[bot\]$|^(dependabot|pre-commit-ci|renovate|github-actions|allcontributors|codecov)', re.I)
NOT_FIX_TITLE = re.compile(r'^\s*(\[?(chore|docs?|doc|ci|build|bump|release|style|refactor|tests?|typo|deps?|'
                           r'maint|mnt|pre-commit|lint|format|revert|backport|wip)\b|merge (branch|pull|remote)|'
                           r'update (copyright|changelog|readme|version)|\[pre-commit)', re.I)
MAX_SRC_LINES = 400

Q_PRS = """query($owner:String!, $name:String!, $cursor:String) {
  repository(owner:$owner, name:$name) {
    pullRequests(states: MERGED, first: 40, after: $cursor, orderBy:{field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title bodyText createdAt mergedAt additions deletions changedFiles
        author { login }
        labels(first: 10) { nodes { name } }
        baseRefOid mergeCommit { oid }
        closingIssuesReferences(first: 3) { nodes { number title bodyText } }
        files(first: 80) { nodes { path additions deletions } }
      }
    }
  }
}"""


def slug(repo):
    return repo.replace('/', '__')


# ------------------------------------------------------------------------------------------------------------ pool
def pool(a):
    excl = bench_repos()
    rows = [json.loads(x) for x in open(ROOT / 'supply' / 'repos_cls.jsonl')]
    out = [r for r in rows if r.get('keep') and r['license'] in ALLOWED_LICENSES and r['repo'].lower() not in excl]
    MINE.mkdir(parents=True, exist_ok=True)
    with open(MINE / 'repos.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['repo', 'stars', 'license', 'pushed', 'merged_prs', 'field', 'description'])
        w.writeheader()
        for r in out:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})
    print(f'{len(out)} repos (of {len(rows)} classified; licensed, scientific, not benchmark) -> {MINE / "repos.csv"}')


# ------------------------------------------------------------------------------------------------------------ list
def list_repo(repo, since):
    out = MINE / 'prs' / f'{slug(repo)}.jsonl'
    if out.exists() and (MINE / 'prs' / f'{slug(repo)}.done').exists():
        return 0
    owner, name = repo.split('/', 1)
    cursor, n, rows = None, 0, []
    while True:
        args = ['graphql', '-f', f'query={Q_PRS}', '-f', f'owner={owner}', '-f', f'name={name}']
        if cursor:
            args += ['-f', f'cursor={cursor}']
        d = gh(args)
        prs = ((((d or {}).get('data') or {}).get('repository') or {}).get('pullRequests')) if d else None
        if not prs:
            break
        stop = False
        for p in prs['nodes']:
            if not p:
                continue
            if p['createdAt'] < since:
                stop = True
                break
            rows.append({'repo': repo, 'number': p['number'], 'title': p['title'], 'body': (p['bodyText'] or '')[:4000],
                         'created': p['createdAt'], 'merged': p['mergedAt'], 'additions': p['additions'],
                         'deletions': p['deletions'], 'changed_files': p['changedFiles'],
                         'author': (p.get('author') or {}).get('login', ''),
                         'labels': [x['name'] for x in ((p.get('labels') or {}).get('nodes') or []) if x],
                         'base': p['baseRefOid'],
                         'merge_commit': (p.get('mergeCommit') or {}).get('oid'),
                         'issues': [{'number': i['number'], 'title': i['title'], 'body': (i['bodyText'] or '')[:3000]}
                                    for i in ((p.get('closingIssuesReferences') or {}).get('nodes') or []) if i],
                         'files': [{'f': f['path'], 'a': f['additions'], 'd': f['deletions']}
                                   for f in ((p.get('files') or {}).get('nodes') or []) if f]})
            n += 1
        if stop or not prs['pageInfo']['hasNextPage']:
            break
        cursor = prs['pageInfo']['endCursor']
    with open(out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    (MINE / 'prs' / f'{slug(repo)}.done').touch()
    return n


def list_prs(a):
    (MINE / 'prs').mkdir(parents=True, exist_ok=True)
    repos = [r['repo'] for r in csv.DictReader(open(MINE / 'repos.csv'))]
    tot = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(list_repo, r, a.since): r for r in repos}
        for fu in cf.as_completed(futs):
            try:
                n = fu.result()
            except Exception as e:  # noqa: BLE001
                print(f'[list] {futs[fu]}: ERROR {e!r}', flush=True)
                continue
            tot += n
            print(f'[list] {futs[fu]}: {n}', flush=True)
    print(f'{tot} PRs listed')


# ---------------------------------------------------------------------------------------------------------- triage
def src_files(pr):
    return [f for f in pr['files'] if f['f'].endswith(CODE_EXT) and not TESTISH.search(f['f'])]


def prefilter(pr):
    """-> reason string if the PR is dropped before any LLM call, else None."""
    if BOT.search(pr['author'] or ''):
        return 'bot'
    if NOT_FIX_TITLE.search(pr['title']):
        return 'title'
    src = src_files(pr)
    if not src:
        return 'no_source_change'
    lines = sum(f['a'] + f['d'] for f in src)
    if lines > MAX_SRC_LINES or pr['changed_files'] > 80:
        return 'too_large'
    return None


TRIAGE = """You screen merged pull requests of a scientific software library.

Repository: {repo}
PR #{number}: {title}
Labels: {labels}
Description:
{body}
{issues}
Changed files:
{files}

Question: is this PR mainly a FIX of incorrect behaviour in the library's own scientific, numerical or scientific-data
code, i.e. before the fix some computation, conversion, parser or workflow gave wrong, inconsistent, implausible or
missing results (or failed) for valid scientific input? Answer false for features, refactors, performance, typing,
docs, packaging/CI/build, dependency or API-compatibility updates, deprecations, plotting/GUI cosmetics and pure
error-message changes.
Return ONLY JSON: {{"sci_bug": true|false}}"""


def triage_prompt(pr):
    iss = ''.join(f'\nLinked issue #{i["number"]}: {i["title"]}\n{i["body"][:1200]}\n' for i in pr['issues'][:2])
    files = '\n'.join(f'  {f["f"]} (+{f["a"]}/-{f["d"]})' for f in pr['files'][:30])
    return TRIAGE.format(repo=pr['repo'], number=pr['number'], title=pr['title'], labels=', '.join(pr['labels']) or '-',
                         body=pr['body'][:1500] or '(empty)', issues=iss, files=files)


def triage(a):
    llm = LLM(a.gen)
    out_path = MINE / 'triage.jsonl'
    done = set()
    if out_path.exists():
        done = {(r['repo'], r['number']) for r in map(json.loads, open(out_path)) if 'error' not in r}
    prs = []
    for p in sorted((MINE / 'prs').glob('*.jsonl')):
        if not p.with_suffix('.done').exists():      # still being listed
            continue
        for line in open(p):
            pr = json.loads(line)
            if (pr['repo'], pr['number']) not in done:
                prs.append(pr)
    print(f'{len(prs)} PRs to triage', flush=True)
    lock = threading.Lock()
    stats = Counter()

    def one(pr):
        why = prefilter(pr)
        if why:
            return {'repo': pr['repo'], 'number': pr['number'], 'drop': why}
        lab, _ = llm.json(triage_prompt(pr))
        if 'error' in lab:
            return {'repo': pr['repo'], 'number': pr['number'], 'error': lab['error']}
        return {'repo': pr['repo'], 'number': pr['number'], 'sci_bug': bool(lab.get('sci_bug'))}

    with open(out_path, 'a') as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one, prs)):
            with lock:
                f.write(json.dumps(r) + '\n')
                stats[r.get('drop') or ('error' if 'error' in r else f'sci_bug={r["sci_bug"]}')] += 1
            if i % 2000 == 0:
                print(f'[triage] {i}/{len(prs)} {dict(stats)}', flush=True)
    print(f'[triage] done {dict(stats)}')


# ----------------------------------------------------------------------------------------------------- repo kinds
REPO_KIND = """Classify this open-source Python repository by what its core code does.

Repository: {repo}
Field (guessed): {field}
Description: {description}
README (start):
{readme}

Kinds:
- "core_science": the library itself computes science: models, simulations, estimators, statistics, numerical
  methods, signal/image analysis of scientific data, physics/chemistry/biology/geoscience/astronomy computations.
- "scientific_data_format": it reads, writes or converts scientific data formats or data models (e.g. crystallography,
  sequencing, GIS vector/raster I/O, medical imaging, atomistic datasets) with domain semantics.
- "ml_tooling": deep-learning training pipelines, model zoos, data loaders, annotation or dataset tooling, even if
  applied to a scientific domain.
- "infrastructure": language front-ends/compilers, workflow engines, cloud/API clients, dashboards, interactive
  maps or GUIs, plotting-only libraries, general utilities.
Return ONLY JSON: {{"kind": "...", "reason": "<= 15 words"}}"""


def repo_kinds(a):
    llm = LLM(a.gen)
    out_path = MINE / 'repo_science.jsonl'
    done = {r['repo'] for r in map(json.loads, open(out_path)) if 'error' not in r} if out_path.exists() else set()
    rows = [r for r in csv.DictReader(open(MINE / 'repos.csv')) if r['repo'] not in done]
    print(f'{len(rows)} repos to classify', flush=True)

    def one(r):
        from .select import README_NAMES, raw_file
        _, readme = raw_file(r['repo'], 'HEAD', README_NAMES)   # raw file: no REST quota
        readme = re.sub(r'<[^>]+>|!\[[^\]]*\]\([^)]*\)', '', readme)[:2500]
        lab, _ = llm.json(REPO_KIND.format(repo=r['repo'], field=r.get('field', ''), description=r.get('description', ''),
                                           readme=readme or '(none)'), thinking=True, effort='low', max_tokens=4000)
        return {'repo': r['repo'], **lab}

    with open(out_path, 'a') as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for fu in cf.as_completed([ex.submit(one, r) for r in rows]):
            r = fu.result()
            f.write(json.dumps(r) + '\n')
            f.flush()
    rows = [json.loads(x) for x in open(out_path)]
    print(Counter(r.get('kind', 'error') for r in rows))


# -------------------------------------------------------------------------------------------------------- classify
CLASSIFY = """You are selecting real bug fixes from scientific software to turn into training tasks.

{target}

Repository: {repo}
PR #{number}: {title}
Merged: {merged}
Description:
{body}
{issues}
Diff of library source (tests and docs omitted{trunc}):
{diff}

Changed test files: {tests}

Return ONLY JSON with keys:
"genuine_bug_fix": true if the PR fixes incorrect behaviour of existing library code,
"silent_wrong_result": true if, before the fix, the library produced a wrong/inconsistent result WITHOUT an error,
"symptom": one of ["silent_wrong_value", "inconsistent_across_equivalent_inputs", "non_finite_or_implausible",
  "incomplete_or_missing_output", "wrong_metadata_or_format", "crash_or_exception", "nondeterminism_or_instability"],
"contract": list (1-3) from ["representation_invariance", "units_and_conventions", "physical_invariant",
  "numerical_stability", "boundary_or_edge_regime", "file_format_or_data_model", "statistical_or_inference",
  "missing_algorithmic_capability"],
"science_knowledge": one of ["low", "medium", "high"]: domain knowledge needed to recognise the correct behaviour,
"offline_cpu_reproducible": true if a small offline CPU workflow (2 cores, 8 GB, no GPU, no network or cloud data,
  minutes) can show the bug,
"fixture": one of ["none", "synthetic", "small_real", "large_real"]: input data a reproduction needs,
"fix_scope": one of ["one_line", "few_lines", "function", "multi_function", "multi_file"],
"task_fit": one of ["strong", "plausible", "weak", "none"] for the target style above,
"symptom_sketch": "<= 35 words: what a researcher running a workflow would observe, in scientific terms, without
  naming the faulty code",
"reason": "<= 25 words"."""

TARGET = """Target: SWE-bench-Science-style tasks. A researcher runs a workflow on a real scientific library and gets a
result that is scientifically wrong, inconsistent or implausible; the engineer must find and repair the library code.
Good fits: equivalent representations of the same system/data give different answers (cell choice, ordering, frame,
padding, orientation, units); unit, sign or convention errors; broken physical invariants or implausible magnitudes;
wrong handling of periodic boundaries, grid edges, degenerate or sparse inputs, epoch boundaries; scientific file
formats misparsed or not round-tripped; numerical instability in difficult regimes; a documented method branch that
is missing or stubbed. Most are SILENT. Knowing the correct behaviour should take domain understanding.
Poor fits: crashes from API misuse or None handling, packaging/compatibility shims, plotting/cosmetics, logging,
performance, typing, generic software plumbing with no scientific contract, ML training-loop or model-config tweaks,
bugs that need a GPU, network services, cloud data or very large datasets."""


def diff_files(text):
    """[{'filename', 'additions', 'deletions', 'patch'}] from a unified git diff (the REST /files shape)."""
    out = []
    for part in re.split(r'(?m)^(?=diff --git )', text or ''):
        m = re.match(r'diff --git a/(\S+) b/(\S+)', part)
        if not m:
            continue
        lines = part.splitlines()
        h = next((i for i, x in enumerate(lines) if x.startswith('@@')), None)
        body = lines[h:] if h is not None else []
        out.append({'filename': m.group(2), 'patch': '\n'.join(body) if body else None,
                    'additions': sum(x.startswith('+') for x in body), 'deletions': sum(x.startswith('-') for x in body)})
    return out


def patch_text(repo, number, budget=7000, test_budget=1500):
    from .common import pr_diff
    files = diff_files(pr_diff(repo, number))
    page = 1 if not files else 4    # REST file list only when the diff is unavailable
    while page <= 3:
        r = gh([f'repos/{repo}/pulls/{number}/files?per_page=100&page={page}'])
        if not r:
            break
        files += r
        if len(r) < 100:
            break
        page += 1
    src, tests = [], []
    for f in files:
        name = f['filename']
        if name.endswith(CODE_EXT) and not TESTISH.search(name):
            src.append(f"--- {name} (+{f['additions']}/-{f['deletions']})\n{f.get('patch') or '(binary or too large)'}")
        elif re.search(r'(^|/)tests?/|test_', name):
            tests.append(name)
    diff = '\n'.join(src)
    trunc = len(diff) > budget
    return diff[:budget], tests, trunc


def classify(a):
    llm = LLM(a.gen)
    tri = {}
    for r in map(json.loads, open(MINE / 'triage.jsonl')):
        if r.get('sci_bug'):
            tri[(r['repo'], r['number'])] = r
    out_path = MINE / 'classify.jsonl'
    done = set()
    if out_path.exists():
        done = {(r['repo'], r['number']) for r in map(json.loads, open(out_path)) if 'error' not in r}
    # per-repo cap: a fixed random sample of each repo's triage positives (classified ones count toward it). Supply
    # far exceeds need (12-03: 21.7k positives in 382 repos), and every classify costs a thinking call + a REST call.
    by_repo = {}
    for p in sorted((MINE / 'prs').glob('*.jsonl')):
        if not p.with_suffix('.done').exists():
            continue
        for line in open(p):
            pr = json.loads(line)
            if (pr['repo'], pr['number']) in tri:
                by_repo.setdefault(pr['repo'], []).append(pr)
    prs = []
    for repo, rows in by_repo.items():
        rng = random.Random(f'{a.seed}-{repo}')
        rows.sort(key=lambda r: r['number'])
        rng.shuffle(rows)
        have = sum((repo, r['number']) in done for r in rows)
        room = max(0, a.per_repo_cap - have) if a.per_repo_cap else len(rows)
        prs += [r for r in rows if (repo, r['number']) not in done][:room]
    random.Random(a.seed).shuffle(prs)
    print(f'{len(prs)} PRs to classify (cap {a.per_repo_cap or "none"} per repo)', flush=True)
    lock = threading.Lock()
    stats = Counter()

    def one(pr):
        diff, tests, trunc = patch_text(pr['repo'], pr['number'])
        if not diff.strip():
            return {'repo': pr['repo'], 'number': pr['number'], 'error': 'no diff'}
        iss = ''.join(f'\nLinked issue #{i["number"]}: {i["title"]}\n{i["body"][:2500]}\n' for i in pr['issues'][:2])
        prompt = CLASSIFY.format(target=TARGET, repo=pr['repo'], number=pr['number'], title=pr['title'],
                                 merged=pr['merged'][:10], body=pr['body'][:2500] or '(empty)', issues=iss,
                                 trunc=', truncated' if trunc else '', diff=diff, tests=', '.join(tests[:10]) or 'none')
        lab, usage = llm.json(prompt, thinking=True, effort='high')
        if 'error' in lab:
            return {'repo': pr['repo'], 'number': pr['number'], 'error': lab['error']}
        return {'repo': pr['repo'], 'number': pr['number'], 'title': pr['title'], 'merged': pr['merged'],
                'base': pr['base'], 'merge_commit': pr['merge_commit'], 'n_tests': len(tests), **lab,
                'completion': usage.get('completion_tokens')}

    with open(out_path, 'a') as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for i, fu in enumerate(cf.as_completed([ex.submit(one, pr) for pr in prs])):
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                stats['exception'] += 1
                print(f'[classify] exception {e!r}', flush=True)
                continue
            with lock:
                f.write(json.dumps(r) + '\n')
                f.flush()
                stats['error' if 'error' in r else r.get('task_fit')] += 1
            if i % 200 == 0:
                print(f'[classify] {i}/{len(prs)} {dict(stats)}', flush=True)
    print(f'[classify] done {dict(stats)}')


# ---------------------------------------------------------------------------------------------------------- report
def report(a):
    listed = sum(1 for p in (MINE / 'prs').glob('*.jsonl') for _ in open(p))
    repos = len(list((MINE / 'prs').glob('*.done')))
    tri = [json.loads(x) for x in open(MINE / 'triage.jsonl')] if (MINE / 'triage.jsonl').exists() else []
    cls = [json.loads(x) for x in open(MINE / 'classify.jsonl')] if (MINE / 'classify.jsonl').exists() else []
    cls = [c for c in cls if 'error' not in c]
    print(f'repos listed {repos}, PRs {listed}')
    print('triage', dict(Counter(r.get('drop') or ('error' if 'error' in r else f'sci_bug={r.get("sci_bug")}') for r in tri)))
    print('classify fit', dict(Counter(c.get('task_fit') for c in cls)))
    good = [c for c in cls if c.get('task_fit') in ('strong', 'plausible') and c.get('offline_cpu_reproducible')]
    print(f'strong/plausible & offline: {len(good)} from {len({c["repo"] for c in good})} repos')
    cc = Counter()
    for c in good:
        cc.update(c.get('contract') or [])
    print('contract', cc.most_common())
    print('symptom', Counter(c.get('symptom') for c in good).most_common())
    print('silent', Counter(c.get('silent_wrong_result') for c in good).most_common())
    print('fixture', Counter(c.get('fixture') for c in good).most_common())
    print('scope', Counter(c.get('fix_scope') for c in good).most_common())
    print('science', Counter(c.get('science_knowledge') for c in good).most_common())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='op', required=True)
    sub.add_parser('pool')
    p = sub.add_parser('list')
    p.add_argument('--since', default='2022-01-01')
    p.add_argument('--workers', type=int, default=4)
    rk = sub.add_parser('repos')
    rk.add_argument('--gen', default='sbp-analysis')
    rk.add_argument('--workers', type=int, default=32)
    for op in ('triage', 'classify'):
        s = sub.add_parser(op)
        s.add_argument('--gen', default='sbp-analysis')
        s.add_argument('--workers', type=int, default=96 if op == 'triage' else 48)
        if op == 'classify':
            s.add_argument('--per-repo-cap', type=int, default=30)
            s.add_argument('--seed', type=int, default=0)
    sub.add_parser('report')
    a = ap.parse_args()
    {'pool': pool, 'list': list_prs, 'triage': triage, 'classify': classify, 'report': report,
     'repos': repo_kinds}[a.op](a)


if __name__ == '__main__':
    sys.exit(main())
