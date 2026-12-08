"""Stage A2 of the SWE-bench Science pipeline: place mined fixes on historical snapshots, and select bugs.

A task's environment is a historical snapshot of the repo (a commit) at which the bug is naturally present: the
snapshot predates the fix, and the fix's source changes still apply there (the buggy code is as it was when it was
fixed). This mirrors the benchmark (pinned historical snapshots) and leaks nothing from the future: no changelog
entry, regression test or later code that knows about the fix.

  snapshots   per repo (a blobless full clone): fit candidates sorted by merge time; each joins the newest earlier
              snapshot where its source diff applies, else the commit just before its own fix (the merge commit's
              first parent) becomes a new snapshot. -> snapshots.jsonl (one row per repo)
  pick        per repo the best unused snapshot(s) (strong = 1, plausible = 0.5), then tasks within them, by quality,
              under a per-repo cap and soft quotas on the primary contract that follow the benchmark (annotate/v1).
  specs       survey specs, one per picked (repo, snapshot).

  python -m task_synthesis.swesci.select snapshots [--workers 8]
  python -m task_synthesis.swesci.select pick --round r1 --n 120 [--per-repo 3] [--snapshots-per-repo 1] [--seed 0]
  python -m task_synthesis.swesci.select specs --round r1
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from .common import ROOT, bench_repos, pr_diff, write_json
from .mine import CODE_EXT, MINE, TESTISH

SEL = ROOT / 'select'
DIFFS = SEL / 'diffs'
BENCH_PRIMARY = {'representation_invariance': 54, 'units_and_conventions': 14, 'file_format_or_data_model': 13,
                 'physical_invariant': 12, 'boundary_or_edge_regime': 10, 'missing_algorithmic_capability': 7,
                 'statistical_or_inference': 5, 'numerical_stability': 4}   # annotate/v1, first contract label
FIT_WEIGHT = {'strong': 1.0, 'plausible': 0.5}
# repo kinds (mine.py repos) that may supply tasks: r1 review (12-03) found language front-ends, map UIs and CV/ML
# tooling repos producing plumbing bugs
ALLOWED_REPO_KINDS = {'core_science', 'scientific_data_format'}


def repo_science():
    p = MINE / 'repo_science.jsonl'
    if not p.exists():
        return {}
    return {r['repo']: r.get('kind', 'core_science') for r in map(json.loads, open(p)) if 'error' not in r}


def slug(repo):
    return repo.replace('/', '__')


def gh_raw(path, accept, tries=8):
    """gh api with a raw media type -> text, None on persistent failure (waits out rate limits)."""
    for a in range(tries):
        r = subprocess.run(['gh', 'api', path, '-H', f'Accept: {accept}'], capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
        err = r.stderr.lower()
        if 'rate limit' in err or 'secondary' in err or 'abuse' in err:
            time.sleep(120)
        elif 'not found' in err or '404' in err or '422' in err or 'too large' in err or '406' in err:
            return None
        else:
            time.sleep(3 * (a + 1))
    return None


def file_diffs(text):
    """-> [(path, diff)] per file of a unified git diff."""
    out = []
    for p in re.split(r'(?m)^(?=diff --git )', text):
        m = re.match(r'diff --git a/(\S+) b/(\S+)', p)
        if m:
            out.append((m.group(2), p))
    return out


def split_diff(text):
    """-> {'src': str, 'tests': str, 'other': str} by file."""
    out = {'src': [], 'tests': [], 'other': []}
    for name, p in file_diffs(text):
        if name.endswith(CODE_EXT) and not TESTISH.search(name):
            out['src'].append(p)
        elif re.search(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*$|_test\.py$|conftest\.py$', name):
            out['tests'].append(p)
        else:
            out['other'].append(p)
    return {k: ''.join(v) for k, v in out.items()}


def candidates():
    out = []
    excl = bench_repos()
    kinds = repo_science()
    for line in open(MINE / 'classify.jsonl'):
        try:
            r = json.loads(line)
        except ValueError:
            continue    # a line classify is still writing
        if 'error' in r or r['repo'].lower() in excl or kinds.get(r['repo'], 'core_science') not in ALLOWED_REPO_KINDS:
            continue
        if not (r.get('task_fit') in FIT_WEIGHT and r.get('genuine_bug_fix') and r.get('offline_cpu_reproducible')):
            continue
        if BUNDLE_TITLE.search(r.get('title') or ''):
            continue
        out.append(r)
    return out


# release merges and feature rewrites bundle many changes, so the "fix" is not one bug and its target is open
# (r2 review: lifelines "V0.27.0", 18 files; tsfel "Feature/Lempel-Ziv complexity feature", an algorithm swap)
BUNDLE_TITLE = re.compile(r'^\s*(\[?v?\d+\.\d+(\.\d+)*\b|release\b|feature\s*[/:]|feat\s*[:(/]|merge\b|'
                          r'(add|implement)(ed|s)?\s+(a\s+)?new\b)', re.I)


def get_diff(repo, number):
    return pr_diff(repo, number)


class Clone:
    """A blobless full clone; `applies(sha, patch)` checks a patch against any commit's tree via a scratch index."""

    def __init__(self, repo, work):
        self.repo, self.dir = repo, Path(work) / slug(repo)
        shutil.rmtree(self.dir, ignore_errors=True)
        r = subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout',
                            f'https://github.com/{repo}.git', str(self.dir)], capture_output=True, text=True,
                           timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f'clone failed: {r.stderr[-300:]}')
        self.env = dict(os.environ, GIT_INDEX_FILE=str(self.dir / '.git' / 'swesci-index'))
        self.tree = None

    def git(self, *args, env=None):
        return subprocess.run(['git', '-C', str(self.dir), *args], capture_output=True, text=True, env=env)

    def parent(self, sha):
        r = self.git('rev-parse', '--verify', '-q', f'{sha}^1')
        return r.stdout.strip() if r.returncode == 0 else None

    def date(self, sha):
        return self.git('show', '-s', '--format=%cI', sha).stdout.strip()

    def applies(self, sha, patch):
        if self.tree != sha:
            if self.git('read-tree', sha, env=self.env).returncode != 0:
                return False
            self.tree = sha
        with tempfile.NamedTemporaryFile('w', suffix='.diff', delete=False) as f:
            f.write(patch)
        try:
            return self.git('apply', '--cached', '--check', f.name, env=self.env).returncode == 0
        finally:
            os.unlink(f.name)

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def place_repo(repo, cands, work):
    """-> {'repo', 'snapshots': [{'sha', 'date', 'members': [number, ...]}], 'unplaced': {number: reason}}."""
    cl = Clone(repo, work)
    snaps, unplaced = [], {}
    try:
        for c in sorted(cands, key=lambda c: c['merged']):
            diff = get_diff(repo, c['number'])
            src = split_diff(diff)['src'] if diff else ''
            if not src.strip():
                unplaced[c['number']] = 'no_src_diff'
                continue
            m = c.get('merge_commit')
            p = cl.parent(m) if m else None
            if not p:
                unplaced[c['number']] = 'merge_commit_missing'
                continue
            for s in snaps[::-1]:                     # newest earlier snapshot first
                if cl.applies(s['sha'], src):
                    s['members'].append(c['number'])
                    break
            else:
                if cl.applies(p, src):
                    snaps.append({'sha': p, 'date': cl.date(p), 'members': [c['number']]})
                else:
                    unplaced[c['number']] = 'fix_does_not_apply_at_parent'   # e.g. a rebase merge
    finally:
        cl.close()
    return {'repo': repo, 'snapshots': snaps, 'unplaced': unplaced, 'candidates': sorted(c['number'] for c in cands),
            'time': time.time()}


def surveyed_repos():
    """Repos whose snapshot has entered a survey round: their snapshots must not move."""
    out = set()
    for p in (ROOT / 'survey').glob('*/specs.jsonl'):
        if p.parent.name.startswith(('smoke', 's0')):    # smoke rounds (at HEAD) do not pin snapshots
            continue
        for line in open(p):
            out.add(json.loads(line)['repo'])
    return out


def snapshots(a):
    SEL.mkdir(parents=True, exist_ok=True)
    DIFFS.mkdir(parents=True, exist_ok=True)
    out_path = SEL / 'snapshots.jsonl'
    have = {}
    if out_path.exists():
        for r in map(json.loads, open(out_path)):
            have[r['repo']] = r
    by = defaultdict(list)
    for c in candidates():
        by[c['repo']].append(c)
    frozen = surveyed_repos() & set(have)
    todo = {repo: cs for repo, cs in by.items()
            if repo not in frozen and have.get(repo, {}).get('candidates') != sorted(c['number'] for c in cs)}
    print(f'{sum(map(len, todo.values()))} candidates in {len(todo)} repos to place ({len(frozen)} repos frozen: '
          f'already surveyed)', flush=True)
    work = Path(a.work or tempfile.mkdtemp(prefix='ssc-clones-'))
    work.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(place_repo, repo, cs, work): repo for repo, cs in todo.items()}
        for fu in cf.as_completed(futs):
            repo = futs[fu]
            try:
                row = fu.result()
            except Exception as e:  # noqa: BLE001
                print(f'[snapshots] {repo}: ERROR {e!r}'[:400], flush=True)
                continue
            with lock:
                have[repo] = row
                tmp = out_path.with_suffix('.tmp')
                with open(tmp, 'w') as f:
                    for r in have.values():
                        f.write(json.dumps(r) + '\n')
                tmp.replace(out_path)
            sizes = sorted((len(s['members']) for s in row['snapshots']), reverse=True)
            print(f'[snapshots] {repo}: {len(row["candidates"])} cands, {len(sizes)} snapshots {sizes[:6]}, '
                  f'unplaced {dict(Counter(row["unplaced"].values()))}', flush=True)


# ------------------------------------------------------------------------------------------------------------- pick
def picked_before():
    out, snaps = set(), set()
    for p in SEL.glob('round-*/picked.jsonl'):
        for line in open(p):
            r = json.loads(line)
            out.add((r['repo'], r['number']))
            snaps.add((r['repo'], r['snapshot']))
    return out, snaps


def pick(a):
    rng = random.Random(a.seed)
    sci = repo_science()
    cands = {(c['repo'], c['number']): c for c in candidates()
             if (a.min_science != 'medium' or c.get('science_knowledge') != 'low')
             and sci.get(c['repo'], 'core_science') in ALLOWED_REPO_KINDS}
    taken, used_snaps = picked_before()
    lic = license_ok()
    pool, lic_skip = [], Counter()
    for row in map(json.loads, open(SEL / 'snapshots.jsonl')):
        scored = []
        for s in row['snapshots']:
            if not lic.get(row['repo'], True):
                lic_skip['readme_restricted'] += 1
                continue
            mem = [cands[(row['repo'], n)] for n in s['members'] if (row['repo'], n) in cands
                   and (row['repo'], n) not in taken]
            if mem:
                scored.append((sum(FIT_WEIGHT[c['task_fit']] for c in mem), s, mem))
        scored.sort(key=lambda x: -x[0])
        # a repo's snapshots already in use come first (their environment exists), then the best new ones
        reuse = [x for x in scored if (row['repo'], x[1]['sha']) in used_snaps]
        new = [x for x in scored if (row['repo'], x[1]['sha']) not in used_snaps][:a.snapshots_per_repo]
        for _, s, mem in reuse + new:
            for c in mem:
                pool.append({**c, 'snapshot': s['sha'], 'snapshot_date': s['date']})
    rng.shuffle(pool)
    pool.sort(key=lambda c: (c['task_fit'] != 'strong', not c.get('silent_wrong_result')))
    total = sum(BENCH_PRIMARY.values())
    quota = {k: max(1, round(a.n * v / total)) for k, v in BENCH_PRIMARY.items()}
    per_repo, got, out, chosen, repo_snap, crashes = Counter(), Counter(), [], set(), {}, 0
    for strict in (True, False):           # first pass honours the quotas; the second fills the rest
        for c in pool:
            if len(out) >= a.n:
                break
            k = (c['repo'], c['number'])
            if k in chosen or per_repo[c['repo']] >= a.per_repo:
                continue
            if a.snapshots_per_repo == 1 and repo_snap.get(c['repo'], c['snapshot']) != c['snapshot']:
                continue
            prim = (c.get('contract') or ['other'])[0]
            if strict and got[prim] >= quota.get(prim, 0):
                continue
            if c.get('symptom') == 'crash_or_exception' and crashes >= round(a.crash_share * a.n):
                continue
            out.append(c)
            crashes += c.get('symptom') == 'crash_or_exception'
            chosen.add(k)
            repo_snap.setdefault(c['repo'], c['snapshot'])
            per_repo[c['repo']] += 1
            got[prim] += 1
    d = SEL / f'round-{a.round}'
    d.mkdir(parents=True, exist_ok=True)
    with open(d / 'picked.jsonl', 'w') as f:
        for c in out:
            f.write(json.dumps(c) + '\n')
    summary = {'n': len(out), 'pool': len(pool), 'repos': len(per_repo), 'licence_skipped_snapshots': dict(lic_skip),
               'snapshots': len({(c['repo'], c['snapshot']) for c in out}), 'primary_contract': dict(got),
               'quota': quota, 'fit': dict(Counter(c['task_fit'] for c in out)),
               'silent': sum(bool(c.get('silent_wrong_result')) for c in out),
               'snapshot_year': dict(Counter(c['snapshot_date'][:4] for c in out))}
    write_json(d / 'summary.json', summary)
    print(json.dumps(summary, indent=1))


LICENSE_NAMES = ('LICENSE', 'LICENSE.txt', 'LICENSE.md', 'LICENSE.rst', 'LICENCE', 'LICENCE.txt', 'COPYING',
                 'COPYING.txt', 'LICENSE.TXT', 'License.txt', 'license.txt', 'LICENSE.MIT', 'LICENSE-MIT', 'license',
                 'license.md')
README_NAMES = ('README.md', 'README.rst', 'README.txt', 'README', 'readme.md', 'Readme.md')
# phrases that would restrict use beyond a permissive licence (README, licence text)
RESTRICT = re.compile(r'non[- ]?commercial|not for commercial|academic (use|purposes) only|research purposes only|'
                      r'(may|must) not be used (to|for) (train|machine learning|ai)|no (ai|machine[- ]learning|ml) '
                      r'training|prohibit\w*[^.]{0,60}(train|machine learning|artificial intelligence)|'
                      r'not (be )?used (to|for) train', re.I)


def classify_license(text):
    """Licence family of a licence file. Standard licences are recognised by their title/preamble first (an MPL text
    names the GPLs as secondary licences; the GPL text says "noncommercially"), then by body phrases; the
    restrictive-terms check applies to texts that are not a standard licence, and to extra terms appended to one."""
    t = re.sub(r'\s+', ' ', text or '').lower()
    if not t:
        return 'missing'
    head = t[:600]
    titled = (('AGPL', 'gnu affero general public license'), ('LGPL', 'gnu lesser general public license'),
              ('LGPL', 'gnu library general public license'), ('GPL', 'gnu general public license'),
              ('MPL-2.0', 'mozilla public license'), ('Apache-2.0', 'apache license'), ('CC0-1.0', 'cc0 1.0'),
              ('Unlicense', 'this is free and unencumbered software'))
    for name, pat in titled:
        if pat in head:
            return name
    body = (('MIT', 'permission is hereby granted, free of charge'),
            ('BSD', 'redistribution and use in source and binary forms'),
            ('ISC', 'permission to use, copy, modify, and/or distribute'))
    for name, pat in body:
        if pat in t:
            return 'restricted' if RESTRICT.search(t) else name
    return 'restricted' if RESTRICT.search(t) else 'other'


PERMISSIVE_CLASS = {'MPL-2.0', 'Apache-2.0', 'MIT', 'BSD', 'CC0-1.0', 'Unlicense', 'ISC'}


def raw_file(repo, ref, names):
    """(name, text) of the first of `names` present at ref, via raw.githubusercontent.com (no API quota)."""
    import urllib.error
    import urllib.request
    for n in names:
        url = f'https://raw.githubusercontent.com/{repo}/{ref}/{n}'
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    return n, r.read().decode('utf-8', 'ignore')
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                time.sleep(5 * (attempt + 1))
            except OSError:
                time.sleep(5 * (attempt + 1))
    return None, ''


def licenses(a):
    """Current licence file and restrictive terms in the current README of every pool repo ->
    select/licenses.jsonl (one row per (repo, ref); cached)."""
    out_path = SEL / 'licenses.jsonl'
    done = {(r['repo'], r['ref']) for r in map(json.loads, open(out_path))} if out_path.exists() else set()
    jobs = set()
    for r in csv.DictReader(open(MINE / 'repos.csv')):
        jobs.add((r['repo'], 'HEAD'))
    jobs = sorted(j for j in jobs if j not in done)
    print(f'{len(jobs)} (repo, ref) to check', flush=True)

    def one(j):
        repo, ref = j
        name, text = raw_file(repo, ref, LICENSE_NAMES)
        rname, readme = raw_file(repo, ref, README_NAMES) if ref == 'HEAD' else (None, '')
        m = RESTRICT.search(readme or '')
        return {'repo': repo, 'ref': ref, 'file': name, 'class': classify_license(text),
                'readme_restrict': (readme[max(0, m.start() - 150):m.end() + 150] if m else None)}

    with open(out_path, 'a') as f, cf.ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(r) + '\n')
            f.flush()
            if i % 200 == 0:
                print(f'[licenses] {i}/{len(jobs)}', flush=True)
    rows = [json.loads(x) for x in open(out_path)]
    print(json.dumps({'refs': len(rows), 'class': dict(Counter(r['class'] for r in rows)),
                      'readme_restrict': sum(bool(r['readme_restrict']) for r in rows)}, indent=1))


# README hits reviewed by hand (12-03): not restrictions on the repo's code
README_OK = {'mlcommons/GaNDLF': 'FDA clinical-use disclaimer, not a licence term',
             'pyTMD/pyTMD': 'non-commercial terms cover external tide-model software/data that is not in the repo'}


AI_RESTRICT = re.compile(r'(may|must) not be used (to|for) (train|machine learning|ai)|no (ai|machine[- ]learning|ml) '
                         r'training|prohibit\w*[^.]{0,60}(train|machine learning|artificial intelligence)|'
                         r'not (be )?used (to|for) train', re.I)


def license_ok():
    """repo -> True unless its current README forbids AI/ML training use. The licence is the current one (GitHub SPDX
    at HEAD; user 12-03: "only current licenses is ok"), and non-commercial / academic-only terms are compatible with
    this project, which is academic and non-commercial (user 12-03)."""
    p = SEL / 'licenses.jsonl'
    rows = [r for r in map(json.loads, open(p)) if r['ref'] == 'HEAD'] if p.exists() else []
    return {r['repo']: not (r['readme_restrict'] and AI_RESTRICT.search(r['readme_restrict'])) for r in rows}


def specs(a):
    """Survey specs: one per picked (repo, snapshot)."""
    d = SEL / f'round-{a.round}'
    rows = [json.loads(x) for x in open(d / 'picked.jsonl')]
    info = {r['repo']: r for r in csv.DictReader(open(MINE / 'repos.csv'))}
    seen = {}
    for r in rows:
        k = (r['repo'], r['snapshot'])
        if k not in seen:
            i = info.get(r['repo'], {})
            seen[k] = {'repo': r['repo'], 'sha': r['snapshot'], 'date': r['snapshot_date'], 'stars': i.get('stars', ''),
                       'field': i.get('field', ''), 'description': i.get('description', ''), 'language': 'Python'}
    with open(d / 'survey_specs.jsonl', 'w') as f:
        for s in seen.values():
            f.write(json.dumps(s) + '\n')
    # two phases, so most environments come from the no-LLM derive path: phase 1 = one lead snapshot (most picked
    # members) per repo with no verified environment yet, plus every snapshot of repos that have one (derive);
    # phase 2 = the other snapshots of the phase-1 lead repos (derived from the leads once they exist)
    from .survey import good_parents
    have = set(good_parents())
    members = Counter((r['repo'], r['snapshot']) for r in rows)
    lead = {}
    for (repo, sha), n in sorted(members.items(), key=lambda x: -x[1]):
        if repo not in have:
            lead.setdefault(repo, sha)
    p1 = [v for (repo, sha), v in seen.items() if repo in have or lead.get(repo) == sha]
    p2 = [v for (repo, sha), v in seen.items() if repo not in have and lead.get(repo) != sha]
    for name, rows_ in (('survey_specs_phase1.jsonl', p1), ('survey_specs_phase2.jsonl', p2)):
        with open(d / name, 'w') as f:
            for v in rows_:
                f.write(json.dumps(v) + '\n')
    print(f'{len(seen)} snapshots: phase 1 {len(p1)} ({len(lead)} agentic leads, {len(p1) - len(lead)} derive '
          f'candidates), phase 2 {len(p2)}')
    print(f'{len(seen)} (repo, snapshot) -> {d / "survey_specs.jsonl"}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='op', required=True)
    c = sub.add_parser('snapshots')
    c.add_argument('--workers', type=int, default=8)
    c.add_argument('--work', default='')
    p = sub.add_parser('pick')
    p.add_argument('--round', required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--per-repo', type=int, default=3)
    p.add_argument('--snapshots-per-repo', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--min-science', default='medium', choices=['low', 'medium'])
    p.add_argument('--crash-share', type=float, default=0.1)
    li = sub.add_parser('licenses')
    li.add_argument('--workers', type=int, default=16)
    s = sub.add_parser('specs')
    s.add_argument('--round', required=True)
    a = ap.parse_args()
    {'snapshots': snapshots, 'pick': pick, 'specs': specs, 'licenses': licenses}[a.op](a)


if __name__ == '__main__':
    main()
