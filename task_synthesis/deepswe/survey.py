"""Stage 0 of the DeepSWE-style pipeline (#708): one agentic DeepSeek session per pool repo.

The session explores the repo at a pinned commit and
  1. writes the repo's environment: /env/Dockerfile (FROM the shared base, the repo at that commit in /app, its
     dependencies installed with network at build time) and /env/test.sh (the existing test suite, offline, 2 CPUs),
  2. verifies it with check_env (the real build, then test.sh offline in a fresh sandbox),
  3. submits /env/survey.json: a fit verdict, the repo's conventions, and its subsystems with their public surfaces.
The subsystems become the author stage's slots (a distinct subsystem x change kind per task in a repo). A good repo's
verified environment is published as a shared base (local/dswenv-<repo>:<sha12>), so author workspaces and task
builds are thin layers on it.

  python -m task_synthesis.deepswe.survey prepare <round> --pool CSV [--n N] [--repos a/b,c/d]  # pins commits (gh)
  python -m task_synthesis.deepswe.survey submit <round> --gen m5ds-abdec [--concurrency 24]   # CPU job
  python -m task_synthesis.deepswe.survey run <round> ...                                     # inside the job
  python -m task_synthesis.deepswe.survey report <round>
"""
import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from task_synthesis.pipeline.check import drop_dir

from .agent import BASH_TOOL, Box, Done, Session, base_image, bash_handler, tool
from .common import (BASE_REF, ROOT, Admission, deepswe_repos, env_ref, publish_base, read_json, run_queue, slug,
                     write_json)

ROUNDS = ROOT / 'survey'
BUILD_TIMEOUT = 2400      # s: dependency installs (npm, cargo, pip with native builds) on 2 build CPUs
TEST_TIMEOUT = 1200       # s: test.sh must finish within 20 min on 2 CPUs
MAX_CHECKS = 8
MAX_COMMANDS = 150
TEST_CPUS = 2
PROJECT_KINDS = ['interpreter/script-language', 'parser/formatter/compiler-tooling', 'schema/serialization/validation',
                 'http/networking/client-server', 'database/query-builder/storage', 'cli/devtool/linter/build',
                 'testing-library/test-runner', 'ui/state/reactive-library', 'data-processing/numerics', 'other']
CHANGE_KINDS = ['new_library_api', 'cross_cutting_behaviour', 'format_or_protocol', 'language_construct',
                'algorithmic_capability', 'cli_capability', 'analysis_or_lint_rule', 'bugfix_contract']

SYSTEM = f"""You are preparing a real open-source repository for a task-synthesis pipeline. Later, other agents will
write original feature requests against this repository and engineers will implement them in an offline sandbox built
from the environment you write now. Your job has three parts.

1. Environment. Write /env/Dockerfile and /env/test.sh.
   - The Dockerfile must start with exactly these lines (the repository at the pinned commit in /app):
{{header}}
     After them, install everything needed to build the project and run its test suite: language dependencies
     (pip/uv, npm/pnpm/yarn/bun, go mod download, cargo fetch/build), system packages via apt, and any build step
     the tests need. Network is available only while the image builds. Warm caches the tests use offline (e.g. run a
     build, `go build ./...`, `cargo test --no-run`). Keep /app a clean checkout: `git status --porcelain` in the
     built image must be empty, so build outputs must be git-ignored (use the project's own ignore rules; put venvs
     and caches outside /app if they would show up). Do not COPY anything into /app.
   - The base image ({BASE_REF}, Ubuntu 24.04) has Python 3.12 + uv + pytest, Go (current stable), Node LTS with
     corepack (pnpm/yarn), bun, deno, Rust stable (rustup), git, build-essential, cmake, jq, ripgrep.
   - /env/test.sh runs the project's existing test suite (or, for a very large suite, a broad representative part of
     it) from /app, OFFLINE, on {TEST_CPUS} CPUs and 8 GB, in under 15 minutes, and prints the runner's summary line.
     It does not have to exit 0: some failing tests at this commit are fine (record the counts in survey.json). Do not
     spend long on individual tests; deselect only tests that hang or need the network or external services.
   - Call check_env to build the image exactly as the pipeline will and run test.sh offline in a fresh sandbox. It
     passes when the image builds, /app is a clean checkout at the pinned commit, and test.sh runs to completion
     (most tests passing). Fix and re-check until it passes (at most {MAX_CHECKS} checks).

2. Survey. Read the code until you understand the architecture, then write /env/survey.json (schema below): what the
   project is, its conventions, and its main subsystems (6 to 20) with the public surface each exposes to users
   (library API, CLI commands/flags, configuration or DSL syntax, file or wire formats). For each subsystem, say what
   kinds of substantial capability it has room for, as directions, not task specs.

3. Verdict. "good" if this repository supports original multi-file feature work: a real codebase with a public
   surface, a test suite that runs offline, and room to grow. "reject" (with a reason) if it does not, e.g. the tests
   cannot run offline, it is mostly generated code or bindings, a thin wrapper, an app that needs external services,
   or the environment cannot be made to work. A reject needs no passing check_env.

survey.json schema:
{{
  "verdict": "good" | "reject",
  "reason": "one or two sentences",
  "summary": "what the project is and does, 2-4 sentences",
  "project_kind": one of {json.dumps(PROJECT_KINDS)},
  "language": "primary language",
  "conventions": {{"public_api": "how the public API is organised and exported", "errors": "error/exception
    conventions", "configuration": "options/config patterns", "docs": "where user docs live", "testing": "test layout
    and style"}},
  "subsystems": [{{"name": "...", "paths": ["dir/or/file", ...], "public_surface": "what users touch",
    "notes": "how it works, key types", "room_to_grow": "kinds of capability that would fit",
    "change_kinds": subset of {json.dumps(CHANGE_KINDS)}}}, ...],
  "tests": {{"passed": int, "failed": int, "skipped": int, "seconds": int, "deselected": ["test or pattern: reason"]}},
  "size": {{"source_files": int, "source_loc": int}}
}}

Workflow (in this order):
  a. Look at how the project builds and runs its tests (README, CI config, package manifests): about 10-20 commands.
  b. Write /env/Dockerfile and /env/test.sh and call check_env EARLY (the environment should take well under half your
     commands). check_env is the real offline test: do not
     reproduce offline builds by hand in your sandbox. Iterate on its errors. If the environment cannot be made to
     pass within {MAX_CHECKS} checks (or about 80 commands), submit a "reject" with the reason.
  c. Survey the code (architecture, conventions, subsystems, public surfaces).
  d. Write /env/survey.json and call submit.

You have one context window of about 131k tokens and up to {MAX_COMMANDS} commands; long command output is cut, so
read files in ranges and search with rg."""

USER = """Repository: {repo} ({url})
Pinned commit: {sha} (default branch {branch})
Primary language (GitHub): {language}; stars: {stars}; description: {description}

The repository is already checked out at the pinned commit in /app, and the sandbox has network access (through a
proxy) for exploring and trying installs. Start by looking around."""

FINISH = 'make sure /env/Dockerfile, /env/test.sh and /env/survey.json are written (check_env must pass for a "good" verdict), then call submit.'


def header(repo, sha):
    return (f'FROM {BASE_REF}\n'
            f'RUN git init -q /app && cd /app && git remote add origin https://github.com/{repo}.git && '
            f'git fetch -q --depth 1 origin {sha} && git checkout -q FETCH_HEAD\n'
            f'WORKDIR /app')


def env_hash(d):
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob('*')):
        if p.is_file() and p.name != 'survey.json':
            h.update(str(p.relative_to(d)).encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()[:16]


class RepoSurvey:
    """One repo's survey session: workspace box + check_env + submit."""

    def __init__(self, rnd, spec, endpoint, store, sems, cores):
        self.rnd, self.spec, self.endpoint, self.store, self.sems = rnd, spec, endpoint, store, sems
        self.repo, self.sha = spec['repo'], spec['sha']
        self.out = rnd / 'work' / slug(self.repo)
        self.checks, self.passed = 0, None   # passed: {'hash', 'key', 'rootfs', 'meta', 'pin', 'result'}
        self.cores = cores

    async def check_env(self, args):
        if self.checks >= MAX_CHECKS:
            return f'No checks left ({MAX_CHECKS} used). Submit what you have (a reject if the environment never passed).'
        self.checks += 1
        ctx = Path(tempfile.mkdtemp(prefix='dsw-env-'))
        try:
            files = await self.box.export_dir('/env', ctx)
        except (FileNotFoundError, ValueError) as e:
            return f'check_env: {e}'
        (ctx / 'survey.json').unlink(missing_ok=True)
        df = ctx / 'Dockerfile'
        if not df.exists() or not (ctx / 'test.sh').exists():
            return 'check_env needs /env/Dockerfile and /env/test.sh.'
        want = header(self.repo, self.sha)
        if not df.read_text().startswith(want):
            return f'/env/Dockerfile must start with exactly these lines:\n{want}'
        h = env_hash(ctx)
        res = {'check': self.checks, 'hash': h, 'files': files, 'time': time.time()}
        pin = f'dsw-env-{os.getpid()}-{secrets.token_hex(4)}'
        t0 = time.time()
        async with self.sems['build']:
            try:
                key, rootfs, meta = await asyncio.wait_for(
                    self.store.build_pinned(ctx, label=f'dswenv-{slug(self.repo)}', token=pin), BUILD_TIMEOUT)
            except Exception as e:  # noqa: BLE001
                res.update(stage='build', ok=False, seconds=round(time.time() - t0), error=str(e)[-3000:])
                self.log_check(res)
                return f'The image build failed after {res["seconds"]} s:\n{str(e)[-3000:]}'
        res['build_seconds'] = round(time.time() - t0)
        try:
            async with self.sems['test']:
                async with Box(self.store, rootfs, meta.env, internet=False, binds=[(str(ctx), '/env')],
                               hostname='check') as tb:
                    rc0, st, _ = await tb.exec('git status --porcelain | head -20; git rev-parse HEAD', timeout=120)
                    t1 = time.time()
                    rc, out, timed_out = await tb.exec(
                        f'export GOMAXPROCS={TEST_CPUS} CARGO_BUILD_JOBS={TEST_CPUS} JEST_WORKERS={TEST_CPUS}; '
                        f'timeout {TEST_TIMEOUT} taskset -c {self.cores} bash /env/test.sh', timeout=TEST_TIMEOUT + 120)
                    secs = round(time.time() - t1)
        except Exception as e:  # noqa: BLE001
            self.unpin(key, pin)
            res.update(stage='test-sandbox', ok=False, error=str(e)[-2000:])
            self.log_check(res)
            return f'The test sandbox failed to start: {str(e)[-1500:]}'
        lines = st.strip().splitlines()
        head = lines[-1] if lines else ''
        dirty = lines[:-1]
        # user 2026-12-01: don't fixate on tests -- the suite must run offline to completion; failures are recorded
        ok = not timed_out and not dirty and head.startswith(self.sha[:12]) and rc not in (126, 127)
        res.update(stage='test', ok=ok, rc=rc, timed_out=timed_out, test_seconds=secs, dirty=dirty, head=head,
                   tail=out[-4000:])
        self.log_check(res)
        msg = [f'Build: ok ({res["build_seconds"]} s). test.sh: exit {rc}{" (timed out)" if timed_out else ""} '
               f'after {secs} s on {TEST_CPUS} CPUs, offline.']
        if dirty:
            msg.append('`git status --porcelain` in the built image is not empty (keep build outputs git-ignored or '
                       'outside /app):\n' + '\n'.join(dirty))
        if not head.startswith(self.sha[:12]):
            msg.append(f'HEAD in the image is {head!r}, not the pinned commit.')
        msg.append('Output tail:\n' + out[-3000:])
        if ok:
            self.release_passed(keep=key)
            self.passed = {'hash': h, 'key': key, 'rootfs': rootfs, 'meta': meta, 'pin': pin, 'result': res,
                           'ctx': str(ctx)}
            msg.insert(0, 'check_env PASSED.')
        else:
            self.unpin(key, pin)
            msg.insert(0, 'check_env FAILED.')
        return '\n'.join(msg)

    def unpin(self, key, pin):
        """Unpin a check image and delete it unless the passing check still uses it (images are not reused)."""
        self.store.unmark_in_use(self.store.image_dir(key), pin)
        if not (self.passed and self.passed['key'] == key):
            drop_dir(self.store.image_dir(key))

    def release_passed(self, keep=None):
        if self.passed:
            p, self.passed = self.passed, None
            self.store.unmark_in_use(self.store.image_dir(p['key']), p['pin'])
            if p['key'] != keep:
                drop_dir(self.store.image_dir(p['key']))
            shutil.rmtree(p['ctx'], ignore_errors=True)

    def log_check(self, res):
        with open(self.out / 'checks.jsonl', 'a') as f:
            f.write(json.dumps(res) + '\n')

    async def reminder(self, left):
        if self.passed is None:
            rc, _, _ = await self.box.exec('test -f /env/Dockerfile -a -f /env/test.sh', timeout=30, cwd='/')
            what = ('/env has not passed check_env yet' if rc == 0 else '/env/Dockerfile and /env/test.sh are not written yet')
            return (f'{left} commands left and {what}: write them and call check_env now; if the environment cannot be '
                    'made to work, write survey.json with a "reject" verdict and submit')
        rc, _, _ = await self.box.exec('test -f /env/survey.json', timeout=30, cwd='/')
        if rc != 0:
            return f'{left} commands left and /env/survey.json is not written yet: write it and submit soon'
        return None

    async def submit(self, args):
        ctx = Path(tempfile.mkdtemp(prefix='dsw-sub-'))
        try:
            await self.box.export_dir('/env', ctx)
        except (FileNotFoundError, ValueError) as e:
            return f'submit: {e}'
        try:
            survey = json.loads((ctx / 'survey.json').read_text())
        except (OSError, ValueError) as e:
            return f'/env/survey.json is missing or not valid JSON: {e}'
        problems = validate(survey)
        if problems:
            return 'survey.json problems:\n- ' + '\n- '.join(problems)
        if survey['verdict'] == 'good':
            if not self.passed:
                return 'A "good" verdict needs a passing check_env first.'
            if env_hash(ctx) != self.passed['hash']:
                return '/env changed since the last passing check_env: run check_env again (or restore it).'
        return Done({'survey': survey, 'env_dir': str(ctx)}, 'Submitted. Thank you.')

    async def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rec = {'repo': self.repo, 'sha': self.sha, 'spec': self.spec, 'start': t0}
        _, rootfs, meta = await base_image(self.store, BASE_REF)
        try:
            async with Box(self.store, rootfs, meta.env, internet=True) as self.box:
                rc, out, _ = await self.box.exec(header(self.repo, self.sha).split('\n')[1].removeprefix('RUN ') +
                                                 ' && mkdir -p /env', timeout=900, cwd='/')
                if rc != 0:
                    rec.update(status='clone_failed', error=out[-2000:], seconds=round(time.time() - t0))
                    write_json(self.out / 'record.json', rec)
                    return rec
                tools = [BASH_TOOL,
                         tool('check_env', 'Build /env/Dockerfile exactly as the pipeline will (network at build time '
                                           'only) and run /env/test.sh offline in a fresh sandbox from that image. '
                                           'Returns the build and test results.'),
                         tool('submit', 'Submit /env/Dockerfile, /env/test.sh and /env/survey.json as final.')]
                sess = Session(self.endpoint, f'survey-{slug(self.repo)}', tools,
                               {'bash': bash_handler(self.box), 'check_env': self.check_env, 'submit': self.submit},
                               FINISH, MAX_COMMANDS, log_dir=self.out, reminder=self.reminder)
                system = SYSTEM.replace('{header}', '\n'.join('     ' + x for x in header(self.repo, self.sha).split('\n')))
                user = USER.format(repo=self.repo, url=f'https://github.com/{self.repo}', sha=self.sha,
                                   branch=self.spec.get('branch', ''), language=self.spec.get('language', ''),
                                   stars=self.spec.get('stars', ''), description=self.spec.get('description', ''))
                await sess.run([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
                sess.save(self.out / 'session.json')
                rec.update(session=sess.record(), checks=self.checks)
                if sess.end_reason != 'submitted':
                    rec['status'] = sess.end_reason
                else:
                    survey, env_dir = sess.result['survey'], Path(sess.result['env_dir'])
                    shutil.copytree(env_dir, self.out / 'env', dirs_exist_ok=True)
                    write_json(self.out / 'survey.json', survey)
                    rec['verdict'] = survey['verdict']
                    rec['status'] = 'good' if survey['verdict'] == 'good' else 'reject'
                    if survey['verdict'] == 'good':
                        ref = env_ref(self.repo, self.sha)
                        p = self.passed
                        async with self.sems['publish']:
                            sqfs = await asyncio.to_thread(
                                publish_base, p['rootfs'], p['meta'], ref,
                                {'repo': self.repo, 'sha': self.sha, 'dockerfile': (env_dir / 'Dockerfile').read_text(),
                                 'test_sh': (env_dir / 'test.sh').read_text(), 'check': p['result']},
                                Path(os.environ.get('TMPDIR', '/tmp')) / 'dsw-publish')
                        rec.update(env_ref=ref, sqfs=str(sqfs), check=p['result'])
        except Exception as e:  # noqa: BLE001
            rec.update(status='error', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-4000:])
        finally:
            self.release_passed()
        rec['seconds'] = round(time.time() - t0)
        write_json(self.out / 'record.json', rec)
        return rec


def validate(s):
    p = []
    if s.get('verdict') not in ('good', 'reject'):
        p.append('verdict must be "good" or "reject"')
    for k in ('reason', 'summary'):
        if not isinstance(s.get(k), str) or not s[k].strip():
            p.append(f'{k} must be a non-empty string')
    if s.get('verdict') == 'reject':
        return p
    if s.get('project_kind') not in PROJECT_KINDS:
        p.append(f'project_kind must be one of {PROJECT_KINDS}')
    subs = s.get('subsystems')
    if not isinstance(subs, list) or not 6 <= len(subs) <= 20:
        p.append('subsystems must be a list of 6 to 20 entries')
    else:
        for i, x in enumerate(subs):
            if not isinstance(x, dict) or not all(isinstance(x.get(k), str) and x[k].strip()
                                                  for k in ('name', 'public_surface', 'room_to_grow')):
                p.append(f'subsystems[{i}] needs non-empty name, public_surface and room_to_grow')
            elif not isinstance(x.get('change_kinds'), list) or not set(x['change_kinds']) <= set(CHANGE_KINDS) \
                    or not x['change_kinds']:
                p.append(f'subsystems[{i}].change_kinds must be a non-empty subset of {CHANGE_KINDS}')
    if not isinstance(s.get('conventions'), dict):
        p.append('conventions must be an object')
    if not isinstance(s.get('tests'), dict):
        p.append('tests must be an object')
    return p


# ------------------------------------------------------------------------------------------------------- driver
def prepare(a):
    """Pick pool rows and pin each repo's default-branch HEAD (GitHub API via gh) -> <round>/specs.jsonl."""
    d = ROUNDS / a.round
    d.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.pool)))
    excluded = deepswe_repos()
    rows = [r for r in rows if r['repo'].lower() not in excluded]
    if a.repos:
        want = {x.strip().lower() for x in a.repos.split(',')}
        rows = [r for r in rows if r['repo'].lower() in want]
    elif a.n:
        random.Random(a.seed).shuffle(rows)
        rows = rows[:a.n]
    specs = []
    for r in rows:
        branch = r.get('default_branch') or 'HEAD'
        q = subprocess.run(['gh', 'api', f'repos/{r["repo"]}/commits/{branch}', '--jq', '.sha'], capture_output=True,
                           text=True)
        sha = q.stdout.strip()
        if q.returncode != 0 or not re.fullmatch(r'[0-9a-f]{40}', sha):
            print(f'skip {r["repo"]}: cannot resolve {branch}: {q.stderr.strip()[:200]}', file=sys.stderr)
            continue
        specs.append({'repo': r['repo'], 'sha': sha, 'branch': branch, 'language': r.get('language', ''),
                      'stars': r.get('stars', ''), 'kind': r.get('kind', ''), 'description': (r.get('description') or '')[:300]})
    with open(d / 'specs.jsonl', 'w') as f:
        for s in specs:
            f.write(json.dumps(s) + '\n')
    print(f'{len(specs)} specs -> {d / "specs.jsonl"}')


async def run_round(a):
    from harbor_ns.cli import default_store
    from task_synthesis.pipeline.llm import Endpoint, wait_healthy
    d = ROUNDS / a.round
    specs = [json.loads(x) for x in open(d / 'specs.jsonl')]
    todo = [s for s in specs if not (d / 'work' / slug(s['repo']) / 'record.json').exists()]
    print(f'{len(todo)} of {len(specs)} repos to survey', flush=True)
    await wait_healthy(a.gen)
    endpoint = Endpoint(a.gen, max_in_flight=max(4, a.concurrency * 2))
    store = default_store()
    sems = {'build': asyncio.Semaphore(a.build_parallel), 'test': asyncio.Semaphore(a.test_parallel),
            'publish': asyncio.Semaphore(2)}
    allowed = sorted(os.sched_getaffinity(0))
    counter = iter(range(10 ** 9))
    adm = Admission(endpoint, d, a.target_inflight)

    async def one(spec):
        k = next(counter)
        cores = ','.join(str(allowed[(2 * k + i) % len(allowed)]) for i in range(2))
        rec = await RepoSurvey(d, spec, endpoint, store, sems, cores).run()
        print(f'[survey] {spec["repo"]}: {rec.get("status")} ({rec.get("seconds")} s)', flush=True)

    await run_queue(todo, lambda s: d / 'work' / slug(s['repo']), one, a.concurrency, adm, a.run_id, a.shard + a.shard_offset)
    if a.shard == 0:
        report(a)


async def republish(a):
    """Good surveys whose publish failed (status error, env/ + survey.json saved): rebuild env/Dockerfile and publish."""
    from harbor_ns.cli import default_store
    d = ROUNDS / a.round
    store = default_store()
    sem = asyncio.Semaphore(a.parallel)
    work = Path(os.environ.get('TMPDIR', '/tmp')) / 'dsw-republish'

    async def one(p):
        rec = read_json(p)
        sv = read_json(p.parent / 'survey.json')
        env = p.parent / 'env'
        if not rec or rec.get('status') != 'error' or not sv or sv.get('verdict') != 'good' or not (env / 'Dockerfile').exists():
            return
        async with sem:
            ctx = Path(tempfile.mkdtemp(prefix='dsw-rep-'))
            shutil.copytree(env, ctx, dirs_exist_ok=True)
            (ctx / 'survey.json').unlink(missing_ok=True)
            pin = f'dsw-rep-{os.getpid()}-{secrets.token_hex(4)}'
            try:
                key, rootfs, meta = await asyncio.wait_for(
                    store.build_pinned(ctx, label=f'dswenv-{slug(rec["repo"])}', token=pin), BUILD_TIMEOUT)
                ref = env_ref(rec['repo'], rec['sha'])
                sqfs = await asyncio.to_thread(
                    publish_base, rootfs, meta, ref,
                    {'repo': rec['repo'], 'sha': rec['sha'], 'dockerfile': (env / 'Dockerfile').read_text(),
                     'test_sh': (env / 'test.sh').read_text(), 'republished': True}, work)
                store.unmark_in_use(store.image_dir(key), pin)
                drop_dir(store.image_dir(key))
                rec.update(status='good', verdict='good', env_ref=ref, sqfs=str(sqfs), republished=time.time(),
                           publish_error=rec.pop('error', None))
                rec.pop('trace', None)
                write_json(p, rec)
                print(f'[republish] {rec["repo"]}: ok', flush=True)
            except Exception as e:  # noqa: BLE001
                print(f'[republish] {rec["repo"]}: {type(e).__name__}: {str(e)[-300:]}', flush=True)
            finally:
                shutil.rmtree(ctx, ignore_errors=True)

    await asyncio.gather(*(one(p) for p in sorted((d / 'work').glob('*/record.json'))))


def report(a):
    d = ROUNDS / a.round
    recs = [read_json(p) for p in sorted((d / 'work').glob('*/record.json'))]
    recs = [r for r in recs if r]
    from collections import Counter
    st = Counter(r.get('status') for r in recs)
    sess = [r['session'] for r in recs if r.get('session')]
    summary = {'repos': len(recs), 'status': dict(st),
               'completion_tokens': sum(s['completion'] for s in sess),
               'warned': sum(s['warned_at'] is not None for s in sess),
               'context_exhausted': st.get('context_exhausted', 0),
               'median_commands': sorted(s['commands'] for s in sess)[len(sess) // 2] if sess else None,
               'median_seconds': sorted(r['seconds'] for r in recs if r.get('seconds'))[len(recs) // 2] if recs else None}
    write_json(d / 'summary.json', summary)
    print(json.dumps(summary, indent=1))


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
    args = (f'{a.round} --gen {a.gen} --concurrency {a.concurrency} --build-parallel {a.build_parallel} '
            f'--test-parallel {a.test_parallel} --target-inflight {a.target_inflight} --run-id {run_id} --shard $(Process) --shard-offset {a.shard_offset}')
    sub = d / 'job.sub'
    sub.write_text(f'''universe = vanilla
executable = /bin/bash
arguments = "-c 'export HARBOR_NS_LOCAL=$_CONDOR_SCRATCH_DIR/harbor_ns TMPDIR=$_CONDOR_SCRATCH_DIR/tmp; mkdir -p $_CONDOR_SCRATCH_DIR/tmp; exec {PYTHON} -u -m task_synthesis.deepswe.survey run {args}'"
initialdir = {code}
output = {d}/job.$(Cluster).$(Process).out
error = {d}/job.$(Cluster).$(Process).err
log = {d}/job.condor.log
request_cpus = {a.cpus}
request_memory = {a.memory_gib * 1024}
request_disk = {a.disk_gib}G
+JobBatchName = "deepswe-survey-{a.round}"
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
    p = sub.add_parser('prepare')
    p.add_argument('round')
    p.add_argument('--pool', required=True)
    p.add_argument('--n', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--repos', default='')
    for op in ('run', 'submit'):
        s = sub.add_parser(op)
        s.add_argument('round')
        s.add_argument('--gen', default='m5ds-abdec')
        s.add_argument('--concurrency', type=int, default=24)
        s.add_argument('--build-parallel', type=int, default=12)
        s.add_argument('--test-parallel', type=int, default=12)
        s.add_argument('--target-inflight', type=int, default=1200)
        if op == 'run':
            s.add_argument('--run-id', default='manual')
            s.add_argument('--shard', type=int, default=0)
            s.add_argument('--shard-offset', type=int, default=0)
        if op == 'submit':
            s.add_argument('--jobs', type=int, default=1)
            s.add_argument('--run-id', default='', help='join this running run (adds shards to its queue)')
            s.add_argument('--shard-offset', type=int, default=0)
            s.add_argument('--cpus', type=int, default=48)
            s.add_argument('--memory-gib', type=int, default=192)
            s.add_argument('--disk-gib', type=int, default=600)
            s.add_argument('--bid', type=int, default=35)
    r = sub.add_parser('report')
    r.add_argument('round')
    rp = sub.add_parser('republish')
    rp.add_argument('round')
    rp.add_argument('--parallel', type=int, default=4)
    a = ap.parse_args()
    if a.op == 'prepare':
        prepare(a)
    elif a.op == 'run':
        asyncio.run(run_round(a))
    elif a.op == 'submit':
        submit(a)
    elif a.op == 'republish':
        asyncio.run(republish(a))
    else:
        report(a)


if __name__ == '__main__':
    main()
