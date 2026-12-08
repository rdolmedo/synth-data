"""Stage B of the SWE-bench Science pipeline: one agentic DeepSeek session per selected repo builds its environment.

The session explores the repo at a pinned commit and
  1. writes the repo's environment: /env/Dockerfile (FROM the shared base, the repo at that commit in /app/source,
     installed EDITABLE so source edits take effect; dependencies installed with network at build time only),
     /env/test.sh (the existing test suite, offline, 2 CPUs), /env/rebuild.sh (offline: make edits to compiled code
     take effect; `true` for pure Python) and /env/import.txt (the top-level import name),
  2. verifies it with check_env (the real build, then the import, rebuild.sh and test.sh offline in a fresh sandbox),
  3. submits /env/survey.json: a verdict, what the library is, and its main scientific workflows.
A good repo's verified environment is published as a shared base (local/swescienv-<repo>:<sha12>); task workspaces
are thin layers on it (the bug re-introduced, task materials added, history reset to one baseline commit).

  python -m task_synthesis.swesci.survey prepare <round> --specs specs.jsonl   # {"repo", "sha", ...} per line
  python -m task_synthesis.swesci.survey submit <round> --gen sbp-analysis-b [--concurrency 24]   # CPU job
  python -m task_synthesis.swesci.survey run <round> ...                                          # inside the job
  python -m task_synthesis.swesci.survey report <round>
"""
import argparse
import asyncio
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

from task_synthesis.pipeline.check import drop_dir

from task_synthesis.deepswe.agent import BASH_TOOL, Box, Done, Session, base_image, tool
from task_synthesis.deepswe.common import (BASE_REF, Admission, claim, publish_base, read_json, run_queue, slug,
                                           write_json)
from task_synthesis.deepswe.agent import OUTPUT_CHARS
from task_synthesis.pipeline.explore import clip_output

from .common import ROOT, bench_repos

SRC = '/app/source'


def env_ref(repo, sha):
    name = re.sub(r'[^a-z0-9]+', '-', repo.lower()).strip('-')
    return f'local/swescienv-{name}:{sha[:12]}'


def bash_handler(box, output_chars=OUTPUT_CHARS, cwd=SRC):
    async def run(args):
        cmd = args.get('command')
        if not isinstance(cmd, str) or not cmd.strip():
            return 'bash needs a non-empty "command" string.'
        rc, out, timed_out = await box.exec(cmd, cwd=cwd)
        status = f'exit code {rc}' + (' (timed out after 600 s)' if timed_out else '')
        out = clip_output(out, output_chars)
        return f'[{status}]\n{out}' if out.strip() else f'[{status}]\n(no output)'
    return run

ROUNDS = ROOT / 'survey'
BUILD_TIMEOUT = 2400      # s: dependency installs (npm, cargo, pip with native builds) on 2 build CPUs
TEST_TIMEOUT = 1200       # s: test.sh must finish within 20 min on 2 CPUs
MAX_CHECKS = 8
MAX_COMMANDS = 150
TEST_CPUS = 2

SYSTEM = f"""You are preparing a real scientific software library for a task-synthesis pipeline. Later, engineers will
diagnose and repair scientific bugs in this library, working OFFLINE in a sandbox built from the environment you write
now: they will edit files under {SRC}, rebuild if needed, and run the library and its tests. Your job has three parts.

1. Environment. Write /env/Dockerfile, /env/test.sh, /env/rebuild.sh and /env/import.txt.
   - The Dockerfile must start with exactly these lines (the repository at the pinned commit in {SRC}):
{{header}}
     After them, install the library EDITABLE from {SRC} (e.g. `uv pip install --system --break-system-packages -e .`
     or `pip install --no-build-isolation -e .`, with its runtime, test and build dependencies) so that editing a
     source file under {SRC} changes what `import <package>` runs, without reinstalling. System packages come from apt
     (compilers, gfortran, BLAS/LAPACK, HDF5, NetCDF, GDAL, FFTW, ... as needed). Network is available only while the
     image builds: download or cache everything the library and its tests need offline (data files the test suite
     fetches lazily, pooch/astropy caches, model files), when that is feasible. Keep {SRC} a clean checkout:
     `git status --porcelain` in the built image must be empty, so build outputs must be git-ignored (use the
     project's own ignore rules; put venvs and caches outside {SRC}). Do not COPY anything into the image.
   - The base image ({BASE_REF}, Ubuntu 24.04) has Python 3.12 + uv + pytest, build-essential, cmake, git, jq,
     ripgrep (also Go, Node, Rust). If the library needs another Python, use `uv python install` and make it the
     default `python`/`python3` on PATH.
   - /env/rebuild.sh, run from {SRC} OFFLINE, makes edits to compiled code (C/C++/Cython/Fortran extensions) take
     effect (e.g. an offline `pip install --no-build-isolation --no-deps -e .` or `python setup.py build_ext
     --inplace`); for pure-Python libraries it is just `true`.
   - /env/import.txt holds the top-level import name of the library (e.g. `mypkg`).
   - /env/test.sh runs the project's existing test suite (or, for a very large suite, a broad representative part of
     it) from {SRC}, OFFLINE, on {TEST_CPUS} CPUs and 8 GB, in under 15 minutes, and prints the runner's summary line.
     It does not have to exit 0: some failing tests at this commit are fine (record the counts in survey.json). Do not
     spend long on individual tests; deselect only tests that hang or need the network, GPUs or external services.
   - Call check_env to build the image exactly as the pipeline will and, offline in a fresh sandbox, import the
     library (it must resolve to {SRC}), run rebuild.sh, then test.sh. It passes when the image builds, {SRC} is a
     clean checkout at the pinned commit, the import resolves under {SRC}, rebuild.sh exits 0, and test.sh runs to
     completion (most tests passing). Fix and re-check until it passes (at most {MAX_CHECKS} checks).

2. Survey. Read the code until you understand what the library computes, then write /env/survey.json (schema below):
   what the library is, its scientific field, and its main scientific workflows (3 to 12): what users compute with
   it, through which public API, and in which modules the computation lives.

3. Verdict. "good" if the library can be built, imported editable and tested offline. "reject" (with a reason) if it
   cannot, e.g. it needs a GPU or external services for its core, it is a thin wrapper around a closed binary, or the
   environment cannot be made to work. A reject needs no passing check_env.

survey.json schema:
{{
  "verdict": "good" | "reject",
  "reason": "one or two sentences",
  "summary": "what the library is and computes, 2-4 sentences",
  "field": "scientific field, e.g. computational chemistry",
  "language": "primary language (and compiled parts, if any)",
  "compiled": true | false,
  "workflows": [{{"name": "...", "modules": ["path/inside/source", ...], "public_api": "what users call",
    "what": "the scientific computation and its key conventions (units, frames, formats)"}}, ...],
  "tests": {{"passed": int, "failed": int, "skipped": int, "seconds": int, "deselected": ["test or pattern: reason"]}}
}}

Workflow (in this order):
  a. Look at how the project builds and runs its tests (README, CI config, pyproject/setup files): 10-20 commands.
  b. Write the four /env files and call check_env EARLY (the environment should take well under half your
     commands). check_env is the real offline test: do not reproduce offline builds by hand in your sandbox. Iterate
     on its errors. If the environment cannot be made to pass within {MAX_CHECKS} checks (or about 80 commands),
     submit a "reject" with the reason.
  c. Survey the code (what it computes, its workflows, conventions).
  d. Write /env/survey.json and call submit.

You have one context window of about 131k tokens and up to {MAX_COMMANDS} commands; long command output is cut, so
read files in ranges and search with rg."""

USER = """Repository: {repo} ({url})
Pinned commit: {sha}{date_line}
Primary language (GitHub): {language}; stars: {stars}; field: {field}; description: {description}

The repository is already checked out at the pinned commit in """ + SRC + """, and the sandbox has network access
(through a proxy) for exploring and trying installs. Start by looking around."""

FINISH = ('make sure /env/Dockerfile, /env/test.sh, /env/rebuild.sh, /env/import.txt and /env/survey.json are written '
          '(check_env must pass for a "good" verdict), then call submit.')


def test_passed(tail):
    """Passing-test count from a pytest-style summary line in the test output tail (None when there is none)."""
    m = re.findall(r'(\d+) passed', tail or '')
    return int(m[-1]) if m else None


def test_bad(tail):
    """Failed + error count on the last pytest-style summary line that has a passing count (0 when none)."""
    lines = [x for x in (tail or '').splitlines() if re.search(r'\d+ passed', x)]
    return sum(int(n) for n in re.findall(r'(\d+) (?:failed|errors?)\b', lines[-1])) if lines else 0


def work_name(spec):
    """A survey's directory in its round: the repo slug, or slug-sha12 when the round has several snapshots of the
    repo (prepare sets 'work')."""
    return spec.get('work') or slug(spec['repo'])


def good_parents():
    """Verified environments of every survey round (smoke/s0 excluded): repo -> [{'dir', 'rec', 'date'}]."""
    out = {}
    for rd in sorted(ROUNDS.iterdir()) if ROUNDS.exists() else []:
        if not rd.is_dir() or rd.name.startswith(('smoke', 's0')):
            continue
        for p in sorted((rd / 'work').glob('*/record.json')):
            r = read_json(p)
            if r and r.get('status') == 'good' and r.get('env_ref') and (p.parent / 'env' / 'Dockerfile').exists():
                out.setdefault(r['repo'], []).append({'dir': str(p.parent), 'rec': r,
                                                      'date': r.get('spec', {}).get('date', '')})
    return out


def nearest_parent(parents, spec):
    """The verified environment of this repo whose snapshot date is closest to the spec's (none at the same sha)."""
    from datetime import datetime
    cands = [p for p in parents.get(spec['repo'], []) if p['rec']['sha'] != spec['sha']]
    if not cands:
        return None

    def ts(x):
        try:
            return datetime.fromisoformat(x.replace('Z', '+00:00')).timestamp()
        except ValueError:
            return 0.0
    t = ts(spec.get('date', ''))
    return min(cands, key=lambda p: abs(ts(p['date']) - t))


def header(repo, sha):
    return (f'FROM {BASE_REF}\n'
            f'RUN git init -q {SRC} && cd {SRC} && git remote add origin https://github.com/{repo}.git && '
            f'git fetch -q --depth 1 origin {sha} && git checkout -q FETCH_HEAD\n'
            f'WORKDIR {SRC}')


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
        self.out = rnd / 'work' / work_name(spec)
        self.checks, self.passed = 0, None   # passed: {'hash', 'key', 'rootfs', 'meta', 'pin', 'result'}
        self.cores = cores

    async def check_env(self, args):
        if self.checks >= MAX_CHECKS:
            return f'No checks left ({MAX_CHECKS} used). Submit what you have (a reject if the environment never passed).'
        self.checks += 1
        ctx = Path(tempfile.mkdtemp(prefix='ssc-env-'))
        try:
            files = await self.box.export_dir('/env', ctx)
        except (FileNotFoundError, ValueError) as e:
            return f'check_env: {e}'
        (ctx / 'survey.json').unlink(missing_ok=True)
        df = ctx / 'Dockerfile'
        missing = [f for f in ('Dockerfile', 'test.sh', 'rebuild.sh', 'import.txt') if not (ctx / f).exists()]
        if missing:
            return 'check_env needs ' + ', '.join('/env/' + f for f in missing) + '.'
        imp = (ctx / 'import.txt').read_text().strip().split()[0] if (ctx / 'import.txt').read_text().strip() else ''
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*', imp):
            return '/env/import.txt must hold the top-level import name (e.g. mypkg).'
        want = header(self.repo, self.sha)
        if not df.read_text().startswith(want):
            return f'/env/Dockerfile must start with exactly these lines:\n{want}'
        return await self.build_and_test(ctx, imp, files)

    async def build_and_test(self, ctx, imp, files=None, test_env=''):
        """Build ctx (the /env files) and check it offline: import, rebuild.sh, clean tree, test.sh. On success
        self.passed holds the pinned image."""
        h = env_hash(ctx)
        res = {'check': self.checks, 'hash': h, 'files': files, 'time': time.time()}
        pin = f'ssc-env-{os.getpid()}-{secrets.token_hex(4)}'
        t0 = time.time()
        async with self.sems['build']:
            try:
                key, rootfs, meta = await asyncio.wait_for(
                    self.store.build_pinned(ctx, label=f'swescienv-{slug(self.repo)}', token=pin), BUILD_TIMEOUT)
            except Exception as e:  # noqa: BLE001
                res.update(stage='build', ok=False, seconds=round(time.time() - t0), error=str(e)[-3000:])
                self.log_check(res)
                return f'The image build failed after {res["seconds"]} s:\n{str(e)[-3000:]}'
        res['build_seconds'] = round(time.time() - t0)
        try:
            async with self.sems['test']:
                async with Box(self.store, rootfs, meta.env, internet=False, binds=[(str(ctx), '/env')],
                               hostname='check') as tb:
                    rc0, st, _ = await tb.exec('git status --porcelain | head -20; git rev-parse HEAD', timeout=120,
                                               cwd=SRC)
                    rci, imp_out, _ = await tb.exec(
                        f'cd /tmp && python -c "import {imp}, os; print(os.path.realpath({imp}.__file__))"',
                        timeout=600, cwd='/tmp')
                    rcb, reb_out, reb_to = await tb.exec(f'timeout 1200 taskset -c {self.cores} bash /env/rebuild.sh',
                                                         timeout=1300, cwd=SRC)
                    rc1, st2, _ = await tb.exec('git status --porcelain | head -20', timeout=120, cwd=SRC)
                    t1 = time.time()
                    rc, out, timed_out = await tb.exec(
                        f'export GOMAXPROCS={TEST_CPUS} CARGO_BUILD_JOBS={TEST_CPUS} JEST_WORKERS={TEST_CPUS} {test_env}; '
                        f'timeout {TEST_TIMEOUT} taskset -c {self.cores} bash /env/test.sh', timeout=TEST_TIMEOUT + 120,
                        cwd=SRC)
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
        imp_lines = imp_out.split('\n[stderr]')[0].strip().splitlines()   # stdout only: empty when the import printed
        imp_path = imp_lines[-1] if imp_lines else ''                       # nothing (failed), not an IndexError
        imp_ok = rci == 0 and imp_path.startswith(SRC + '/')
        reb_ok = rcb == 0 and not reb_to
        dirty_after = [x for x in st2.strip().splitlines() if x.strip()]
        ok = not timed_out and not dirty and head.startswith(self.sha[:12]) and rc not in (126, 127) and imp_ok and \
            reb_ok and not dirty_after
        res.update(stage='test', ok=ok, rc=rc, timed_out=timed_out, test_seconds=secs, dirty=dirty, head=head,
                   import_path=imp_path, import_ok=imp_ok, rebuild_rc=rcb, dirty_after_rebuild=dirty_after,
                   tail=out[-4000:])
        self.log_check(res)
        msg = [f'Build: ok ({res["build_seconds"]} s). test.sh: exit {rc}{" (timed out)" if timed_out else ""} '
               f'after {secs} s on {TEST_CPUS} CPUs, offline.']
        if dirty:
            msg.append('`git status --porcelain` in the built image is not empty (keep build outputs git-ignored or '
                       'outside /app):\n' + '\n'.join(dirty))
        if not head.startswith(self.sha[:12]):
            msg.append(f'HEAD in the image is {head!r}, not the pinned commit.')
        if not imp_ok:
            msg.append(f'`import {imp}` (from /tmp) must resolve to a file under {SRC} (an editable install); got '
                       f'exit {rci}:\n' + imp_out[-1500:])
        if not reb_ok:
            msg.append(f'rebuild.sh failed offline (exit {rcb}{", timed out" if reb_to else ""}):\n' + reb_out[-1500:])
        if dirty_after:
            msg.append('rebuild.sh left changes in `git status --porcelain` (build outputs must be git-ignored):\n' +
                       '\n'.join(dirty_after[:20]))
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
            rc, _, _ = await self.box.exec('test -f /env/Dockerfile -a -f /env/test.sh -a -f /env/rebuild.sh -a -f '
                                           '/env/import.txt', timeout=30, cwd='/')
            what = ('/env has not passed check_env yet' if rc == 0 else 'the /env files are not all written yet')
            return (f'{left} commands left and {what}: write them and call check_env now; if the environment cannot be '
                    'made to work, write survey.json with a "reject" verdict and submit')
        rc, _, _ = await self.box.exec('test -f /env/survey.json', timeout=30, cwd='/')
        if rc != 0:
            return f'{left} commands left and /env/survey.json is not written yet: write it and submit soon'
        return None

    async def submit(self, args):
        ctx = Path(tempfile.mkdtemp(prefix='ssc-sub-'))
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

    async def publish(self, env_dir, survey, extra):
        ref = env_ref(self.repo, self.sha)
        p = self.passed
        async with self.sems['publish']:
            sqfs = await asyncio.to_thread(
                publish_base, p['rootfs'], p['meta'], ref,
                {'repo': self.repo, 'sha': self.sha, 'dockerfile': (env_dir / 'Dockerfile').read_text(),
                 'test_sh': (env_dir / 'test.sh').read_text(), 'rebuild_sh': (env_dir / 'rebuild.sh').read_text(),
                 'check': p['result'], **extra},
                Path(os.environ.get('TMPDIR', '/tmp')) / 'ssc-publish')
        return {'env_ref': ref, 'sqfs': str(sqfs), 'check': p['result']}

    async def derive(self, parent):
        """No-LLM environment for another snapshot of an already-surveyed repo: the parent's /env files with the
        Dockerfile header moved to this commit, built and checked exactly as check_env does. Writes record.json on
        success, derive.json (the failure, for the agentic survey's hint) otherwise."""
        self.out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        pdir, prec = Path(parent['dir']), parent['rec']
        ctx = Path(tempfile.mkdtemp(prefix='ssc-der-'))
        info = {'parent': str(pdir), 'parent_sha': prec['sha'], 'parent_date': prec.get('spec', {}).get('date', '')}
        try:
            shutil.copytree(pdir / 'env', ctx, dirs_exist_ok=True)
            (ctx / 'survey.json').unlink(missing_ok=True)
            df = ctx / 'Dockerfile'
            old = header(prec['repo'], prec['sha'])
            txt = df.read_text()
            if not txt.startswith(old):
                raise ValueError('parent Dockerfile does not start with its header')
            df.write_text(header(self.repo, self.sha) + txt[len(old):])
            imp = (ctx / 'import.txt').read_text().strip().split()[0]
            # a pre-fix snapshot often has a test module that errors at collection (the bug state itself, or code
            # the suite expects later): run the rest of the suite instead of letting pytest abort it
            msg = await self.build_and_test(ctx, imp, sorted(str(x.relative_to(ctx)) for x in ctx.rglob('*')),
                                            test_env="PYTEST_ADDOPTS='--continue-on-collection-errors'")
            if self.passed is not None:
                # no agent reads the test output here: the suite must still run about as well as at the parent
                tail = self.passed['result'].get('tail', '')
                got, want = test_passed(tail), test_passed(prec.get('check', {}).get('tail', ''))
                # modules missing here but not at the parent: a dependency this snapshot needs, not the bug state
                missing = sorted(set(re.findall(r"No module named '([^']+)'", tail))
                                 - set(re.findall(r"No module named '([^']+)'", prec.get('check', {}).get('tail', ''))))
                # an older snapshot can have a much smaller suite: a high pass rate also shows a working env
                healthy = got is not None and (got >= 0.25 * want or (got >= 10 and got / (got + test_bad(tail)) >= 0.75))
                if want and (not healthy or 'Interrupted:' in tail or missing):
                    msg = (f'check_env FAILED (derive): the test suite ran {got} passing tests here vs {want} at the '
                           f'parent commit' + (f', and it misses module(s) {", ".join(missing[:5])}' if missing else '')
                           + '.\n' + msg)
                    self.release_passed()
            info.update(ok=self.passed is not None, seconds=round(time.time() - t0), message=msg[-6000:])
            if self.passed is None:
                write_json(self.out / 'derive.json', info)
                return None
            shutil.copytree(ctx, self.out / 'env', dirs_exist_ok=True)
            survey = read_json(pdir / 'survey.json', {})
            write_json(self.out / 'survey.json', survey)
            rec = {'repo': self.repo, 'sha': self.sha, 'spec': self.spec, 'start': t0, 'status': 'good',
                   'verdict': 'good', 'derived_from': str(pdir), 'checks': 1}
            rec.update(await self.publish(ctx, survey, {'derived_from': prec['sha']}))
            rec['seconds'] = round(time.time() - t0)
            write_json(self.out / 'record.json', rec)
            return rec
        except Exception as e:  # noqa: BLE001
            info.update(ok=False, seconds=round(time.time() - t0), error=f'{type(e).__name__}: {e}'[-3000:])
            write_json(self.out / 'derive.json', info)
            return None
        finally:
            self.release_passed()
            shutil.rmtree(ctx, ignore_errors=True)

    def hint(self):
        """The failed derive attempt, as a starting point for the agentic survey."""
        der = read_json(self.out / 'derive.json')
        if not der:
            return ''
        env = Path(der['parent']) / 'env'
        files = []
        for f in ('Dockerfile', 'rebuild.sh', 'test.sh', 'import.txt'):
            if (env / f).exists():
                files.append(f'--- {f}\n' + (env / f).read_text()[:4000])
        why = der.get('error') or der.get('message', '')
        return (f'\n\nA verified environment for this repository at another commit ({der["parent_sha"][:12]}, '
                f'{der.get("parent_date", "")[:10]}) is below. Reusing it unchanged at this commit failed:\n'
                f'{why[-2500:]}\nAdapt it (start from it rather than from scratch):\n' + '\n'.join(files))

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
                bash = dict(BASH_TOOL, function=dict(BASH_TOOL['function'], description=BASH_TOOL['function'][
                    'description'].replace('cwd /app, the repository', f'cwd {SRC}, the repository')))
                tools = [bash,
                         tool('check_env', 'Build /env/Dockerfile exactly as the pipeline will (network at build time '
                                           'only), then offline in a fresh sandbox import the library, run '
                                           '/env/rebuild.sh and /env/test.sh. Returns the results.'),
                         tool('submit', 'Submit the /env files and /env/survey.json as final.')]
                sess = Session(self.endpoint, f'ssc-survey-{slug(self.repo)}', tools,
                               {'bash': bash_handler(self.box), 'check_env': self.check_env, 'submit': self.submit},
                               FINISH, MAX_COMMANDS, log_dir=self.out, reminder=self.reminder)
                system = SYSTEM.replace('{header}', '\n'.join('     ' + x for x in header(self.repo, self.sha).split('\n')))
                date = self.spec.get('date', '')
                date_line = (f' (committed {date[:10]}: a historical snapshot. Install the library\'s dependencies at '
                             f'versions it worked with at that time when current releases break it, e.g. numpy<2 or '
                             f'an older Python for code from before 2024)') if date else ''
                user = USER.format(repo=self.repo, url=f'https://github.com/{self.repo}', sha=self.sha, date_line=date_line,
                                   language=self.spec.get('language', ''), field=self.spec.get('field', ''),
                                   stars=self.spec.get('stars', ''), description=self.spec.get('description', ''))
                user += self.hint()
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
                        rec.update(await self.publish(env_dir, survey, {}))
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
    if not isinstance(s.get('field'), str) or not s['field'].strip():
        p.append('field must be a non-empty string')
    wf = s.get('workflows')
    if not isinstance(wf, list) or not 3 <= len(wf) <= 12:
        p.append('workflows must be a list of 3 to 12 entries')
    else:
        for i, x in enumerate(wf):
            if not isinstance(x, dict) or not all(isinstance(x.get(k), str) and x[k].strip()
                                                  for k in ('name', 'public_api', 'what')):
                p.append(f'workflows[{i}] needs non-empty name, public_api and what')
    if not isinstance(s.get('tests'), dict):
        p.append('tests must be an object')
    return p


# ------------------------------------------------------------------------------------------------------- driver
def prepare(a):
    """Copy repo specs ({"repo", "sha", ...} per line; sha = the commit the environment pins) -> <round>/specs.jsonl."""
    d = ROUNDS / a.round
    d.mkdir(parents=True, exist_ok=True)
    excluded = bench_repos()
    specs = [json.loads(x) for x in open(a.specs)]
    specs = [s for s in specs if s['repo'].lower() not in excluded and re.fullmatch(r'[0-9a-f]{40}', s.get('sha', ''))]
    specs = list({(s['repo'], s['sha']): s for s in specs}.values())   # one spec per snapshot (picks may share one)
    from collections import Counter
    n = Counter(s['repo'] for s in specs)
    for s in specs:
        s['work'] = slug(s['repo']) + (f'-{s["sha"][:12]}' if n[s['repo']] > 1 else '')
    done = {(p['rec']['repo'], p['rec']['sha']) for ps in good_parents().values() for p in ps}
    specs = [s for s in specs if (s['repo'], s['sha']) not in done]
    with open(d / 'specs.jsonl', 'w') as f:
        for s in specs:
            f.write(json.dumps(s) + '\n')
    print(f'{len(specs)} specs -> {d / "specs.jsonl"}')


async def run_round(a):
    from harbor_ns.cli import default_store
    from task_synthesis.pipeline.llm import Endpoint, wait_healthy
    d = ROUNDS / a.round
    specs = [json.loads(x) for x in open(d / 'specs.jsonl')]
    todo = [s for s in specs if not (d / 'work' / work_name(s) / 'record.json').exists()]
    print(f'{len(todo)} of {len(specs)} repos to survey', flush=True)
    await wait_healthy(a.gen)
    endpoint = Endpoint(a.gen, max_in_flight=max(4, a.concurrency * 2))
    store = default_store()
    sems = {'build': asyncio.Semaphore(a.build_parallel), 'test': asyncio.Semaphore(a.test_parallel),
            'publish': asyncio.Semaphore(2)}
    allowed = sorted(os.sched_getaffinity(0))
    counter = iter(range(10 ** 9))
    adm = Admission(endpoint, d, a.target_inflight, override=a.admission_file)

    async def one(spec):
        k = next(counter)
        cores = ','.join(str(allowed[(2 * k + i) % len(allowed)]) for i in range(2))
        rec = await RepoSurvey(d, spec, endpoint, store, sems, cores).run()
        print(f'[survey] {spec["repo"]}: {rec.get("status")} ({rec.get("seconds")} s)', flush=True)

    # derive first: snapshots of repos with a verified environment elsewhere try it without an LLM session
    parents = good_parents()
    dsem = asyncio.Semaphore(a.concurrency)

    async def derive_one(spec, fresh_parents=None):
        w = d / 'work' / work_name(spec)
        par = nearest_parent(fresh_parents or parents, spec)
        if par is None or (w / 'derive.json').exists() or (w / 'record.json').exists():
            return False
        async with dsem:   # claim only when a slot is free, so idle shards take the rest
            if (w / 'derive.json').exists() or (w / 'record.json').exists():
                return False
            if not claim(w, a.run_id):   # one id for every shard of the run: a claim held by another shard is not stale
                return False
            k = next(counter)
            cores = ','.join(str(allowed[(2 * k + i) % len(allowed)]) for i in range(2))
            rec = await RepoSurvey(d, spec, endpoint, store, sems, cores).derive(par)
            print(f'[derive] {spec["repo"]}@{spec["sha"][:12]}: {"good" if rec else "failed"}', flush=True)
        (w / 'claim.json').unlink(missing_ok=True)
        return True

    if not a.follow_leads:
        if not a.no_derive:
            await asyncio.gather(*(derive_one(s) for s in todo))
            todo = [s for s in todo if not (d / 'work' / work_name(s) / 'record.json').exists()]
            print(f'{len(todo)} to survey with an agent after derive', flush=True)
        await run_queue(todo, lambda s: d / 'work' / work_name(s), one, a.concurrency, adm, a.run_id,
                        a.shard + a.shard_offset)
    else:
        await follow_leads(a, d, specs, derive_one, one, adm)
    if a.shard == 0:
        report(a)


def round_done(rnd):
    """Every spec of survey round `rnd` has a record (its leads are settled, good or not)."""
    rd = ROUNDS / rnd
    if not (rd / 'specs.jsonl').exists():
        return False
    return all((rd / 'work' / work_name(json.loads(x)) / 'record.json').exists() for x in open(rd / 'specs.jsonl'))


async def follow_leads(a, d, specs, derive_one, one, adm):
    """--follow-leads <rounds>: snapshots whose repo gets its lead environment in other, still running rounds. Each
    pass refreshes the verified environments (a derived one serves as a parent too), derives what has a parent, and
    surveys with an agent what a derive could not build, plus, once the lead rounds are settled, what never got a
    parent. Ends when every spec has a record."""
    nonlocal_ran = {'n': 0}

    async def counted(spec):
        nonlocal_ran['n'] += 1
        await one(spec)

    leads = [r.strip() for r in a.follow_leads.split(',') if r.strip()]
    stop = asyncio.Event()

    async def deriver():
        """Derive passes every 5 min, on their own: an agentic batch (run_queue below) can run for hours, and derives
        must not wait for it (2026-12-04: 795 derivable s3 snapshots waited behind one batch)."""
        while not stop.is_set():
            try:
                parents = good_parents()
                fresh = [s for s in specs if not (d / 'work' / work_name(s) / 'record.json').exists()
                         and nearest_parent(parents, s) is not None
                         and not (d / 'work' / work_name(s) / 'derive.json').exists()]
                if fresh:
                    done = sum(await asyncio.gather(*(derive_one(s, parents) for s in fresh)))
                    nonlocal_ran['n'] += done
                    print(f'[follow] derived {done} here (of {len(fresh)} candidates; the rest were taken by other '
                          f'shards)', flush=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            try:
                await asyncio.wait_for(stop.wait(), 300)
            except asyncio.TimeoutError:
                pass

    derive_task = asyncio.create_task(deriver())
    try:
        while True:
            pending = [s for s in specs if not (d / 'work' / work_name(s) / 'record.json').exists()]
            if not pending:
                break
            n0 = nonlocal_ran['n']
            parents = good_parents()
            settled = all(round_done(r) for r in leads)
            if settled:   # a repo whose lead survey rejected it (no buildable environment) gets no more agent sessions
                rejected = {read_json(p, {}).get('repo') for r in leads for p in (ROUNDS / r / 'work').glob('*/record.json')
                            if read_json(p, {}).get('status') == 'reject'} - set(parents)
                for s in pending:
                    w = d / 'work' / work_name(s)
                    if s['repo'] in rejected and not (w / 'record.json').exists() and not (w / 'derive.json').exists():
                        w.mkdir(parents=True, exist_ok=True)
                        write_json(w / 'record.json', {'repo': s['repo'], 'sha': s['sha'], 'spec': s,
                                                       'status': 'lead_rejected'})
            agentic = [s for s in pending if not (d / 'work' / work_name(s) / 'record.json').exists()
                       and ((d / 'work' / work_name(s) / 'derive.json').exists()
                            or (settled and nearest_parent(parents, s) is None))]
            print(f'[follow] {len(pending)} pending, {len(agentic)} agentic, leads settled: {settled}', flush=True)
            if agentic:
                await run_queue(agentic, lambda s: d / 'work' / work_name(s), counted, a.concurrency, adm, a.run_id,
                                a.shard + a.shard_offset)
            if nonlocal_ran['n'] == n0:
                await asyncio.sleep(300)
    finally:
        stop.set()
        derive_task.cancel()
        try:
            await derive_task
        except asyncio.CancelledError:
            pass


async def republish(a):
    """Good surveys whose publish failed (status error, env/ + survey.json saved): rebuild env/Dockerfile and publish."""
    from harbor_ns.cli import default_store
    d = ROUNDS / a.round
    store = default_store()
    sem = asyncio.Semaphore(a.parallel)
    work = Path(os.environ.get('TMPDIR', '/tmp')) / 'ssc-republish'

    async def one(p):
        rec = read_json(p)
        sv = read_json(p.parent / 'survey.json')
        env = p.parent / 'env'
        if not rec or rec.get('status') != 'error' or not sv or sv.get('verdict') != 'good' or not (env / 'Dockerfile').exists():
            return
        async with sem:
            ctx = Path(tempfile.mkdtemp(prefix='ssc-rep-'))
            shutil.copytree(env, ctx, dirs_exist_ok=True)
            (ctx / 'survey.json').unlink(missing_ok=True)
            pin = f'ssc-rep-{os.getpid()}-{secrets.token_hex(4)}'
            try:
                key, rootfs, meta = await asyncio.wait_for(
                    store.build_pinned(ctx, label=f'swescienv-{slug(rec["repo"])}', token=pin), BUILD_TIMEOUT)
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
    run_id = a.run_id or time.strftime('%Y%m%dT%H%M%S')   # join a running run: same id, shards past its own
    args = (f'{a.round} --gen {a.gen} --concurrency {a.concurrency} --build-parallel {a.build_parallel} '
            f'--test-parallel {a.test_parallel} --target-inflight {a.target_inflight} --admission-file {a.admission_file} --run-id {run_id} --shard $(Process) --shard-offset {a.shard_offset}'
            + (' --no-derive' if a.no_derive else '') + (f' --follow-leads {a.follow_leads}' if a.follow_leads else ''))
    sub = d / 'job.sub'
    sub.write_text(f'''universe = vanilla
executable = /bin/bash
arguments = "-c 'export HARBOR_NS_LOCAL=$_CONDOR_SCRATCH_DIR/harbor_ns TMPDIR=$_CONDOR_SCRATCH_DIR/tmp; mkdir -p $_CONDOR_SCRATCH_DIR/tmp; exec {PYTHON} -u -m task_synthesis.swesci.survey run {args}'"
initialdir = {code}
output = {d}/job.$(Cluster).$(Process).out
error = {d}/job.$(Cluster).$(Process).err
log = {d}/job.condor.log
request_cpus = {a.cpus}
request_memory = {a.memory_gib * 1024}
request_disk = {a.disk_gib}G
+JobBatchName = "swesci-survey-{a.round}"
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
    p = sub.add_parser('prepare')
    p.add_argument('round')
    p.add_argument('--specs', required=True)
    for op in ('run', 'submit'):
        s = sub.add_parser(op)
        s.add_argument('round')
        s.add_argument('--gen', default='sbp-analysis')
        s.add_argument('--concurrency', type=int, default=24)
        s.add_argument('--build-parallel', type=int, default=12)
        s.add_argument('--test-parallel', type=int, default=12)
        s.add_argument('--target-inflight', type=int, default=1200)
        s.add_argument('--admission-file', default='admission.json', help='the round\'s live override file')
        s.add_argument('--no-derive', action='store_true')
        s.add_argument('--follow-leads', default='', help='survey rounds whose leads this round derives from as they land')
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
