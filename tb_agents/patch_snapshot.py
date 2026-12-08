"""Patch snapshots at fixed wall times during a Pi run: grade an official, shorter time limit from a longer run.

Our evals run the synth protocol's agent limit (21,600 s), while benchmarks publish a shorter one (SWE-bench Science
5,400 s, SWE-bench Pro V2 3,000 s, DeepSWE v1.1 10,800 s). Pi gets no time notice, so the workspace an official run
would have graded at its timeout is the workspace of our run at that wall time. ev2 decision D1 (12-04): the headline
uses the full limit, and the official cut is graded from a snapshot taken at the cut time in the same run.

Opt-in, read by PiCached.run (tb_agents/harness_agents.py) from the host environment of the Harbor process:

  PI_PATCH_SNAPSHOT_AT_SEC       cut times in seconds after the agent run started, comma-separated ("5400",
                                 "5400,10800"). Unset or empty: nothing happens.
  PI_PATCH_SNAPSHOT_CMD          shell command run in the sandbox (as root, bash) at each cut; its stdout is the patch.
                                 Benchmarks supply their own capture rule; git_patch_command() builds the usual one
                                 without touching the agent's repository.
  PI_PATCH_SNAPSHOT_TIMEOUT_SEC  limit for one snapshot command (default 600). A failure or timeout is recorded,
                                 never raised: the agent run is not affected.
  PI_PATCH_SNAPSHOT_OFFSET_SEC   wall seconds the attempt already ran before this agent run started (default 0): a
                                 run that resumes an attempt (a shared-prefix branch) passes the prefix's elapsed time,
                                 so cuts count from the attempt's original start. A cut at or before the offset is
                                 recorded as `before_start` (the prefix run owns that snapshot).

Output, on the host, in the agent's logs dir (<trial>/agent/patch-snapshot/): `model.<cut>s.patch` per taken cut and
`snapshot.json`, one record per cut:

  state      taken | failed | timeout | agent_ended_first | before_start | cancelled
  cut_sec, offset_sec, started_sec (agent-run time when the command started), wall_sec, exit_code, bytes, sha256,
  stderr_tail, agent_running (true: the agent was still running when the command started)

`agent_ended_first`: the run ended before the cut, so the attempt's final patch is the cut's patch. Nothing is written
inside the sandbox: the command's stdout comes back base64-encoded through Harbor's exec and is written by this
process.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shlex
import time
from pathlib import Path

DEFAULT_TIMEOUT_SEC = 600
DIRNAME = 'patch-snapshot'


def cut_times(value: str | None) -> list[float]:
    """'5400, 10800' -> [5400.0, 10800.0] (sorted, unique, > 0); empty -> []."""
    out = set()
    for part in (value or '').split(','):
        part = part.strip()
        if part:
            t = float(part)
            if t <= 0:
                raise ValueError(f'PI_PATCH_SNAPSHOT_AT_SEC: cut time must be > 0, got {part!r}')
            out.add(t)
    return sorted(out)


def cut_label(t: float) -> str:
    return str(int(t)) if float(t).is_integer() else repr(t)


def git_patch_command(repo: str, base: str = 'ROOT', binary: bool = True) -> str:
    """Shell command printing `git add -A; git diff --cached [--binary] <base>` for `repo`, as if run on the
    repository's own index, without changing anything in it: the index is a temporary copy (or HEAD's tree when the
    repository has no index yet) and new blobs go to a temporary object directory that borrows the repository's
    objects as an alternate. `base`: 'ROOT' = the single root commit (SWE-bench Science's pre_artifacts.sh), 'HEAD',
    or any commit-ish."""
    q = shlex.quote
    if base == 'ROOT':
        base_expr = '"$(git rev-list --max-parents=0 HEAD | head -n 1)"'
    else:
        base_expr = q(base)
    flag = ' --binary' if binary else ''
    return (
        'set -e; '
        f'cd {q(repo)}; '
        'git() { command git -c safe.directory="*" -c core.fsmonitor=false -c gc.auto=0 -c maintenance.auto=false "$@"; }; '
        'tmp=$(mktemp -d /tmp/.ps.XXXXXX); trap \'rm -rf "$tmp"\' EXIT; '
        'gd=$(git rev-parse --git-dir); objs=$(cd "$(git rev-parse --git-path objects)" && pwd); '
        'mkdir -p "$tmp/objects"; '
        'export GIT_INDEX_FILE="$tmp/index" GIT_OBJECT_DIRECTORY="$tmp/objects" GIT_ALTERNATE_OBJECT_DIRECTORIES="$objs"; '
        'if [ -f "$gd/index" ]; then cp "$gd/index" "$GIT_INDEX_FILE"; else git read-tree HEAD; fi; '
        'git add -A; '
        f'git diff --cached{flag} {base_expr}'
    )


def _wrap(cmd: str) -> str:
    """Run `cmd` under bash with pipefail and base64 its stdout (exit status = the command's)."""
    enc = base64.b64encode(cmd.encode()).decode()
    return f"bash -c 'set -o pipefail; (printf %s {enc} | base64 -d | bash) | base64 -w0'"


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)


class PatchSnapshots:
    """Background snapshots of one agent run. start() -> agent runs -> finish() (also on cancellation)."""

    def __init__(self, environment, logs_dir, cuts, command, timeout_sec=DEFAULT_TIMEOUT_SEC, offset_sec=0.0,
                 clock=time.monotonic):
        self.environment, self.command = environment, command
        self.dir = Path(logs_dir) / DIRNAME
        self.cuts, self.timeout_sec, self.offset_sec, self.clock = cuts, float(timeout_sec), float(offset_sec), clock
        self.records = {c: {'cut_sec': c, 'offset_sec': self.offset_sec, 'state': 'pending'} for c in cuts}
        self.agent_running = True
        self.t0 = None
        self.task = None

    @classmethod
    def from_env(cls, environment, logs_dir, env=None):
        env = os.environ if env is None else env
        cuts = cut_times(env.get('PI_PATCH_SNAPSHOT_AT_SEC'))
        if not cuts:
            return None
        if logs_dir is None:
            raise ValueError('PI_PATCH_SNAPSHOT_AT_SEC is set but the agent has no logs dir')
        command = env.get('PI_PATCH_SNAPSHOT_CMD') or ''
        if not command.strip():
            raise ValueError('PI_PATCH_SNAPSHOT_AT_SEC is set but PI_PATCH_SNAPSHOT_CMD is empty')
        return cls(environment, logs_dir, cuts, command,
                   timeout_sec=float(env.get('PI_PATCH_SNAPSHOT_TIMEOUT_SEC') or DEFAULT_TIMEOUT_SEC),
                   offset_sec=float(env.get('PI_PATCH_SNAPSHOT_OFFSET_SEC') or 0))

    def start(self):
        self.t0 = self.clock()
        for c in self.cuts:
            if c <= self.offset_sec:
                self.records[c]['state'] = 'before_start'
        self._save()
        self.task = asyncio.ensure_future(self._loop())
        return self

    def elapsed(self):
        return self.offset_sec + (self.clock() - self.t0)

    async def _loop(self):
        for c in self.cuts:
            if self.records[c]['state'] != 'pending':
                continue
            delay = c - self.elapsed()
            if delay > 0:
                await asyncio.sleep(delay)
            await self._take(c)

    async def _take(self, c):
        rec = self.records[c]
        rec.update(state='running', started_sec=round(self.elapsed(), 1), agent_running=self.agent_running)
        self._save()
        t = self.clock()
        try:
            res = await asyncio.wait_for(
                self.environment.exec(command=_wrap(self.command), user='root', timeout_sec=int(self.timeout_sec)),
                timeout=self.timeout_sec + 30)
        except asyncio.TimeoutError:
            rec.update(state='timeout', wall_sec=round(self.clock() - t, 1))
            self._save()
            return
        except asyncio.CancelledError:
            rec.update(state='cancelled', wall_sec=round(self.clock() - t, 1))
            self._save()
            raise
        except Exception as e:  # noqa: BLE001 -- a snapshot never fails the agent
            rec.update(state='failed', wall_sec=round(self.clock() - t, 1), error=f'{type(e).__name__}: {e}'[:500])
            self._save()
            return
        rec.update(wall_sec=round(self.clock() - t, 1), exit_code=res.return_code,
                   stderr_tail=(res.stderr or '')[-2000:])
        if res.return_code != 0:
            rec['state'] = 'failed'
        else:
            try:
                patch = base64.b64decode((res.stdout or '').strip(), validate=True)
            except Exception as e:  # noqa: BLE001
                rec.update(state='failed', error=f'undecodable output: {e}'[:500])
            else:
                path = self.dir / f'model.{cut_label(c)}s.patch'
                _atomic_write(path, patch)
                rec.update(state='taken', bytes=len(patch), sha256=hashlib.sha256(patch).hexdigest(), path=path.name)
        self._save()

    async def finish(self):
        """The agent run ended (or is being cancelled). A snapshot already running finishes (bounded by its own
        timeout); cuts not reached become agent_ended_first."""
        self.agent_running = False
        task, self.task = self.task, None
        if task is not None:
            running = any(r['state'] == 'running' for r in self.records.values())
            if running:
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=self.timeout_sec + 60)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                    task.cancel()
            else:
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        ended = round(self.elapsed(), 1) if self.t0 is not None else None
        for r in self.records.values():
            if r['state'] == 'pending':
                r.update(state='agent_ended_first', agent_ended_sec=ended)
            elif r['state'] == 'running':
                r['state'] = 'cancelled'
        self._save()

    def _save(self):
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            _atomic_write(self.dir / 'snapshot.json', (json.dumps(
                {'cuts': [self.records[c] for c in self.cuts], 'timeout_sec': self.timeout_sec,
                 'command_sha256': hashlib.sha256(self.command.encode()).hexdigest(), 'updated_at': time.time()},
                indent=1) + '\n').encode())
        except OSError:
            pass


def start_from_env(environment, logs_dir, env=None):
    """PatchSnapshots started for this run, or None when PI_PATCH_SNAPSHOT_AT_SEC is unset."""
    snaps = PatchSnapshots.from_env(environment, logs_dir, env)
    return snaps.start() if snaps else None
