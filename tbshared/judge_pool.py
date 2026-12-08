"""A shared pool of judge servers (ev2, 2026-12-04): one saturated set of judge replicas for every LLM-judged benchmark,
instead of an engine per benchmark (user decision: Qwen3.8-27B at the pinned medium effort judges them all).

The pool file has the shape of ds-pool.json:

  {"names": ["ev2-judge-qwen38", ...],            # serve_teacher registry names (members)
   "registry": "/data/aai/tbench/tasksynth/serving",
   "owners": {"ev2-judge-qwen38": "ev2-imopb"},   # who keeps each member up and releases it
   "teachers": ["qwen38-27b-eval-fast", "qwen38-27b-eval-h100"], "arm": "qwen38-27b-medium-pin", "note": "..."}

A member is used while its endpoints.json is fresh and healthy (tbshared.serving's rule) and, when the pool names a
teacher (`teacher`, or a `teachers` list), serves one of them. A worker with a big load adds a member with the CLI and releases it when its own load
ends; the first member's owner keeps it up while anyone has queued work.

  pool = JudgePool(client='healthbench')          # re-reads the pool file every REFRESH_SEC
  pool.url(key)                                   # base URL (…/v1) for one request
  await pool.chat(session, body, key=prompt_id)   # aiohttp POST /chat/completions with retries -> response JSON

`key` (optional) is a prefix-affinity key: requests sharing a long prompt prefix (one item's rubric calls, one paper's
grading calls) should send the same key. Keys go to URLs by rendezvous hashing, so a key stays on one URL while the
URL is live, and only the keys of a member that leaves move. Without a key a request goes to the URL with the fewest
of this client's requests in flight. A client keeps at most `max_inflight_per_url` requests on one URL (default
MAX_INFLIGHT_PER_URL): a keyed request whose URL is full goes to the least-loaded URL with room, and when every URL is
full it waits client-side. Without the cap, one slow member absorbs a client's whole concurrency in its gate queue while
the other members idle (12-04: a grader started with one live member kept ~900 of 1024 slots queued there after 7
more joined, 1.3 calls/s instead of ~5). Affinity is per URL: a member serving N engines behind one pooled gate
(`gate_pool`) picks the engine itself, so add members as 1-GPU registries or as replicas without `gate_pool`.
Every request carries `X-Gate-Client: <client>` (the gate's per-client fairness) and, with a key, `X-Affinity-Key`.

CLI (edits are atomic: re-read under a lock file, write a temp file, os.replace):
  python -m tbshared.judge_pool status [--pool FILE]
  python -m tbshared.judge_pool add NAME --owner WORKER [--pool FILE]
  python -m tbshared.judge_pool remove NAME [--pool FILE]

Stdlib only at import time (tbshared's rule); `chat` imports aiohttp when it is first called.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

try:
    from tbshared import serving
except ImportError:   # a partial snapshot that copies this file next to serving.py
    import serving  # type: ignore

POOL = Path('/data/aai/evals2/judge-pool.json')
REFRESH_SEC = 60
BAD_SEC = 60            # a URL that failed is skipped this long (unless every URL failed)
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
MAX_INFLIGHT_PER_URL = 128   # one client's requests in flight on one URL (a gate runs ~90-120 at once on 1 GPU)


def read_pool(path=POOL) -> dict:
    """The pool file ({} while it is missing or unreadable: no live members)."""
    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def members(pool: dict, now=None) -> tuple[list[dict], dict]:
    """(live, notes): live = [{'name', 'url', 'served_name'}] for every URL of every listed member that is fresh,
    healthy and serves the pool's teacher; notes = name -> why it is left out."""
    live, notes = [], {}
    root = pool.get('registry')
    for name in pool.get('names') or []:
        rec = serving.endpoint(name, root=root, now=now)
        if rec is None:
            notes[name] = 'not ready (no endpoints.json, starting, or stale)'
            continue
        teachers = pool.get('teachers') or ([pool['teacher']] if pool.get('teacher') else [])
        if teachers and rec.get('teacher') not in (None, *teachers):
            notes[name] = f'serves teacher {rec.get("teacher")!r}, not one of {teachers}'
            continue
        urls = rec.get('urls') or []
        if not urls:
            notes[name] = 'no urls'
            continue
        for url in urls:
            live.append({'name': name, 'url': url.rstrip('/'), 'served_name': rec.get('served_name')})
    return live, notes


def rendezvous(key: str, urls: list[str]) -> str:
    """The URL with the highest hash weight for key: stable while the URL is live, and removing a URL only moves the
    keys that were on it."""
    return max(urls, key=lambda u: hashlib.sha1(f'{key}\x00{u}'.encode()).digest())


class JudgePool:
    def __init__(self, path=POOL, client: str = '', refresh_sec: float = REFRESH_SEC, clock=time.time,
                 max_inflight_per_url: int | None = MAX_INFLIGHT_PER_URL):
        self.path, self.client, self.refresh_sec, self.clock = Path(path), client, refresh_sec, clock
        self.cap = max_inflight_per_url
        self.why_none = None     # 'no_member' or 'full' when url() returned None
        self.live: list[dict] = []
        self.notes: dict = {}
        self.read_at = float('-inf')
        self.inflight = collections.Counter()
        self.bad: dict[str, float] = {}
        self.stats = collections.Counter()

    # ------------------------------------------------------------------ members
    def refresh(self, force: bool = False) -> list[dict]:
        now = self.clock()
        if force or now - self.read_at >= self.refresh_sec:
            self.live, self.notes = members(read_pool(self.path), now=now)
            self.read_at = now
        return self.live

    def urls(self) -> list[str]:
        return [m['url'] for m in self.refresh()]

    def served_name(self, url: str | None = None) -> str | None:
        for m in self.refresh():
            if url is None or m['url'] == url:
                return m['served_name']
        return None

    def url(self, key: str | None = None) -> str | None:
        """A base URL for one request; None while no member is live (why_none 'no_member') or while every URL holds
        `cap` of this client's requests (why_none 'full')."""
        urls = self.urls()
        if not urls:
            self.why_none = 'no_member'
            return None
        now = self.clock()
        good = [u for u in urls if self.bad.get(u, 0) <= now] or urls
        room = [u for u in good if self.cap is None or self.inflight[u] < self.cap]
        if not room:
            self.why_none = 'full'
            return None
        if key is not None:
            best = rendezvous(str(key), good)
            if best in room:
                return best
            self.stats['cap_fallback'] += 1
        low = min(self.inflight[u] for u in room)
        return random.choice([u for u in room if self.inflight[u] == low])

    def headers(self, key: str | None = None) -> dict:
        h = {'X-Gate-Client': self.client} if self.client else {}
        if key is not None:
            h['X-Affinity-Key'] = str(key)
        return h

    def mark_bad(self, url: str):
        self.bad[url] = self.clock() + BAD_SEC

    # ------------------------------------------------------------------ requests
    async def chat(self, session, body: dict, key: str | None = None, tries: int = 8, timeout: float | None = None,
                   wait_for_member: float = 3600, max_backpressure: float = 7200, sleep=asyncio.sleep) -> dict:
        """POST body to /chat/completions of a live member and return the response JSON. `model` defaults to the
        member's served name. Retries on connection errors, timeouts and 408/429/5xx, moving to another URL when one
        fails; waits up to wait_for_member seconds while no member is live. A 503 with Retry-After is the gate's
        backpressure: it waits as told and does not count as a failed try (up to max_backpressure seconds in all).
        Raises RuntimeError after `tries` failed attempts or on any other HTTP status."""
        import aiohttp
        last = None
        waited = backpressure = 0.0
        attempt = 0
        while attempt < tries:
            url = self.url(key)
            if url is None and self.why_none == 'full':     # every URL holds `cap` of ours: wait for one to finish
                self.stats['wait_full'] += 1
                await sleep(0.5 + random.random())
                continue
            if url is None:
                if waited >= wait_for_member:
                    raise RuntimeError(f'no live judge pool member for {waited:.0f} s ({self.notes})')
                await sleep(30)
                waited += 30
                self.refresh(force=True)
                continue
            payload = dict(body)
            payload.setdefault('model', self.served_name(url))
            self.inflight[url] += 1
            retry_after = None
            try:
                kw = {'timeout': aiohttp.ClientTimeout(total=timeout)} if timeout else {}
                async with session.post(url + '/chat/completions', json=payload, headers=self.headers(key), **kw) as r:
                    text = await r.text()
                    if r.status == 200:
                        self.stats['ok'] += 1
                        return json.loads(text)
                    last = f'HTTP {r.status} from {url}: {text[:300]}'
                    if r.status not in RETRY_STATUS:
                        raise RuntimeError(last)
                    try:
                        retry_after = float(r.headers.get('Retry-After') or 0) or None
                    except ValueError:
                        retry_after = None
                    if r.status >= 500 and r.status != 503:
                        self.mark_bad(url)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                last = f'{type(e).__name__} from {url}: {e}'
                self.mark_bad(url)
                self.refresh(force=True)
            finally:
                self.inflight[url] -= 1
            if retry_after and last.startswith('HTTP 503') and backpressure + retry_after <= max_backpressure:
                self.stats['backpressure'] += 1
                backpressure += retry_after
                await sleep(retry_after)
                continue
            attempt += 1
            self.stats['retry'] += 1
            await sleep(retry_after if retry_after else min(60, 2 * 2 ** attempt) * (0.5 + random.random()))
        raise RuntimeError(f'judge pool request failed after {tries} tries: {last}')


# ------------------------------------------------------------------ pool file edits
def edit(path, fn, lock_timeout: float = 60, stale_sec: float = 120) -> dict:
    """Apply fn(pool dict) -> None under a lock file, re-reading the pool right before writing; atomic replace."""
    path = Path(path)
    lock = path.with_name(path.name + '.lock')
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f'{os.getpid()} {time.time()}\n'.encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale_sec:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > lock_timeout:
                raise TimeoutError(f'{lock} held for {lock_timeout} s')
            time.sleep(0.5)
    try:
        pool = read_pool(path) or {'names': [], 'registry': str(serving.registry_root()), 'owners': {}}
        fn(pool)
        pool['updated_at'] = time.time()
        tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(pool, indent=1) + '\n')
        os.replace(tmp, path)
        return pool
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def _add(name, owner):
    def fn(pool):
        names = pool.setdefault('names', [])
        if name not in names:
            names.append(name)
        pool.setdefault('owners', {})[name] = owner
    return fn


def _remove(name):
    def fn(pool):
        pool['names'] = [n for n in pool.get('names') or [] if n != name]
        (pool.get('owners') or {}).pop(name, None)
    return fn


def status(path=POOL, now=None) -> str:
    pool = read_pool(path)
    live, notes = members(pool, now=now)
    lines = [f'pool {path}: teacher={pool.get("teacher")} arm={pool.get("arm")} members={pool.get("names")}']
    for m in live:
        lines.append(f'  live  {m["name"]:<28} {m["url"]}  owner={(pool.get("owners") or {}).get(m["name"])}')
    for n, why in notes.items():
        lines.append(f'  down  {n:<28} {why}  owner={(pool.get("owners") or {}).get(n)}')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m tbshared.judge_pool')
    ap.add_argument('cmd', choices=['status', 'add', 'remove'])
    ap.add_argument('name', nargs='?')
    ap.add_argument('--owner')
    ap.add_argument('--pool', default=str(POOL))
    a = ap.parse_args(argv)
    if a.cmd == 'status':
        print(status(a.pool))
        return 0
    if not a.name:
        ap.error(f'{a.cmd} needs NAME')
    if a.cmd == 'add':
        if not a.owner:
            ap.error('add needs --owner')
        edit(a.pool, _add(a.name, a.owner))
    else:
        edit(a.pool, _remove(a.name))
    print(status(a.pool))
    return 0


if __name__ == '__main__':
    sys.exit(main())
