"""DeepSeek V4.1 Flash as a second ev2 judge, on the shared ds generation pool at the lowest priority (user decision
2026-12-04: Qwen3.8 medium-pin stays the headline judge; DeepSeek grades the same items to measure agreement).

Same calling convention as tbshared.judge_pool.JudgePool, so a grader switches with one flag:

  pool = DsJudgePool(client='imopb')                  # tier 'backfill'
  await pool.chat(session, body, key=item_id)        # aiohttp POST /chat/completions -> response JSON
                                                      # (RuntimeError after the last failed try: never score it)

Members: the ds pool file (/data/aai/tbench/tasksynth/ds-pool.json, ds's): every listed registry name whose
endpoints.json is fresh and healthy (tbshared.serving) and serves deepseek-v41-flash-1017, re-read every REFRESH_SEC.
A member that leaves the list gets nothing new (its requests in flight finish). Each server is one URL in front of
`--data-parallel-size` engines (launch.json); a request is pinned to one engine with `X-data-parallel-rank`, so one
item's calls (same key) share that engine's prefix cache.

Admission is client-side (the ds servers run no gate): every POLL_SEC this process reads each server's /metrics
(vLLM's per-engine `engine="k"` labels) and admits a new request only while the server has room for the tier.
Tier 'backfill' (lowest; what is left after the agentic runs and generation, under ds's own rules):
  - running + waiting + the requests this process started since that poll < max_load;
  - waiting == 0 on the last `zero_waiting_polls` polls in a row;
  - from `tps_floor_from` running requests on: generated tok/s per running request (over the last minute) >=
    min_tps_per_running (below that many it is noise);
  - at most `start_share` x the headroom (max_load - load at the poll, at least 1) new starts per poll per process,
    so several processes polling the same numbers do not all fill the same headroom.
A server whose metrics are older than STALE_SEC gets nothing new. ds may retune a tier live by adding
`"judge_tiers": {"backfill": {"max_load": 80, ...}}` to its pool file (read every REFRESH_SEC).

Engine choice: with a key, rendezvous hashing over the live (url, rank) pairs (a key stays on one engine while it is
live; a key whose server is not admitting waits for it, keeping its prefix cache); when that engine is hot (its
running+waiting more than 2x the least-loaded engine's + HOT_MARGIN) the least-loaded engine of the same server
instead. Without a key, the least-loaded admitting server and its least-loaded engine.

Requests always have a timeout (DEFAULT_TIMEOUT unless given: a dead engine must not hang a client). Connection
errors, timeouts and 408/429/5xx retry, moving off a failed URL for BAD_SEC; any other status raises. `stats` counts
ok, retry, hot_rank_fallback and admission waits by cause (wait_load, wait_waiting, wait_tps, wait_budget, wait_stale,
wait_no_member); log it with the grader's progress.

  python -m tbshared.ds_judge_pool [--pool FILE]     # members, engines and the tier's rules

Stdlib only at import time; `chat` and `poll` import aiohttp when first called.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import random
import re
import time
from pathlib import Path

try:
    from tbshared import serving
    from tbshared.judge_pool import BAD_SEC, RETRY_STATUS, read_pool, rendezvous
except ImportError:   # a partial snapshot that copies these files side by side
    import serving  # type: ignore
    from judge_pool import BAD_SEC, RETRY_STATUS, read_pool, rendezvous  # type: ignore

DS_POOL = Path('/data/aai/tbench/tasksynth/ds-pool.json')
SERVED = 'deepseek-v41-flash-1017'
ARM = 'dsv41-flash-max-pin'          # aa_evals/judges/arms.py: max effort, T 1.0, top_p 0.95, thinking, 32,768
REFRESH_SEC = 60
POLL_SEC = 15
STALE_SEC = 60
TPS_WINDOW = 60
HOT_MARGIN = 8
DEFAULT_TIMEOUT = 3600
TIERS = {'backfill': {'max_load': 100, 'zero_waiting_polls': 2, 'min_tps_per_running': 120, 'tps_floor_from': 20,
                      'start_share': 0.25}}

_ENGINE = re.compile(r'engine="(\d+)"')
_KEYS = {'vllm:num_requests_running': 'running', 'vllm:num_requests_waiting': 'waiting',
         'vllm:generation_tokens_total': 'gen'}


def parse_metrics(text: str) -> dict:
    """{engine label ('' when unlabelled): {'running', 'waiting', 'gen'}} from a vLLM /metrics page."""
    out = collections.defaultdict(collections.Counter)
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        name = line.split('{', 1)[0].split(' ', 1)[0]
        if name not in _KEYS:
            continue
        m = _ENGINE.search(line)
        try:
            out[m.group(1) if m else ''][_KEYS[name]] += float(line.rsplit(' ', 1)[1])
        except ValueError:
            pass
    return {k: dict(v) for k, v in out.items()}


def dp_size(name: str, rec: dict, root=None) -> int:
    """Engines behind the one URL of a dp-internal server (1 otherwise), from its launch.json argv."""
    try:
        argv = json.loads((serving.registry_root(root) / name / 'launch.json').read_text())['argv']
    except (OSError, ValueError, KeyError, TypeError):
        return 1
    if len(rec.get('urls') or []) != 1 or any(x in argv for x in ('--data-parallel-external-lb',
                                                                    '--data-parallel-hybrid-lb', '--data-parallel-rank')):
        return 1
    try:
        return max(1, int(argv[argv.index('--data-parallel-size') + 1]))
    except (ValueError, IndexError):
        return 1


class DsJudgePool:
    def __init__(self, path=DS_POOL, client: str = '', tier: str = 'backfill', served_name: str = SERVED,
                 refresh_sec: float = REFRESH_SEC, poll_sec: float = POLL_SEC, clock=time.time):
        if tier not in TIERS:
            raise ValueError(f'unknown tier {tier!r} (known: {sorted(TIERS)})')
        self.path, self.client, self.tier, self.served = Path(path), client, tier, served_name
        self.refresh_sec, self.poll_sec, self.clock = refresh_sec, poll_sec, clock
        self.rules = dict(TIERS[tier])
        self.backends: dict[str, dict] = {}        # url -> {'name', 'url', 'dp', 'served_name'}
        self.notes: dict = {}
        self.read_at = float('-inf')
        self.metrics: dict[str, dict] = {}         # url -> {'t', 'running', 'waiting', 'ranks', 'budget'}
        self.hist = collections.defaultdict(collections.deque)   # url -> (t, generated tokens total)
        self.zero_polls = collections.Counter()    # url -> polls in a row with waiting == 0
        self.started = collections.Counter()       # url -> requests started since its last poll
        self.started_rank = collections.Counter()  # (url, rank) -> the same, per engine
        self.inflight = collections.Counter()      # (url, rank) -> this process's requests in flight
        self.bad: dict[str, float] = {}
        self.polled_at = float('-inf')
        self._lock = None
        self.stats = collections.Counter()

    # ------------------------------------------------------------------ members
    def refresh(self, force: bool = False) -> dict:
        now = self.clock()
        if not force and now - self.read_at < self.refresh_sec:
            return self.backends
        pool = read_pool(self.path)
        root = pool.get('registry')
        live, notes = {}, {}
        for name in pool.get('names') or []:
            rec = serving.endpoint(name, root=root, now=now)
            if rec is None:
                notes[name] = 'not ready (no endpoints.json, starting, or stale)'
                continue
            if rec.get('served_name') != self.served:
                notes[name] = f'serves {rec.get("served_name")!r}, not {self.served!r}'
                continue
            dp = dp_size(name, rec, root)
            for url in rec.get('urls') or []:
                live[url.rstrip('/')] = {'name': name, 'url': url.rstrip('/'), 'dp': dp,
                                         'served_name': rec.get('served_name')}
        override = (pool.get('judge_tiers') or {}).get(self.tier) or {}
        self.rules = {**TIERS[self.tier], **{k: v for k, v in override.items() if k in TIERS[self.tier]}}
        self.backends, self.notes, self.read_at = live, notes, now
        return live

    def urls(self) -> list[str]:
        return list(self.refresh())

    def served_name(self, url: str | None = None) -> str | None:
        for u, b in self.refresh().items():
            if url is None or u == url:
                return b['served_name']
        return None

    # ------------------------------------------------------------------ metrics and admission
    def record(self, url: str, text: str):
        """Fold one /metrics page of `url` into the admission state (one poll)."""
        per = parse_metrics(text)
        now = self.clock()
        tot = collections.Counter()
        for v in per.values():
            tot.update(v)
        h = self.hist[url]
        h.append((now, tot.get('gen', 0.0)))
        while len(h) > 2 and now - h[1][0] >= TPS_WINDOW:
            h.popleft()
        self.zero_polls[url] = self.zero_polls[url] + 1 if tot.get('waiting', 0) == 0 else 0
        load = tot.get('running', 0) + tot.get('waiting', 0)
        headroom = self.rules['max_load'] - load
        self.metrics[url] = {'t': now, 'running': tot.get('running', 0), 'waiting': tot.get('waiting', 0),
                             'ranks': {k: v.get('running', 0) + v.get('waiting', 0) for k, v in per.items() if k},
                             'budget': max(1, int(headroom * self.rules['start_share'])) if headroom > 0 else 0}
        self.started[url] = 0
        for k in [k for k in self.started_rank if k[0] == url]:
            del self.started_rank[k]

    def tps(self, url: str) -> float | None:
        h = self.hist.get(url)
        if not h or len(h) < 2 or h[-1][0] - h[0][0] < 1:
            return None
        return max(0.0, (h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0]))

    def blocked(self, url: str) -> str | None:
        """Why a new request may not start on this server now (None: it may)."""
        m = self.metrics.get(url)
        if not m or self.clock() - m['t'] > STALE_SEC:
            return 'stale'
        r = self.rules
        if m['running'] + m['waiting'] + self.started[url] >= r['max_load']:
            return 'load'
        if self.zero_polls[url] < r['zero_waiting_polls']:
            return 'waiting'
        if m['running'] >= r['tps_floor_from']:
            t = self.tps(url)
            if t is not None and t / max(1.0, m['running']) < r['min_tps_per_running']:
                return 'tps'
        if self.started[url] >= m['budget']:
            return 'budget'
        return None

    def _rank_load(self, url: str, rank: int) -> float:
        ranks = (self.metrics.get(url) or {}).get('ranks') or {}
        return ranks.get(str(rank), 0) + self.started_rank[(url, rank)]

    def _least_rank(self, url: str) -> int:
        dp = self.backends[url]['dp']
        return min(range(dp), key=lambda r: (self._rank_load(url, r), self.inflight[(url, r)], random.random()))

    def pick(self, key: str | None = None) -> tuple[str | None, int | None, str | None]:
        """(url, rank, None) for a new request, or (None, None, cause) when it must wait."""
        backends = self.refresh()
        if not backends:
            return None, None, 'no_member'
        now = self.clock()
        good = [u for u in backends if self.bad.get(u, 0) <= now] or list(backends)
        if key is not None:
            pairs = {f'{u}#{r}': (u, r) for u in good for r in range(backends[u]['dp'])}
            url, rank = pairs[rendezvous(str(key), list(pairs))]
            cause = self.blocked(url)
            if cause:
                return None, None, cause
            least = self._least_rank(url)
            if self._rank_load(url, rank) > 2 * self._rank_load(url, least) + HOT_MARGIN:
                self.stats['hot_rank_fallback'] += 1
                rank = least
            return url, rank, None
        causes = {u: self.blocked(u) for u in good}
        open_ = [u for u, c in causes.items() if c is None]
        if not open_:
            return None, None, collections.Counter(causes.values()).most_common(1)[0][0]
        m = self.metrics
        url = min(open_, key=lambda u: (m[u]['running'] + m[u]['waiting'] + self.started[u], random.random()))
        return url, self._least_rank(url), None

    async def poll(self, session, force: bool = False):
        """Read every live server's /metrics when the last poll is older than poll_sec (one poll at a time)."""
        import aiohttp
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if not force and self.clock() - self.polled_at < self.poll_sec:
                return
            for url in list(self.refresh()):
                base = url[:-3] if url.endswith('/v1') else url
                try:
                    async with session.get(base + '/metrics', timeout=aiohttp.ClientTimeout(total=10)) as r:
                        if r.status != 200:
                            continue
                        text = await r.text()
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    continue
                self.record(url, text)
            self.polled_at = self.clock()

    # ------------------------------------------------------------------ requests
    def headers(self, rank: int | None, key: str | None) -> dict:
        h = {'X-Gate-Client': self.client} if self.client else {}
        if rank is not None:
            h['X-data-parallel-rank'] = str(rank)
        if key is not None:
            h['X-Affinity-Key'] = str(key)
        return h

    async def chat(self, session, body: dict, key: str | None = None, tries: int = 6, timeout: float | None = None,
                   wait_for_member: float = 3600, max_admission_wait: float | None = None,
                   sleep=asyncio.sleep) -> dict:
        """POST body to /chat/completions of an admitting ds server and return the response JSON (`model` defaults
        to the served name). Waits for admission (no limit unless max_admission_wait) and up to wait_for_member
        seconds while no member is live; retries connection errors, timeouts and 408/429/5xx on a new pick.
        Raises RuntimeError after `tries` failed attempts or on any other HTTP status."""
        import aiohttp
        timeout = timeout or DEFAULT_TIMEOUT
        last = None
        no_member = admission = 0.0
        attempt = 0
        while attempt < tries:
            await self.poll(session)
            url, rank, cause = self.pick(key)
            if url is None:
                self.stats[f'wait_{cause}'] += 1
                if cause == 'no_member':
                    if no_member >= wait_for_member:
                        raise RuntimeError(f'no live ds member for {no_member:.0f} s ({self.notes})')
                    no_member += 30
                    await sleep(30)
                    self.refresh(force=True)
                    continue
                if max_admission_wait is not None and admission >= max_admission_wait:
                    raise RuntimeError(f'not admitted for {admission:.0f} s (last cause: {cause})')
                d = self.poll_sec * (0.3 + 0.4 * random.random())
                admission += d
                await sleep(d)
                continue
            dp = self.backends[url]['dp']
            hdr_rank = rank if dp > 1 else None
            payload = dict(body)
            payload.setdefault('model', self.backends[url]['served_name'])
            self.started[url] += 1
            self.started_rank[(url, rank)] += 1
            self.inflight[(url, rank)] += 1
            retry_after = None
            try:
                async with session.post(url + '/chat/completions', json=payload, headers=self.headers(hdr_rank, key),
                                        timeout=aiohttp.ClientTimeout(total=timeout)) as r:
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
                    if r.status >= 500:
                        self.bad[url] = self.clock() + BAD_SEC
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                last = f'{type(e).__name__} from {url}: {e}'
                self.bad[url] = self.clock() + BAD_SEC
                self.refresh(force=True)
            finally:
                self.inflight[(url, rank)] -= 1
            attempt += 1
            self.stats['retry'] += 1
            await sleep(retry_after if retry_after else min(60, 2 * 2 ** attempt) * (0.5 + random.random()))
        raise RuntimeError(f'ds judge request failed after {tries} tries: {last}')


def status(path=DS_POOL) -> str:
    p = DsJudgePool(path)
    b = p.refresh(force=True)
    lines = [f'ds pool {path}: tier {p.tier} rules {p.rules}']
    for u, x in b.items():
        lines.append(f"  live  {x['name']:<24} {u}  dp={x['dp']}  served={x['served_name']}")
    for n, why in p.notes.items():
        lines.append(f'  down  {n:<24} {why}')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description='DeepSeek second-judge pool: live members and tier rules')
    ap.add_argument('--pool', default=str(DS_POOL))
    a = ap.parse_args(argv)
    print(status(a.pool))


if __name__ == '__main__':
    main()
