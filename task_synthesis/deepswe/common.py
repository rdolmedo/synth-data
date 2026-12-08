"""Shared pieces of the DeepSWE-style pipeline (#708): paths, the author context rule, shared-base publishing."""
import json
import os
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path

from synth.common import atomic

ROOT = Path(os.environ.get('DEEPSWE_ROOT', '/data/aai/deepswe-synth'))
BASE_REF = 'local/deepswe-base:1'
DEEPSWE_TASKS = Path('/data/aai/tbenchtrain/deepswe/hf-20261201/data/test-00000-of-00001.parquet')

# Context rule for every agentic DeepSeek session here (user 2026-12-01): one 131k window, no compaction, a finish
# warning once the prompt passes 80% of it. Replies are clamped to the room left, so a request never asks for more
# than the window (the round loop's 32k reply cap on top of a ~100k prompt could overflow the 132k server context).
CONTEXT = 131_072
WARN_FRAC = 0.8
REPLY_TOKENS = 32_768
MIN_REPLY = 2_048        # less room than this left: the session ends
CHARS_PER_TOKEN = 3.0    # conservative estimate for text appended since the last measured prompt


def slug(repo):
    """owner/name -> a filesystem-safe directory name."""
    return repo.replace('/', '__')


def env_ref(repo, sha):
    """The shared base a repo's verified environment is published as."""
    name = re.sub(r'[^a-z0-9]+', '-', repo.lower()).strip('-')
    return f'local/dswenv-{name}:{sha[:12]}'


def deepswe_repos():
    """owner/name (lowercase) of DeepSWE's repos, plus renames: excluded from the pool (the only decontamination step,
    user 2026-12-01). Cached in ROOT/deepswe_repos.json (the harbor venv has no pyarrow to read the parquet)."""
    cache = ROOT / 'deepswe_repos.json'
    if cache.exists():
        return set(json.loads(cache.read_text()))
    import pyarrow.parquet as pq
    out = {'ravionhq/superjson'}   # flightcontrolhq/superjson's new name
    for url in pq.read_table(DEEPSWE_TASKS, columns=['repo']).column('repo').to_pylist():
        u = url.strip().rstrip('/')
        u = u[:-4] if u.endswith('.git') else u
        out.add('/'.join(u.split('/')[-2:]).lower())
    return out


def publish_base(rootfs, meta, ref, record, work):
    """Squash a pinned image rootfs and publish it as the shared base `ref` (harbor_ns reads local/* bases from
    <shared>/bases/<name>.sqfs). Same flow as task_synthesis.base_image.build_base. -> the squashfs path."""
    from synth.prefix_bases import shared_paths, squash, unsquash_ok
    sqfs, meta_path = shared_paths(ref)
    if sqfs.exists() and meta_path.exists():
        return sqfs
    # one scratch dir per image: unsquash_ok's check dir is fixed under `work`, and two publishes sharing it deleted
    # each other's tree mid-check (s1, google/langextract)
    work = Path(work) / sqfs.stem
    work.mkdir(parents=True, exist_ok=True)
    local = work / f'{sqfs.name}'
    t0 = time.time()
    xattrs = True
    squash(rootfs, local, True)
    ok, err = unsquash_ok(local, work)
    if not ok:
        xattrs = False
        local.unlink(missing_ok=True)
        squash(rootfs, local, False)
        ok, err = unsquash_ok(local, work)
    if not ok:
        local.unlink(missing_ok=True)
        raise RuntimeError(f'{ref}: squashfs does not unpack: {err}')
    tmp = sqfs.with_name(f'.{sqfs.name}.{os.getpid()}')
    subprocess.run(['dd', f'if={local}', f'of={tmp}', 'bs=64M', 'oflag=direct', 'conv=fsync', 'status=none'], check=True)
    tmp.replace(sqfs)
    atomic(meta_path, {**meta.to_json(), 'base': ref, 'oci': True})
    atomic(sqfs.with_suffix('.manifest.json'), {**record, 'ref': ref, 'bytes': local.stat().st_size, 'xattrs': xattrs,
                                                 'seconds': round(time.time() - t0), 'host': socket.gethostname(),
                                                 'time': time.time()})
    local.unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    return sqfs


def write_json(path, value):
    atomic(path, value)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


# ------------------------------------------------------------------------------------------- sharded, load-gated queue
# User 2026-12-01: maximally utilize the DeepSeek server at full scale. N jobs share one queue (a spec is taken by an
# atomic O_EXCL claim file; claims of an earlier run id are stale and taken over), and each job starts a session only
# while the generator's load is below a target (running + waiting requests summed over its URLs, like the round's
# admission). Targets can be raised live through <round>/admission.json, e.g. {"target_inflight": 2400}.
POOL_CACHE_S = 15


def claim(work, run_id):
    """Take spec dir `work` for this run: True if claimed now (a stale claim of another run is replaced)."""
    import socket as _s
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    path = work / 'claim.json'
    body = json.dumps({'run': run_id, 'host': _s.gethostname(), 'pid': os.getpid(), 'time': time.time()}).encode()
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            old = read_json(path, {})
            if old.get('run') == run_id:
                return False
            path.unlink(missing_ok=True)   # an earlier run's claim: that run is over
            continue
        with os.fdopen(fd, 'wb') as f:
            f.write(body)
        for f in ('live.jsonl', 'checks.jsonl', 'session.json'):   # leftovers of an unfinished earlier attempt
            (work / f).unlink(missing_ok=True)
        return True
    return False


class Admission:
    def __init__(self, endpoint, round_dir, target_inflight, log=print, override='admission.json'):
        import asyncio
        self.endpoint, self.dir, self.default, self.log = endpoint, Path(round_dir), target_inflight, log
        self.override = override   # the round's live override file (jobs moved to a new pool read their own)
        self.lock, self.cache, self.cache_at, self.recent = asyncio.Lock(), None, 0, []
        self.over, self.over_at = {}, 0

    def target(self):
        if time.time() - self.over_at > 60:
            self.over_at = time.time()
            new = read_json(self.dir / self.override, {}) or {}
            if new != self.over:
                self.log(f'admission override: {new or "none"}')
            self.over = new if isinstance(new, dict) else {}
        v = self.over.get('target_inflight')
        return int(v) if isinstance(v, (int, float)) and v >= 0 else self.default

    async def load(self):
        import asyncio
        import urllib.request
        async with self.lock:
            if time.time() - self.cache_at < POOL_CACHE_S:
                return self.cache
            urls = [u for u in self.endpoint.load if u not in getattr(self.endpoint, 'retiring', ())]

            def read(u):
                base = u.rstrip('/').removesuffix('/v1')
                op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                try:
                    t = op.open(base + '/metrics', timeout=30).read().decode()
                except OSError:
                    return None
                return sum(float(x.split()[-1]) for x in t.splitlines()
                           if x.startswith(('vllm:num_requests_running{', 'vllm:num_requests_waiting{')))
            loads = await asyncio.gather(*(asyncio.to_thread(read, u) for u in urls))
            self.cache = None if any(x is None for x in loads) else (sum(loads), len(urls))
            self.cache_at = time.time()
            return self.cache

    async def wait(self):
        """Until the generator has room for one more session (sessions admitted in the last 2 min count as load)."""
        import asyncio
        while True:
            ld = await self.load()
            now = time.time()
            self.recent = [t for t in self.recent if now - t < 120]
            if ld is not None and ld[0] + len(self.recent) < self.target() * ld[1]:
                self.recent.append(now)
                return
            await asyncio.sleep(10)


async def run_queue(specs, work_of, run_one, concurrency, admission, run_id, shard=0, log=print, group_of=None,
                   shards=1):
    """Claim and run specs: at most `concurrency` sessions in this job, each admitted by the server's load.
    group_of/shards: affinity -- this shard's groups (stable hash of group_of(spec) mod shards) first, then the
    rest (taken only when their own shard has not claimed them), so each job touches few repos' images."""
    import asyncio
    import random as _r
    import zlib
    order = list(specs)
    _r.Random(shard).shuffle(order)   # shards start in different places; claims keep them disjoint
    if group_of is not None and shards > 1:
        mine = lambda s: zlib.crc32(str(group_of(s)).encode()) % shards == shard % shards   # noqa: E731
        order = [s for s in order if mine(s)] + [s for s in order if not mine(s)]
    sem = asyncio.Semaphore(concurrency)
    tasks = []

    async def go(spec):
        try:
            await run_one(spec)
        finally:
            sem.release()

    for spec in order:
        w = Path(work_of(spec))
        if (w / 'record.json').exists():
            continue
        await sem.acquire()
        if (w / 'record.json').exists() or not claim(w, run_id):
            sem.release()
            continue
        await admission.wait()
        tasks.append(asyncio.create_task(go(spec)))
    await asyncio.gather(*tasks)
