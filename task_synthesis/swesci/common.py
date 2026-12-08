"""Shared pieces of the SWE-bench Science synthesis pipeline: paths, the benchmark exclusion list, a small threaded
DeepSeek client for the mining classifiers, and gh helpers."""
import csv
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from tbshared import serving

ROOT = Path(os.environ.get('SWESCI_ROOT', '/data/aai/swebench-science'))
BENCH_TASKS = ROOT / 'raw_20261203' / 'tasks.csv'
MODEL = 'deepseek-v41-flash-1017'

# Repos that continue or split off a benchmark repo (lineage): excluded with the benchmark's 98 repos.
LINEAGE = {'materialsproject/pymatgen', 'materialsproject/pymatgen-core', 'poliastro/poliastro',
           'pleiades-astro/hapsira', 'marrink-lab/polyply_1.0', 'marrink-lab/polyply'}


def bench_repos():
    """owner/name (lowercase) of every SWE-bench Science repo plus lineage: never mined or used."""
    out = {r['repository_url'].rstrip('/').split('github.com/')[1].lower() for r in csv.DictReader(open(BENCH_TASKS))}
    return out | {x.lower() for x in LINEAGE}


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False))
    tmp.replace(path)


def gh(args, tries=5, limit_waits=45):
    """gh api ... -> parsed JSON, None on persistent failure. Rate limits are waited out (up to ~1.5 h, not counted
    as tries): the hourly core budget is shared by every thread."""
    a = 0
    while a < tries:
        r = subprocess.run(['gh', 'api'] + args, capture_output=True, text=True)
        if r.returncode == 0:
            try:
                return json.loads(r.stdout) if r.stdout.strip() else {}
            except ValueError:
                return None
        err = r.stderr.lower()
        if ('rate limit' in err or 'secondary' in err or 'abuse' in err) and limit_waits > 0:
            limit_waits -= 1
            time.sleep(120)
            continue
        if 'not found' in err or '404' in err or '422' in err:
            return None
        a += 1
        time.sleep(3 * (a + 1))
    return None


class LLM:
    """Round-robin over the URLs of the named serving dirs (endpoints.json, re-read every minute). Thread-safe."""

    def __init__(self, names, timeout=1800):
        self.names = [n.strip() for n in names.split(',') if n.strip()]
        self.timeout, self.urls, self.at, self.lock, self.i = timeout, [], 0, threading.Lock(), 0
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def url(self):
        with self.lock:
            if time.time() - self.at > 60 or not self.urls:
                urls = []
                for n in self.names:
                    if n.startswith('http'):
                        urls.append(n.rstrip('/'))
                        continue
                    f = serving.registry_root() / n / 'endpoints.json'   # $TASKSYNTH_SERVING_ROOT, else production
                    ep = read_json(f, {})
                    if ep and time.time() - f.stat().st_mtime < 600:
                        urls += [u.rstrip('/') for u in ep.get('urls', [])]
                if urls:
                    self.urls = urls
                self.at = time.time()
            self.i += 1
            return self.urls[self.i % len(self.urls)]

    def chat(self, prompt, thinking=False, effort='high', max_tokens=None, temperature=0.3):
        body = {'model': MODEL, 'temperature': temperature, 'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': max_tokens or (16000 if thinking else 400),
                'chat_template_kwargs': {'thinking': thinking, **({'reasoning_effort': effort} if thinking else {})}}
        req = urllib.request.Request(self.url() + '/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with self.opener.open(req, timeout=self.timeout) as r:
            out = json.load(r)
        return out['choices'][0]['message'].get('content') or '', out.get('usage', {})

    def json(self, prompt, tries=4, **kw):
        err = ''
        for a in range(tries):
            try:
                txt, usage = self.chat(prompt, **kw)
                m = re.search(r'\{.*\}', txt, re.S)
                return json.loads(m.group(0)), usage
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:300]
                time.sleep(2 * (a + 1) + random.random())
        return {'error': err}, {}


# ------------------------------------------------------------------------------------------------------ admission
def web_diff(repo, number, tries=4):
    """A PR's unified diff from GitHub's web diff endpoint (identical to the API's .diff media type, but it costs no
    REST quota, which other sessions share). None when unavailable."""
    import urllib.error
    url = f'https://patch-diff.githubusercontent.com/raw/{repo}/pull/{number}.diff'
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                text = r.read().decode('utf-8', 'ignore')
                return text if text.startswith('diff --git') else None
        except urllib.error.HTTPError as e:
            if e.code in (404, 406, 422):
                return None
            time.sleep(10 * (a + 1))
        except OSError:
            time.sleep(10 * (a + 1))
    return None


DIFF_CACHE = ROOT / 'select' / 'diffs'


def pr_diff(repo, number):
    """Cached PR diff (select/diffs): the web endpoint first, the REST .diff media type as fallback."""
    p = DIFF_CACHE / f'{repo.replace("/", "__")}__{number}.diff'
    if p.exists():
        return p.read_text()
    text = web_diff(repo, number)
    if not text:
        r = subprocess.run(['gh', 'api', f'repos/{repo}/pulls/{number}', '-H', 'Accept: application/vnd.github.v3.diff'],
                           capture_output=True, text=True)
        text = r.stdout if r.returncode == 0 and r.stdout.startswith('diff --git') else None
    if text:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return text


def _waiting_admission():
    from task_synthesis.deepswe.common import Admission as Base

    class WaitingAdmission(Base):
        """Base admission (running+waiting under target per server) and, for the servers' owner (ds, 2026-12-03):
        hold new sessions while requests have been WAITING on any server for more than HOLD_S seconds."""
        HOLD_S = 60

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.waiting_since, self.w_at, self.w = None, 0, 0

        async def waiting(self):
            import asyncio
            if time.time() - self.w_at < 10:
                return self.w

            def read(u):
                base = u.rstrip('/').removesuffix('/v1')
                op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                try:
                    t = op.open(base + '/metrics', timeout=30).read().decode()
                except OSError:
                    return 0
                return sum(float(x.split()[-1]) for x in t.splitlines() if x.startswith('vllm:num_requests_waiting{'))
            vals = await asyncio.gather(*(asyncio.to_thread(read, u) for u in list(self.endpoint.load)))
            self.w, self.w_at = max(vals) if vals else 0, time.time()
            return self.w

        async def wait(self):
            import asyncio
            while True:
                w = await self.waiting()
                now = time.time()
                self.waiting_since = (self.waiting_since or now) if w > 0 else None
                if self.waiting_since and now - self.waiting_since > self.HOLD_S:
                    await asyncio.sleep(15)
                    continue
                return await super().wait()
    return WaitingAdmission


def Admission(*a, **kw):  # noqa: N802
    return _waiting_admission()(*a, **kw)
