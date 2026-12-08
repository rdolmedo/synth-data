"""Shared constants of the DeepSeek-teacher campaign (m5ds): paths, the Super campaign's budgets, DeepSeek's request
settings, engine selection from a serving registry."""
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path

ROOT = Path('/data/aai/m5ds')
TASKS = ROOT / 'tasks'
SERVING = Path('/data/aai/tbench/tasksynth/serving')
L = Path('/data/aai/m5/ladder')                       # the Super campaign (read only)
V = Path('/data/aai/m5/validation')
M5L2 = L / 'sft' / 'data' / 'm5l2-full'                   # the Super mixture whose tasks we replicate

FLAT = ('omniscience', 'gdppdf', 'hle', 'scicode')        # single-turn (SciCode: chains of single-turn steps)
PI = ('gdpval', 'critpt', 'tbsci_lite', 'tb')
SOURCES = FLAT + PI

# Train caps (ceil train p90 of Super's own traces, Super tokens) and finishing allowances: the Super campaign's
# (t2/gen_flat.py, t2/launch_pi.py, finish/launch_pi.py, tb/build_finish_inputs.py). DeepSeek counts them in Super
# tokens of the generated body (response_budget token_counting 'super'), so every teacher gets the same amount of text.
TRAIN_CAP = {'omniscience': 8169, 'gdppdf': 9884, 'hle': 53844, 'scicode': 14794,
             'gdpval': 81894, 'critpt': 58674, 'tbsci_lite': 100680, 'tb': 57414}
ALLOW = {'omniscience': 10000, 'gdppdf': 5000, 'hle': 32000, 'scicode': 7000,
         'gdpval': 17000, 'critpt': 23000, 'tbsci_lite': 23000, 'tb': 17000}
WINDOW = 131072
# Pi: the teacher's max_tokens headroom over a turn's budget cap (response_budget 'teacher_headroom', opt-in; coordinator
# 11-21, #578): DeepSeek needs up to ~1.09x Super's tokens on some text, so asked for the cap itself a turn could stop
# natively below the Super cap (the warning then landed one turn late, on a stub). Replies are clipped and charged at the
# cap in Super tokens of the template body, as gen_flat does for single-turn. The trace runs and the finishing rounds
# must use the same value.
TEACHER_HEADROOM = 1.15
ATTEMPTS = 4      # finishing attempts from the same cut (user 11-15: k=4; a non-finisher keeps its last attempt)
M = 2             # independent traces per task

TEACHER = 'deepseek-v41-flash-1017'
# Sampling: the teacher spec's recommended settings (synth/teachers/deepseek-v41-flash-1017.toml [request]):
# temperature 1.0, top_p 0.95, thinking on. Effort: "max" (= 100 in the V4.1 encoder; coordinator decision 2026-11-21,
# #578): max is how the pipeline runs DeepSeek as a generator (the spec's synthesis default), and Super ran in its full
# reasoning mode, so DeepSeek at its full mode is the like-for-like teacher comparison. The pilot ran "high" (the model's
# default; pilot/gen_max measured max at 1.1-2.0x the generated tokens of high); its traces stay pilot-only.
EFFORT = 'max'
SAMPLING = {'temperature': 1.0, 'top_p': 0.95}
TEMPLATE_KW = {'thinking': True, 'reasoning_effort': EFFORT, 'drop_thinking': False}


def parse_line(line):
    """One gen output record from a jsonl line; a torn write with the next record appended to it yields that next
    record (the torn one is regenerated on resume); None if nothing parses."""
    try:
        return json.loads(line)
    except ValueError:
        j = line.rfind('{"id": ')
        try:
            return json.loads(line[j:]) if j > 0 else None
        except ValueError:
            return None


def order_key(group, seed=0):
    """assemble.py's task order for the M5 sources (budgets are prefixes of it)."""
    return hashlib.sha256(f'{seed}:{group}'.encode()).hexdigest()


class Engines:
    """Serving registries' endpoints (re-read every 60 s); an item is pinned to one URL by its key. A registry entry
    'file:<path>' names a file with one registry per line, re-read with the endpoints: servers join or leave a running
    generator by editing it (in-flight requests finish where they are)."""

    def __init__(self, registries):
        self.regs = registries if isinstance(registries, (list, tuple)) else [registries]
        self.t, self.ep = 0, None

    def names(self):
        """[(registry, weight)]: a file line is 'name [weight]' (weight = the server's share of a 4xB200 one,
        default 1; e.g. 0.5 for a 2xB200 server)."""
        out = []
        for r in self.regs:
            if not r.startswith('file:'):
                out.append((r, 1.0))
                continue
            try:
                lines = open(r[5:]).read().splitlines()
            except OSError:
                return None   # unreadable: the caller keeps its last live set
            for x in lines:   # one bad line never drops the servers after it
                f = x.split('#')[0].split()
                if not f:
                    continue
                try:
                    w = float(f[1]) if len(f) > 1 else 1.0
                except ValueError:
                    w = None
                if w is None or not math.isfinite(w) or w <= 0:
                    print(f'registry file {r[5:]}: ignoring line {x!r}', flush=True)
                    continue
                out.append((f[0], w))
        return out

    def get(self):
        if time.time() - self.t > 60 or self.ep is None:
            names = self.names()
            if names is None:   # registry file unreadable: keep the last live set
                if self.ep is None:
                    raise RuntimeError(f'no live endpoints in {self.regs}')
                return self.ep
            eps = []
            for r, w in names:
                p = SERVING / r / 'endpoints.json'
                try:
                    e = json.loads(p.read_text())
                    if time.time() - p.stat().st_mtime < 300:
                        eps.append((e, w / max(1, len(e['urls']))))
                except (OSError, ValueError):
                    pass
            if eps:
                urls = [(u, w) for e, w in eps for u in e['urls']]
                self.ep = {'served_name': eps[0][0]['served_name'], 'urls': [u for u, _ in urls],
                           'weights': [w for _, w in urls], 'capacity': sum(w for _, w in urls)}
            else:   # every server left (moved to Pi, released) or went stale: wait, never route to the old set
                self.ep = None
            self.t = time.time()
        if self.ep is None:
            raise RuntimeError(f'no live endpoints in {self.regs}')
        return self.ep

    def pick(self, key):
        """The URL for `key`: a stable hash point in [0, total weight), so a server gets work in its weight's share."""
        ep = self.get()
        x = int(hashlib.sha256(key.encode()).hexdigest(), 16) / 2 ** 256 * ep['capacity']
        for u, w in zip(ep['urls'], ep['weights']):
            x -= w
            if x < 0:
                return u, ep['served_name']
        return ep['urls'][-1], ep['served_name']


def post(url, body, timeout=21600):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read())
