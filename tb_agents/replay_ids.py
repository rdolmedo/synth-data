"""Compare a replayed tool result with the stored one when both carry volatile ids (random ids, timestamps).

Used by the response-budget guard's replay (tb_agents/response_budget_proxy.py: finishing rounds re-execute a stored
prefix in a fresh sandbox) and by AutomationBench's equivalence check (aa_evals/automationbench/pi/replay.py).
"""
from __future__ import annotations

import re

# Values the simulated apps draw at random or from the clock (uuid hex, Slack channel ids, Jira keys, Twilio sids,
# Buffer post ids, epoch seconds, wall-clock ISO dates/datetimes, ...): a token that differs between the replay and
# the stored result is accepted as one when both are ISO dates/datetimes, both are numbers of 6+ digits, or both have
# the same length and it has a
# digit (4+ chars) or is long (10+ chars).
DATETIME = r'\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?'
TOKEN = re.compile(DATETIME + r'(?![0-9A-Za-z])|[A-Za-z0-9]+')
_DT = re.compile(DATETIME + '$')


def _volatile(a: str, b: str) -> bool:
    if _DT.match(a) and _DT.match(b):
        return True
    if a.isdigit() and b.isdigit() and min(len(a), len(b)) >= 6:      # random numeric ids (Zoom meeting ids)
        return True
    return len(a) == len(b) and (len(a) >= 10 or (len(a) >= 4 and any(c.isdigit() for c in a + b)))


def align(got: str, stored: str, idmap: dict) -> bool:
    """True when `got` equals `stored` up to volatile tokens (same separators, each differing token pair
    volatile); adds the stored -> got token pairs to `idmap`."""
    if TOKEN.split(got) != TOKEN.split(stored):
        return False
    pairs = [(a, b) for a, b in zip(TOKEN.findall(stored), TOKEN.findall(got)) if a != b]
    if not all(_volatile(a, b) for a, b in pairs):
        return False
    idmap.update(pairs)
    return True


def remap(raw: str, idmap: dict) -> str:
    if not idmap:
        return raw
    return TOKEN.sub(lambda m: idmap.get(m.group(0), m.group(0)), raw)
