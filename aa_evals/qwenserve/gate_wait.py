"""New conversations that actually wait at an admission gate (gate.py GET /gate/status).

`queued_new` alone over-counts: a gate whose engine still has `room` (new agents' worth of KV that may start in the
current period) admits its queued new conversations on its next pass, so they are not held. Clients that pause on a
held gate (pi_eval worker: no new claims while every replica holds; the #344 dispatcher: no new credit) must count
only the excess over that room, or a replica with room and an idle lane stay paused behind each other's queue.
Seen in sftx (11-26/27, 4 times): q38-main replica 1 had room 16 and 3 queued new conversations, replica 0 room 0 and
4 queued; every Pi lane paused (TB2.1, the longest attempts, at 0 in flight with 57 pending) while the GPU had room.

    waiting_new(status) = max(0, queued_new - room)      room: the top-level engine's, or the sum over a pooled gate's
                                                         `engines`; a status without room keeps the old count."""
from __future__ import annotations


def room(status: dict) -> int | None:
    """New conversations the gate may admit now: a single engine's `room`, or the sum over a pooled gate's engines;
    None when the status carries none (older gates, or an engine not measured yet)."""
    engines = status.get('engines')
    if isinstance(engines, list) and len(engines) > 1:
        rooms = [e.get('room') for e in engines if isinstance(e, dict)]
        if rooms and all(isinstance(r, (int, float)) for r in rooms):
            return int(sum(max(0, r) for r in rooms))
        return None
    r = status.get('room')
    return int(max(0, r)) if isinstance(r, (int, float)) else None


def waiting_new(status: dict) -> int:
    """New conversations queued at the gate beyond what its current room admits (0 when the queue fits)."""
    q = int(status.get('queued_new') or 0)
    r = room(status)
    return q if r is None else max(0, q - r)
