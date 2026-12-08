"""Bradley-Terry Elo from pairwise results (AA v2.1: BT/Crowd-BT by MLE, ties as half-wins, an anchored scale).

Players are strings ('expert', or '<run_id>' for a model run). Each observation is (a, b, s, w): a's score s in
{1, 0.5, 0} against b with weight w (a match judged in both orders contributes two half-weight observations).
P(a beats b) = 1 / (1 + 10^((R_b - R_a) / 400)). One player is pinned (`anchor`), the rest are fitted.

Our anchor (#183, approved): the human expert deliverable at 968, which is AA v2's "Human Baseline (1,000)" moved
onto the v2.1 scale (v2.1 re-pinned DeepSeek V4.1 Flash (max) from 1632.1 to 1600; the 18 models in both the
09-15 and 09-20 snapshots moved by a median of -31.4, sd 9). AA's Crowd-BT judge-quality term is not used: one judge.
CIs: a bootstrap over tasks (all of a task's observations together), seed fixed.
"""
from __future__ import annotations

import math

import numpy as np

EXPERT = 'expert'
EXPERT_ELO = 968.0
SCALE = 400.0 / math.log(10.0)


def fit(obs: list[tuple[str, str, float, float]], anchor: str = EXPERT, anchor_elo: float = EXPERT_ELO,
        iters: int = 200, prior: float = 1e-3) -> dict[str, float]:
    """MLE ratings (a tiny ridge `prior` keeps a player who won or lost everything finite)."""
    players = sorted({p for a, b, _, _ in obs for p in (a, b)})
    if anchor not in players:
        players.append(anchor)
    idx = {p: i for i, p in enumerate(players)}
    free = [i for i, p in enumerate(players) if p != anchor]
    if not obs or not free:
        return {anchor: anchor_elo}
    A = np.array([idx[a] for a, _, _, _ in obs])
    B = np.array([idx[b] for _, b, _, _ in obs])
    S = np.array([s for _, _, s, _ in obs], dtype=float)
    W = np.array([w for _, _, _, w in obs], dtype=float)
    theta = np.zeros(len(players))   # natural-log scale, anchor at 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(theta[A] - theta[B])))
        r = W * (S - p)
        g = np.zeros(len(players))
        np.add.at(g, A, r)
        np.add.at(g, B, -r)
        h = W * p * (1 - p)
        H = np.zeros((len(players), len(players)))
        np.add.at(H, (A, A), -h)
        np.add.at(H, (B, B), -h)
        np.add.at(H, (A, B), h)
        np.add.at(H, (B, A), h)
        g -= prior * theta
        H -= prior * np.eye(len(players))
        gf, Hf = g[free], H[np.ix_(free, free)]
        step = np.linalg.solve(Hf, -gf)
        theta[free] += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return {p: anchor_elo + SCALE * theta[idx[p]] for p in players}


def fit_fixed(obs: list[tuple[str, str, float, float]], fixed: dict[str, float], iters: int = 500,
              prior: float = 1e-3, max_step: float = 2.0) -> dict[str, float]:
    """MLE ratings of the players not in `fixed`, the others held at their given Elo (AAI-open v0.4: a model placed
    against the frozen leaderboard table). The same tiny ridge `prior` as fit(), toward the mean of the fixed ratings,
    keeps a player who won or lost everything finite. Newton steps are capped at `max_step` (natural-log units) and
    backtracked until the penalized log-likelihood does not fall: with near-total losses plain Newton jumps between 0
    and the far tail and can diverge (a Snowflake placement estimate reached 348,472 on 2026-11-29). Returns every
    player's rating (fixed ones unchanged)."""
    players = sorted({p for a, b, _, _ in obs for p in (a, b)} | set(fixed))
    free = [p for p in players if p not in fixed]
    if not free:
        return {p: float(fixed[p]) for p in players}
    ref = float(np.mean(list(fixed.values()))) if fixed else 0.0
    idx = {p: i for i, p in enumerate(players)}
    theta = np.array([(fixed[p] - ref) / SCALE if p in fixed else 0.0 for p in players])
    fi = np.array([idx[p] for p in free])
    if obs:
        A = np.array([idx[a] for a, _, _, _ in obs])
        B = np.array([idx[b] for _, b, _, _ in obs])
        S = np.array([s for _, _, s, _ in obs], dtype=float)
        W = np.array([w for _, _, _, w in obs], dtype=float)

    def objective(th):
        x = th[A] - th[B]
        return float(np.sum(W * (-S * np.logaddexp(0, -x) - (1 - S) * np.logaddexp(0, x)))
                     - 0.5 * prior * np.sum(th[fi] ** 2))

    for _ in range(iters if obs else 0):
        x = np.clip(theta[A] - theta[B], -60, 60)
        p = 1 / (1 + np.exp(-x))
        r = W * (S - p)
        g = np.zeros(len(players))
        np.add.at(g, A, r)
        np.add.at(g, B, -r)
        h = W * p * (1 - p)
        H = np.zeros((len(players), len(players)))
        np.add.at(H, (A, A), -h)
        np.add.at(H, (B, B), -h)
        np.add.at(H, (A, B), h)
        np.add.at(H, (B, A), h)
        g -= prior * theta
        H -= prior * np.eye(len(players))
        step = np.linalg.solve(H[np.ix_(fi, fi)], -g[fi])
        big = np.max(np.abs(step))
        if big > max_step:
            step *= max_step / big
        f0, t = objective(theta), 1.0
        while True:
            trial = theta.copy()
            trial[fi] += t * step
            if objective(trial) >= f0 - 1e-12 or t < 1e-8:
                break
            t /= 2
        theta = trial
        if np.max(np.abs(t * step)) < 1e-10:
            break
    return {p: (float(fixed[p]) if p in fixed else ref + SCALE * float(theta[idx[p]])) for p in players}


def bootstrap(obs_by_task: dict[str, list], n: int = 1000, seed: int = 731, **kw) -> dict[str, tuple[float, float]]:
    """95% percentile CI per player from resampling tasks with replacement."""
    rng = np.random.default_rng(seed)
    tasks = sorted(obs_by_task)
    draws: dict[str, list[float]] = {}
    for _ in range(n):
        pick = rng.integers(0, len(tasks), len(tasks))
        obs = [o for i in pick for o in obs_by_task[tasks[i]]]
        for p, r in fit(obs, **kw).items():
            draws.setdefault(p, []).append(r)
    return {p: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for p, v in draws.items()}


def elo_from_winrate(w: float, opponent_elo: float = EXPERT_ELO) -> float:
    w = min(max(w, 1e-6), 1 - 1e-6)
    return opponent_elo + 400 * math.log10(w / (1 - w))


def winrate_from_elo(r: float, opponent_elo: float = EXPERT_ELO) -> float:
    return 1 / (1 + 10 ** ((opponent_elo - r) / 400))
