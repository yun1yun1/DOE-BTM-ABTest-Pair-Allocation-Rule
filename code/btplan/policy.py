"""Online policy. The public decision API accepts no truth or future tester data."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import comb, isfinite

import numpy as np

from .constraints import AllocationError, Tester
from .model import Edges, Info, labels

EPS = 1e-11
LOWER_IS_BETTER = {"A", "v", "w"}
FIT_TRIGGERS = {"A", "v", "D", "conn", "w"}
STAGE1 = ("connect", "exp", "random")
STAGE2 = ("A", "D", "v", "w", "conn", "exp", "random")


@dataclass(frozen=True)
class Limits:
    enumerate_max: int = 500
    exchange_max: int = 64
    fit_tol: float = 1e-8
    milp_seconds: float = 10.
    offline_seconds: float = 30.

    def __post_init__(self):
        if (self.enumerate_max < 1 or self.exchange_max < 0 or self.fit_tol <= 0
                or self.milp_seconds <= 0 or self.offline_seconds < 0):
            raise ValueError("Invalid numerical limits")


@dataclass(frozen=True)
class Policy:
    name: str = "proposed"
    stage1: str = "connect"
    trigger: str = "connected"
    theta: float | None = None
    rule: str = "A"
    scope: str = "remaining"
    batch: int | str = 1

    def __post_init__(self):
        if self.stage1 not in STAGE1 or self.rule not in STAGE2:
            raise ValueError("Unknown allocation rule")
        if self.scope not in ("remaining", "batch"):
            raise ValueError("Unknown scope")
        if self.scope == "remaining" and self.rule not in ("A", "D"):
            raise ValueError("Joint planning is defined for A and D only")
        if self.batch != "all" and (type(self.batch) is not int or self.batch < 1):
            raise ValueError("Use a positive integer or 'all'")
        if self.trigger not in FIT_TRIGGERS | {"exp", "testers", "connected", "never"}:
            raise ValueError("Unknown trigger")
        if self.trigger in {"connected", "never"}:
            if self.theta is not None:
                raise ValueError("Unnecessary threshold")
        elif self.theta is None or not isfinite(self.theta):
            raise ValueError("Specify one finite threshold")

    def ready(self, connected, metrics):
        if not connected or self.trigger == "never":
            return False
        if self.trigger == "connected":
            return True
        value = metrics.get(self.trigger)
        if value is None:
            return False
        if self.trigger in LOWER_IS_BETTER:
            return value <= self.theta + EPS
        return value >= self.theta - EPS


@dataclass
class Decision:
    batch: Edges
    plan: Edges = ()
    searches: tuple = ()


def feasible_pairs(t, fixed):
    """Prove feasibility by degree-preserving swaps, then check unresolved pairs.

    A swap replaces ix and jy by ij and xy without altering any degree or
    removing a fixed edge. This is a sufficient certificate only.
    """
    candidates = t.available(fixed)
    if (t.q == len(t.edges) or
            (not t.lower and t.upper == min(t.q, len(t.items)-1))):
        return candidates
    H = set(fixed)
    d = Counter(i for e in H for i in e)
    witness = t._witness(H, d, t.q - len(H))
    verified = set()
    if witness:
        verified = witness - H
        adj = {i: [] for i in t.items}
        for i, j in verified:
            adj[i].append(j)
            adj[j].append(i)
        for i, j in candidates:
            if (i, j) in verified:
                continue
            if any(x != y and ((x, y) if x < y else (y, x)) not in witness
                   for x in adj[i] for y in adj[j]):
                verified.add((i, j))
    used = {i for edge in fixed for i in edge}
    known = {}
    result = []
    for i, j in candidates:
        signature = tuple(sorted((i if i in used else -1, j if j in used else -1)))
        if (i, j) in verified:
            known[signature] = True
        if signature not in known:
            known[signature] = t.can_finish((*fixed, (i, j)))
        if known[signature]:
            result.append((i, j))
    return tuple(result)


def _choose(candidates, counts, info, rule, first_stage, rng):
    if not candidates:
        raise AllocationError("No extendable pair")
    if rule == "random":
        return candidates[int(rng.integers(len(candidates)))]
    if first_stage or rule == "exp":
        d = counts.sum(axis=1)
        lab = labels(counts) if rule == "connect" else np.zeros(len(counts))

        def key(e):
            i, j = e
            return (lab[i] == lab[j], d[i] + d[j], counts[i, j] if first_stage else 0)

        keys = list(map(key, candidates))
        best = min(keys)
        ties = [e for e, val in zip(candidates, keys) if val == best]
    else:
        vals = info.scores(candidates, rule)
        ties = [candidates[j] for j in np.flatnonzero(vals >= vals.max() - EPS)]
    return ties[int(rng.integers(len(ties)))]


def _greedy(t, H, size, N, info, rule, first_stage, rng, pool=None):
    temp = N.copy()
    selected = ()
    for _ in range(size):
        # Any subset of a certified full plan is extendable.
        choices = (feasible_pairs(t, H + selected) if pool is None
                   else tuple(e for e in pool if e not in selected))
        i, j = _choose(choices, temp, info, rule, first_stage, rng)
        selected += ((i, j),)
        temp[i, j] += 1
        temp[j, i] += 1
        if not first_stage and info is not None:
            info = info.add((i, j))
    return selected


def _proposal(S, pool, rng, step):
    """Alternate single swaps, two-edge rewiring and general double swaps."""
    outside = tuple(e for e in pool if e not in S)
    if not outside:
        return None
    m = 1 if step % 3 == 0 or min(len(S), len(outside)) < 2 else 2
    cut = tuple(S[i] for i in rng.choice(len(S), m, replace=False))
    if m == 2 and step % 3 == 1:
        (a, b), (c, d) = cut
        if rng.integers(2):
            c, d = d, c
        new = (tuple(sorted((a, c))), tuple(sorted((b, d))))
        if not all(e in outside for e in new):
            return None
    else:
        new = tuple(outside[i] for i in rng.choice(len(outside), m, replace=False))
    return tuple(sorted((set(S) - set(cut)) | set(new)))


def optimize(t, H, size, N, info, rule, limits, rng, plan=None, approximate=False):
    """Search over feasible sets, or subsets of an already feasible plan."""
    pool = t.available(H) if plan is None else tuple(sorted(plan))
    count = comb(len(pool), size)
    if not approximate and (size == 1 or count <= limits.enumerate_max):
        choices = (t.actions(H, size) if plan is None else combinations(pool, size))
        if size == 1:
            choices = ([(e,) for e in feasible_pairs(t, H)] if plan is None
                       else list(choices))
            scores = info.scores([s[0] for s in choices], rule) if choices else []
            values = list(zip(choices, map(float, scores)))
        else:
            values = [(s, info.gain(s, rule)) for s in choices]
        if not values:
            raise AllocationError("Empty feasible action set")
        peak = max(v for _, v in values)
        ties = tuple(s for s, v in values if v >= peak - EPS)
        S = ties[int(rng.integers(len(ties)))]
        return S, dict(method="exact", evaluations=len(values), score=peak, ties=ties)
    S = tuple(sorted(_greedy(t, H, size, N, info, rule, False, rng, plan)))
    peak = initial = info.gain(S, rule)
    evaluations = 1
    for step in range(limits.exchange_max):
        trial = _proposal(S, pool, rng, step)
        if trial is None or (plan is None and not t.can_finish(H + trial)):
            continue
        value = info.gain(trial, rule)
        evaluations += 1
        if value > peak + EPS:
            S, peak = trial, value
    return S, dict(method="exchange", evaluations=evaluations, score=peak,
                   initial=initial, attempts=limits.exchange_max)


def decide(t: Tester, H: Edges, counts: np.ndarray, info: Info | None,
           stage2: bool, policy: Policy, limits: Limits, tie_seed: int) -> Decision:
    """Commit only the returned batch. Replan from scratch at the next call."""
    left = t.q - len(H)
    if left <= 0 or not t.can_finish(H):
        raise AllocationError("Invalid prefix or no comparisons left")
    size = left if policy.batch == "all" else min(policy.batch, left)
    rng = np.random.default_rng(tie_seed)
    if not stage2 or policy.rule not in ("A", "D"):
        rule = policy.rule if stage2 else policy.stage1
        return Decision(_greedy(t, H, size, counts, info, rule, not stage2, rng))
    horizon = left if policy.scope == "remaining" else size
    S, search = optimize(t, H, horizon, counts, info, policy.rule, limits, rng)
    if size == horizon:
        return Decision(S, S, (search,))
    B, sub = optimize(t, H, size, counts, info, policy.rule, limits, rng, plan=S)
    return Decision(B, S, (search, sub))
