"""§3.2 tester-level feasibility and Appendix A offline connectivity."""
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from math import comb
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .model import Edges, labels


class AllocationError(RuntimeError):
    pass


def _integer_solution(size, rows, seconds):
    """Sparse binary feasibility. Never turn a timeout into infeasibility."""
    ii, jj, low, high = [], [], [], []
    for r, (indices, lo, hi) in enumerate(rows):
        jj.extend(indices)
        ii.extend([r] * len(indices))
        low.append(lo)
        high.append(hi)
    mat = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(low), size)).tocsc()
    if seconds <= 0:
        return "unknown", None
    result = milp(np.zeros(size), integrality=np.ones(size), bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(mat, low, high),
                  options={"time_limit": seconds})
    if result.x is not None:
        x = np.rint(result.x)
        y = mat @ x
        if (np.all((x == 0) | (x == 1)) and np.all(y >= low) and np.all(y <= high)):
            return "feasible", x
    return ("impossible" if result.status == 2 else "unknown"), None


@dataclass
class Tester:
    items: tuple[int, ...]
    q: int
    lower: int
    upper: int
    seconds: float = 10.
    edges: Edges = field(init=False)
    _memo: dict = field(default_factory=dict, repr=False, init=False)
    retries: int = field(default=0, init=False)

    def __post_init__(self):
        m = len(self.items)
        if (tuple(sorted(set(self.items))) != self.items or self.q > comb(m, 2)
                or not 0 <= self.lower <= self.upper <= min(self.q, max(0, m - 1))
                or not self.lower * m <= 2 * self.q <= self.upper * m):
            raise ValueError("Invalid item set, quota or exposure limits")
        self.edges = tuple(combinations(self.items, 2))
        self._all = frozenset(self.edges)

    @classmethod
    def make(cls, items, M, floor=False, ceil=False, seconds=10.):
        items = tuple(sorted(items))
        m = len(items)
        q = min(M, comb(m, 2))
        lo = 2 * q // m if m and floor else 0
        hi = (2 * q + m - 1) // m if m and ceil else min(q, max(0, m - 1))
        return cls(items, q, lo, hi, seconds)

    def valid(self, G):
        if len(G) != self.q or len(set(G)) != self.q or not self._all.issuperset(G):
            return False
        d = Counter(i for e in G for i in e)
        return all(self.lower <= d[i] <= self.upper for i in self.items)

    def available(self, H):
        used = set(H)
        d = Counter(i for e in H for i in e)
        return tuple(e for e in self.edges if e not in used
                     and d[e[0]] < self.upper and d[e[1]] < self.upper)

    def can_finish(self, fixed):
        """Existence of a completion containing the ENTIRE fixed prefix."""
        H = frozenset(fixed)
        if len(H) != len(fixed) or len(H) > self.q or not H <= self._all:
            return False
        if self.q == len(self.edges) or (self.lower == 0 and
                self.upper == min(self.q, len(self.items) - 1)):
            return True
        if H not in self._memo:
            self._memo[H] = self._check(H)
        return self._memo[H]

    def _check(self, H):
        r = self.q - len(H)
        if not r:
            return self.valid(H)
        d = Counter(i for e in H for i in e)
        lo = {i: max(0, self.lower - d[i]) for i in self.items}
        hi = {i: min(r, self.upper - d[i]) for i in self.items}
        if (any(lo[i] > hi[i] for i in self.items)
                or not sum(lo.values()) <= 2 * r <= sum(hi.values())):
            return False
        # For upper=1 the remaining unsaturated vertices form a clique.
        if self.upper == 1:
            return True
        # Sufficient witness: finish using only vertices that have never appeared.
        if not any(lo.values()):
            m = len(self.items) - len(d)
            if m * min(m - 1, self.upper) >= 2 * r:
                return True
        free = self.available(H)
        if len(free) < r:
            return False
        if comb(len(free), r) <= 128:
            return any(self.valid((*H, *S)) for S in combinations(free, r))
        # A concrete greedy completion is a certificate. Failure of the greedy
        # construction is inconclusive and always falls through to the MILP.
        if self._witness(H, d.copy(), r):
            return True
        # Branch on a required vertex first. Exhaustion is a proof of
        # infeasibility. If the work cap is hit, defer to the MILP.
        proof = self._small_search(free, lo, hi, r)
        if proof is not None:
            return proof
        rows = [(list(range(len(free))), r, r)]
        for i in self.items:
            rows.append(([j for j, e in enumerate(free) if i in e], lo[i], hi[i]))
        status, _ = _integer_solution(len(free), rows, self.seconds)
        if status == "unknown":
            self.retries += 1
            status, _ = _integer_solution(len(free), rows, 2 * self.seconds)
        if status == "unknown":
            raise AllocationError("Completion MILP unresolved after retry")
        return status == "feasible"

    @staticmethod
    def _small_search(edges, lo, hi, r, budget=48):
        def search(free, remaining):
            nonlocal budget
            budget -= 1
            if budget < 0:
                return None
            if remaining == 0:
                return max(lo.values()) <= 0
            if len(free) < remaining:
                return False
            deg = Counter(i for e in free for i in e)
            if any(deg[i] < lo[i] for i in lo):
                return False
            if sum(min(hi[i], deg[i], remaining) for i in hi) < 2 * remaining:
                return False
            need = sum(max(0, v) for v in lo.values())
            if need > 2 * remaining:
                return False
            if need:
                must = min((i for i in lo if lo[i] > 0), key=lambda i: deg[i] - lo[i])
                options = [e for e in free if must in e]
            else:
                options = list(free)
            options.sort(key=lambda e: (lo[e[0]] + lo[e[1]], hi[e[0]] + hi[e[1]]),
                         reverse=True)
            skipped = set()
            for i, j in options:
                skipped.add((i, j))
                if need - (lo[i] > 0) - (lo[j] > 0) > 2 * (remaining - 1):
                    continue
                for u in (i, j):
                    lo[u] -= 1
                    hi[u] -= 1
                rest = [e for e in free if e not in skipped and hi[e[0]] and hi[e[1]]]
                found = search(rest, remaining - 1)
                for u in (i, j):
                    lo[u] += 1
                    hi[u] += 1
                if found is not False:
                    return found
            return False

        return search(edges, r)

    def _witness(self, H, d, remaining):
        used = set(H)
        for _ in range(remaining):
            order = sorted((i for i in self.items if d[i] < self.upper), key=d.__getitem__)
            for i, j in combinations(order, 2):
                pair = (i, j) if i < j else (j, i)
                if pair not in used:
                    used.add(pair)
                    d[i] += 1
                    d[j] += 1
                    break
            else:
                return None
        return used if self.valid(used) else None

    def actions(self, H, b):
        for S in combinations(self.available(H), min(b, self.q - len(H))):
            if self.can_finish((*H, *S)):
                yield S


def offline(n, testers, seconds=30.):
    """Cut generation: separate every disconnected component of each witness."""
    if sum(t.q for t in testers) < n - 1:
        return "impossible"
    all_edges, rows = [], []
    for t in testers:
        if not t.q:
            continue
        start = len(all_edges)
        all_edges.extend(t.edges)
        rows.append((list(range(start, len(all_edges))), t.q, t.q))
        for i in t.items:
            rows.append(([start + j for j, e in enumerate(t.edges) if i in e],
                         t.lower, t.upper))
    i, j = np.asarray(all_edges).T

    def parts(keep):
        A = np.zeros((n, n))
        A[i[keep], j[keep]] = 1
        return labels(A + A.T)

    if parts(slice(None)).any():
        return "impossible"
    deadline = perf_counter() + seconds
    while perf_counter() < deadline:
        status, x = _integer_solution(len(i), rows, deadline - perf_counter())
        if status != "feasible":
            return status
        component = parts(x > .5)
        if not component.any():
            return "feasible"
        for c in np.unique(component):
            cross = (component[i] == c) != (component[j] == c)
            rows.append((np.flatnonzero(cross).tolist(), 1, np.inf))
    return "unknown"
