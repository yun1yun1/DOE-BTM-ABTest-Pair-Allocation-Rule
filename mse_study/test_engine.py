"""Check engine.cpp against the reference implementation in ../code/btplan.

With ties resolved in item order, no exchange step and tight fits, both programs
must ask the same questions in the same order and return the same estimates.
"""
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from btplan import constraints, policy as ref_policy, simulation as ref  # noqa: E402
from btsim import COLS, Env, Policy, trace, world  # noqa: E402


class FirstTie:
    def integers(self, *a, **k):
        return 0


def relaxed(env):
    """The reference knows strict limits only: shift its lower and upper limits by the slack."""
    def make(cls, items, M, floor=False, ceil=False, seconds=10.):
        m = len(items)
        q = min(M, m * (m - 1) // 2)
        top = min(q, max(0, m - 1))
        lo = max(0, 2 * q // m - (int(floor) - 1)) if m and floor else 0
        hi = min(top, (2 * q + m - 1) // m + int(ceil) - 1) if m and ceil else top
        return cls(tuple(sorted(items)), q, lo, hi, seconds)
    return classmethod(make)


def stage1_order(name):
    """Keys of the two Stage 1 rules added here, on top of the reference's greedy search."""
    original = ref_policy._greedy
    def greedy(t, H, size, counts, info, rule, first, rng, pool=None):
        if not first or name not in ("count", "join"):
            return original(t, H, size, counts, info, rule, first, rng, pool)
        B, N = (), counts.copy()
        for _ in range(size):
            lab, ex = ref_policy.labels(N), N.sum(1)
            key = lambda e: (lab[e[0]] == lab[e[1]],) + ((N[e], ex[e[0]] + ex[e[1]]) if name == "count" else ())
            for e in sorted(t.available(H + B), key=key):
                if t.can_finish(H + B + (e,)):
                    break
            B += (e,)
            N[e] += 1
            N[e[::-1]] += 1
        return B
    return original, greedy


def compare(env, pol, seed, rep):
    beta, sets, u = world(env, seed, rep, True)
    w = ref.World(beta, tuple(tuple(map(int, np.flatnonzero(s))) for s in sets), u,
                  np.zeros((env.K, env.M), int))
    e = ref.Environment(n=env.n, testers=env.K, M=env.M, floor=env.lower, ceil=env.upper, mu=env.mu,
                        sigma=env.sigma, gamma=env.gamma, span=env.span or None)
    p = ref.Policy("x", {"exposure": "exp", "count": "connect", "join": "connect"}.get(pol.stage1, pol.stage1), pol.trigger,
                   None if pol.trigger in ("connected", "never") else pol.theta, pol.rule,
                   "remaining" if pol.scope == "all" else "batch", pol.batch or "all")
    lim = ref.Limits(enumerate_max=1, exchange_max=0, fit_tol=1e-9)
    original = ref_policy.np.random.default_rng
    ref_policy.np.random.default_rng = lambda *a: FirstTie()
    make = constraints.Tester.__dict__["make"]
    constraints.Tester.make = relaxed(env)
    greedy, ref_policy._greedy = stage1_order(pol.stage1)
    try:
        r = ref.run(e, w, p, lim, trace=True)
    finally:
        ref_policy.np.random.default_rng = original
        constraints.Tester.make = make
        ref_policy._greedy = greedy
    # The order inside a batch is arbitrary: no answer arrives until the batch is complete.
    theirs, cuts = [], [0]
    for b in r["batches"]:
        theirs += sorted((b["k"], *q, a) for q, a in zip(b["pairs"], b["responses"]))
        cuts.append(len(theirs))
    log, out = trace(env, pol, seed, rep, exchange=0, mode=4 | 2)
    mine = [tuple(map(int, x[:4])) for x in log]
    mine = [x for a, b in zip(cuts, cuts[1:]) for x in sorted(mine[a:b])]
    o = dict(zip(COLS, out))
    first = next((i for i, (a, b) in enumerate(zip(theirs, mine)) if a != b), None)
    same = theirs == mine
    dm = abs((r["mse"] or 0) - (0 if np.isnan(o["mse"]) else o["mse"]))
    ok_counts = (r["connected_at"] or -1) == o["connected_at"] and (pol.batch != 1 or r["forced"] == o["forced"])
    return same, first, len(theirs), dm, ok_counts, r["status"], r["elapsed"], o["seconds"]


if __name__ == "__main__":
    bad = total = 0
    envs = [Env(10, 12, 10, lo, hi, .5, .5, g, span=s) for lo, hi in product((0, 1), repeat=2) for g, s in ((0., np.log(19)), (1., 0.))]
    envs += [Env(20, 20, 12, 1, 1, .4), Env(20, 20, 20, 0, 1, .5, 1., 1.)]
    pols = [Policy(rule=r, scope=s, batch=b) for r, s, b in
            [("A", "all", 1), ("A", "batch", 1), ("D", "all", 1), ("D", "batch", 1), ("v", "batch", 1), ("w", "batch", 1),
             ("conn", "batch", 1), ("exp", "batch", 1), ("A", "batch", 5), ("D", "all", 5), ("v", "batch", 5), ("conn", "batch", 5), ("A", "all", 0)]]
    pols += [Policy("exposure", "exp", 5, "A"), Policy("connect", "testers", 6, "D"), Policy("connect", "A", .4, "A"),
             Policy("connect", "v", 1.5, "D"), Policy("connect", "D", .5, "A"), Policy("connect", "conn", .8, "A"), Policy("connect", "w", .02, "A")]
    cases = [(env, pol) for env in envs for pol in pols]
    loose = [Env(10, 12, 10, 2, 2, .6), Env(12, 14, 10, 3, 3, .6), Env(20, 20, 12, 2, 3, .5), Env(20, 20, 20, 3, 2, .4, 1., 1.), Env(10, 12, 10, 1, 1, 1.)]
    new = [Policy(s, t, x, r, "all" if r == "A" else "batch", b) for s in ("count", "join") for t, x, r, b in
           (("connected", 0, "A", 1), ("exp", 4, "v", 1), ("testers", 6, "conn", 5), ("never", 0, "random", 1), ("exp", 3, "exp", 0))]
    cases += [(env, pol) for env in loose for pol in pols[:13] + new] + [(env, pol) for env in envs[::2] for pol in new]
    for env, pol in cases:
        if True:
            for rep in range(2):
                same, first, k, dm, cnt, status, t0, t1 = compare(env, pol, 7, rep)
                total += 1
                if not same or dm > 1e-8 or not cnt:
                    bad += 1
                    print("DIFF", env.n, env.lower, env.upper, env.gamma, pol, rep, "first", first, "/", k, "dmse", dm, cnt, status)
    print(f"{total - bad}/{total} surveys identical")
