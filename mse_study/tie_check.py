"""How far apart were the two choices in the few surveys where the C++ engine and the reference diverge?"""
import numpy as np
from test_engine import *
from btplan.model import firth


def quality(env, pol, rep):
    beta, sets, u = world(env, 7, rep, True)
    log, _ = trace(env, pol, 7, rep, exchange=0, mode=6)
    w = ref.World(beta, tuple(tuple(map(int, np.flatnonzero(s))) for s in sets), u, np.zeros((env.K, env.M), int))
    e = ref.Environment(n=env.n, testers=env.K, M=env.M, floor=env.lower, ceil=env.upper, mu=env.mu, sigma=env.sigma, gamma=env.gamma, span=env.span or None)
    p = ref.Policy("x", "connect", pol.trigger, None if pol.trigger == "connected" else pol.theta, pol.rule, "remaining" if pol.scope == "all" else "batch", pol.batch or "all")
    rng, make = ref_policy.np.random.default_rng, constraints.Tester.__dict__["make"]
    ref_policy.np.random.default_rng = lambda *a: FirstTie()
    constraints.Tester.make = relaxed(env)
    greedy, ref_policy._greedy = stage1_order(pol.stage1)
    r = ref.run(e, w, p, ref.Limits(enumerate_max=1, exchange_max=0, fit_tol=1e-9), trace=True)
    ref_policy.np.random.default_rng, constraints.Tester.make, ref_policy._greedy = rng, make, greedy
    mine = [tuple(map(int, x[:4])) for x in log]
    at = 0
    for b in r["batches"]:
        k = len(b["pairs"])
        a, c = [tuple(q) for q in b["pairs"]], [x[1:3] for x in mine[at:at + k]]
        if sorted(a) != sorted(c):
            break
        at += k
    W = np.zeros((env.n, env.n))
    for _, i, j, y in mine[:at]:
        W[(i, j) if y else (j, i)] += 1
    est, N = firth(W, tol=1e-11), W + W.T
    pr = 1 / (1 + np.exp(est[None] - est[:, None]))
    v = pr * (1 - pr)
    first = next(x for x in range(k) if a[x] != c[x])
    for q in a[:first]:
        N[q] += 1
        N[q[::-1]] += 1
    def score(q):
        if pol.rule == "w":
            return v[q]
        M = N.copy(); M[q] += 1; M[q[::-1]] += 1
        L = np.diag((M * v).sum(1)) - M * v
        ev = np.linalg.eigvalsh(L)
        return ev[1] if pol.rule == "conn" else -np.trace(np.linalg.pinv(L))
    base = N * v
    L0 = np.diag(base.sum(1)) - base
    s0 = np.linalg.eigvalsh(L0)[1] if pol.rule == "conn" else 0 if pol.rule == "w" else -np.trace(np.linalg.pinv(L0))
    return score(a[first]) - s0, score(c[first]) - s0


if __name__ == "__main__":
    for env, pol, rep in ((Env(12, 14, 10, 3, 3, .6), Policy("count", "testers", 6, "conn", "batch", 5), 0), (Env(20, 20, 12, 2, 3, .5), Policy(rule="conn", scope="batch", batch=5), 0),
                          (Env(20, 20, 12, 2, 3, .5), Policy("count", "testers", 6, "conn", "batch", 5), 1), (Env(20, 20, 12, 2, 3, .5), Policy("join", "testers", 6, "conn", "batch", 5), 0),
                          (Env(20, 20, 12, 2, 3, .5), Policy("join", "testers", 6, "conn", "batch", 5), 1), (Env(10, 12, 10, 1, 1, 1.), Policy(rule="w", scope="batch"), 0),
                          (Env(10, 12, 10, 1, 1, 1.), Policy(rule="w", scope="batch"), 1), (Env(10, 12, 10, 1, 1, 1.), Policy("join", rule="A"), 1)):
        a, b = quality(env, pol, rep)
        print(pol.rule, pol.batch, f"gain of the reference {a:.8f}, of the engine {b:.8f}, relative loss {(a - b) / abs(a):.1e}")
