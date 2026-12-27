"""How close 64 tries come to the plan found with 4,096 tries. python plan_check.py

One tester's whole quota is planned from the state left by earlier testers (baseline condition). The greedy
start and the swaps are those of ../code/btplan; the gain of the criterion is recorded along the way."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from btplan.constraints import Tester  # noqa: E402
from btplan.model import Info, firth  # noqa: E402
from btplan.policy import EPS, _greedy, _proposal  # noqa: E402
from btsim import Env, Policy, trace, world  # noqa: E402
from runner import ROOT  # noqa: E402

MARKS = (0, 16, 64, 256, 1024, 4096)


def one(a):
    rule, rep = a
    env, k = Env(), (20, 40, 60, 80)[rep % 4]
    _, sets, _ = world(env, 101, rep)
    log, _ = trace(env, Policy(rule=rule), 101, rep)
    W = np.zeros((env.n, env.n), int)
    for t, i, j, x, s in log[log[:, 0] < k]:
        W[(i, j) if x else (j, i)] += 1
    N, est = W + W.T, firth(W)
    info = Info.build(N, est)
    t = Tester.make(tuple(map(int, np.flatnonzero(sets[k]))), env.M, True, True)
    if t.q < env.M:
        return None
    rng = np.random.default_rng(rep)
    S = tuple(sorted(_greedy(t, (), t.q, N, info, rule, False, rng)))
    pool, best, out = t.available(()), info.gain(S, rule), []
    for step in range(MARKS[-1] + 1):
        if step in MARKS:
            out.append(best)
        new = _proposal(S, pool, rng, step)
        if new is None or not t.valid(new):
            continue
        v = info.gain(new, rule)
        if v > best + EPS:
            S, best = new, v
    return out


if __name__ == "__main__":
    rows = []
    for rule in "AD":
        with ProcessPoolExecutor(2) as pool:
            z = np.array([x for x in pool.map(one, [(rule, r) for r in range(100)]) if x])
        q = 100 * z / z[:, -1:]
        for m, a, lo in zip(MARKS, q.mean(0), q.min(0)):
            rows.append([rule, m, len(z), a, lo]); print(rule, m, len(z), round(a, 2), round(lo, 2), flush=True)
    np.savetxt(ROOT / "plan_check.csv", np.array([[ord(r[0]), *r[1:]] for r in rows]), delimiter=",", comments="", fmt="%.6g", header="rule,tries,plans,mean_percent_of_4096,min_percent")
