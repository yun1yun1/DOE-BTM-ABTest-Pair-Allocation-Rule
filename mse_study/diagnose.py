"""Why scores inflate.

When the graph first becomes connected, mark the items with the largest |estimate| (a fifth of them;
a tenth and three tenths are kept as a check of that choice).
For each policy record how often marked items are asked about afterwards, how far apart the
paired items truly are, and how much of the early overestimate is left at the end.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

sys.path.insert(0, "../code")
from btplan.model import firth  # noqa: E402
from btsim import Env, Policy, trace, world  # noqa: E402
from runner import ROOT  # noqa: E402

SHARES = (.1, .2, .3)
RULES = [("random", "batch"), ("exp", "batch"), ("conn", "batch"), ("v", "batch"), ("A", "all"), ("D", "all"), ("w", "batch")]


def one(args):
    env, rep = args
    beta, sets, _ = world(env, 909, rep)
    size = sets.sum(1)
    out = []
    for rule, scope in RULES:
        log, o = trace(env, Policy(rule=rule, scope=scope), 909, rep)
        t0 = int(o[7])
        if o[0] != 0:
            return None
        W = np.zeros((env.n, env.n))
        for k, i, j, a, s in log[:t0]:
            W[(i, j) if a else (j, i)] += 1
        first = firth(W, tol=1e-6)
        k0 = log[t0 - 1, 0]
        order = np.argsort(-np.abs(first))
        mark = np.zeros(env.n, bool)
        mark[order[:env.n // 5]] = True
        seen = np.zeros(env.n)
        later = log[log[:, 0] > k0]
        np.add.at(seen, later[:, 1], 1)
        np.add.at(seen, later[:, 2], 1)
        # expected appearances if every known item were shown equally often
        q = np.minimum(env.M, size * (size - 1) // 2)
        fair = (sets[k0 + 1:] * np.where(size > 1, 2 * q / np.maximum(size, 1), 0)[k0 + 1:, None]).sum(0)
        early = np.mean(np.abs(first[mark]) - np.abs(beta[mark]))
        gap = np.abs(beta[later[:, 1]] - beta[later[:, 2]]).mean()
        for k, i, j, a, s in log[t0:]:
            W[(i, j) if a else (j, i)] += 1
        final = firth(W, tol=1e-6)
        late = np.mean(np.abs(final[mark]) - np.abs(beta[mark]))
        extra = [np.mean(np.abs(b[order[:round(q * env.n)]]) - np.abs(beta[order[:round(q * env.n)]])) for q in SHARES for b in (first, final)]
        out.append([seen[mark].sum() / fair[mark].sum(), seen[~mark].sum() / fair[~mark].sum(), early, gap, late, *extra])
    return out


if __name__ == "__main__":
    rows = []
    for tag, env in (("M30", Env()), ("M10", Env(M=10))):
        with ProcessPoolExecutor(2) as pool:
            r = [x for x in pool.map(one, [(env, i) for i in range(100)], chunksize=5) if x]
        r = np.array(r)
        for a, (rule, _) in enumerate(RULES):
            rows.append([tag, rule, len(r), *r[:, a].mean(0)])
            print(tag, rule, len(r), r[:, a].mean(0).round(3), flush=True)
    with open(ROOT / "exposure_marked.csv", "w") as f:
        f.write("env,rule,surveys,marked,others,early_excess,true_gap,final_excess\n")
        for x in rows:
            f.write(",".join(map(str, x[:8])) + "\n")
    with open(ROOT / "exposure_shares.csv", "w") as f:
        f.write("env,rule,surveys,early10,final10,early20,final20,early30,final30\n")
        for x in rows:
            f.write(",".join(map(str, x[:3] + x[8:])) + "\n")
