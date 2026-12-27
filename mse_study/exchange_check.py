"""How the number of tried exchanges changes the result. python exchange_check.py [workers]

A plan for all remaining pairs starts greedily; then one or two pairs are swapped if that improves the
criterion. Same blocks as the first screening; only the number of tries differs."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from btsim import COLS, Env, Policy, simulate
from runner import ROOT
from stats import paired

TRIES = (0, 16, 64, 256)
RULES = ("A", "D")
ENVS = {"M30": Env(), "M10": replace(Env(), M=10)}


def one(a):
    env, r = a
    return np.stack([simulate(env, [Policy(rule=q) for q in RULES], 101, r, exchange=x, mode=2) for x in TRIES])


if __name__ == "__main__":
    rows = []
    for tag, env in ENVS.items():
        with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
            z = np.array(list(pool.map(one, [(env, r) for r in range(100)], chunksize=5)))      # block, tries, rule, column
        m, s = z[..., COLS.index("mse")], z[..., COLS.index("seconds")]
        m = np.where(z[..., 0] == 0, m, np.nan)
        for q, rule in enumerate(RULES):
            for t, x in enumerate(TRIES):
                d = paired(m[:, t, q] - m[:, TRIES.index(64), q]) if x != 64 else dict(mean=0, lo=0, hi=0, p=1)
                rows.append([tag, rule, x, np.nanmean(m[:, t, q]), d["mean"], d["lo"], d["hi"], d["p"], s[:, t, q].mean()])
                print(*[f"{v:.5f}" if isinstance(v, float) else v for v in rows[-1]], flush=True)
    with open(ROOT / "exchange_check.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("env rule tries mse diff_from_64 lo hi p seconds".split()); w.writerows(rows)
