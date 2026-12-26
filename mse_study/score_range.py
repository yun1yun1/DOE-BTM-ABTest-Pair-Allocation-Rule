"""Does the MSE need a correction when more items share the same score range? Numbers for the appendix.

Balanced surveys: every pair equally often, so only n and the exposure per item matter.
"""
import csv
import sys

import numpy as np

sys.path.insert(0, "../code")
from btplan.model import firth  # noqa: E402
from btsim import Env, world  # noqa: E402
from runner import ROOT  # noqa: E402

RANGE = np.log(19)


def truth(n, r):
    return world(Env(n, 1, 1, share=.5), 31, r)[0]


def survey(beta, rounds, rng):
    """`rounds` complete rounds of a random regular design: each round pairs every item once."""
    n = len(beta)
    W = np.zeros((n, n))
    for _ in range(rounds):
        p = rng.permutation(n)
        for a, b in zip(p[::2], p[1::2]):
            win = rng.random() < 1 / (1 + np.exp(beta[b] - beta[a]))
            W[(a, b) if win else (b, a)] += 1
    return W


if __name__ == "__main__":
    rng = np.random.default_rng(9)
    rows = []
    for n in (10, 30, 50, 100):
        for expo in (60, 120, 240):
            out = []
            for r in range(200):
                b = truth(n, r)
                h = firth(survey(b, expo, rng), tol=1e-7)
                h = h - h.mean()
                mse = np.mean((h - b) ** 2)
                order = np.argsort(b)
                swap = np.mean(np.diff(h[order]) < 0)               # neighbours placed in the wrong order
                p = lambda x: 1 / (1 + np.exp(x[None] - x[:, None]))
                off = ~np.eye(n, dtype=bool)
                perr = np.sqrt(np.mean((p(h) - p(b))[off] ** 2))      # error of a predicted win probability
                rank = np.mean(np.abs(np.argsort(np.argsort(h)) - np.argsort(order)))
                w = (p(b) * (1 - p(b)))[off].mean()
                out.append((mse, b.var(), mse / b.var(), swap, perr, rank / (n - 1), w))
            m = np.mean(out, 0)
            rows.append(dict(n=n, exposure=expo, gap=RANGE / (n - 1), sd=np.sqrt(m[1]), mse=m[0], product=m[0] * expo, nmse=m[2], swap=100 * m[3], prob_rmse=100 * m[4], rank_share=100 * m[5],
                             theory=((n - 1) / n) ** 2 / (m[6] * expo)))
            print({k: round(float(v), 4) for k, v in rows[-1].items()}, flush=True)
    with open(ROOT / "score_range.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
