"""Matched-block summaries used by every analysis."""
import json
from math import erfc, sqrt

import numpy as np

from btsim import COLS, Env, Policy
from runner import ROOT

C = {c: i for i, c in enumerate(COLS)}


class Result:
    def __init__(self, folder, name):
        z = np.load(ROOT / folder / f"{name}.npz")
        self.data = z["data"]
        env = json.loads(str(z["env"]))
        env["counts"] = tuple(env["counts"])
        self.env = Env(**env)
        self.policies = [Policy(**p) for p in json.loads(str(z["policies"]))]

    def col(self, name):
        x = self.data[:, :, C[name]].copy()
        if name not in ("status", "t", "connected_at"):
            x[self.data[:, :, 0] != 0] = np.nan
        return x

    def live_fits(self):
        """Model fits a real survey needs. A policy that switches on a model-based index must also fit after every batch
        before the switch; the engine finds that switch on a stored path and leaves those fits out of `fits`."""
        f = self.col("fits")
        for j, p in enumerate(self.policies):
            if p.trigger in ("A", "v", "D", "conn", "w"):
                assert p.batch == 1
                c, s, t = (self.col(k)[:, j] for k in ("connected_at", "switched_at", "t"))
                f[:, j] += np.where(s >= 0, s - c, t - c + 1)
        return f

    @property
    def ok(self):
        return self.data[:, :, 0] == 0

    def mean(self, name="mse", common=False):
        x = self.col(name)
        if common:
            x = x[self.ok.all(1)]
        return np.nanmean(x, 0)

    def contrast(self, a, b, name="mse"):
        """Mean of a-b over replicates in which both succeeded, its standard error and 95% interval."""
        d = self.col(name)[:, a] - self.col(name)[:, b]
        return paired(d)


def paired(d):
    d = d[np.isfinite(d)]
    m, se = d.mean(), d.std(ddof=1) / sqrt(len(d)) if len(d) > 1 else np.nan
    p = erfc(abs(m) / se / sqrt(2)) if se > 0 else 1.
    return dict(mean=float(m), se=float(se), lo=float(m - 1.96 * se), hi=float(m + 1.96 * se), p=float(p), n=int(len(d)))


def holm(ps):
    order, out, last = np.argsort(ps), np.empty(len(ps)), 0.
    for rank, i in enumerate(order):
        last = max(last, min(1., (len(ps) - rank) * ps[i]))
        out[i] = last
    return out
