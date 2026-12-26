"""Recompute the connectivity rule in stored files after the round-off fix in Low::raised."""
import sys
from concurrent.futures import ProcessPoolExecutor

from btsim import simulate
from stats import *


def job(a):
    env, pols, seed, rep = a
    return simulate(env, pols, seed, rep, mode=2)


if __name__ == "__main__":
    for folder, name, seed in [("exp1", n, 101) for n in ("M10", "skew", "free_span", "L1U1", "L0U0", "L1U0", "L0U1", "n30M20")] + [("exp3", n, 101) for n in ("M10", "skew", "free_span", "L1U1")]:
        r = Result(folder, name)
        ix = [i for i, p in enumerate(r.policies) if p.rule == "conn" and p.stage1 == "connect"]
        with ProcessPoolExecutor(int(sys.argv[1])) as pool:
            new = np.array(list(pool.map(job, [(r.env, [r.policies[i] for i in ix], seed, k) for k in range(len(r.data))], chunksize=4)))
        old = r.data[:, ix].copy()
        d = np.abs(new[:, :, 1] - old[:, :, 1])
        print(folder, name, "changed", int((d > 1e-9).sum()), "of", d.size, "mean before", old[:, :, 1].mean().round(5), "after", new[:, :, 1].mean().round(5), flush=True)
        new[:, :, C["seconds"]] = old[:, :, C["seconds"]]
        r.data[:, ix] = new
        f = ROOT / folder / f"{name}.npz"
        z = dict(np.load(f))
        z["data"] = r.data
        np.savez_compressed(f, **z)
