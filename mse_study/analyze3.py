"""Experiment 3: Stage 1 rule x switching condition x three Stage 2 rules."""
import warnings
from stats import *
warnings.filterwarnings("ignore")
ENVS = ["L1U1", "skew", "free_span", "M10"]


def label(p, K):
    if p.trigger == "connected":
        return "연결 직후"
    return f"{p.trigger}:{p.theta / K if p.trigger == 'testers' else p.theta:.4g}"


if __name__ == "__main__":
    R = {n: Result("exp3", n) for n in ENVS}
    P = R["L1U1"].policies
    print("bad", {n: int((r.col("status") != 0).sum()) for n, r in R.items()})
    M = np.array([r.mean() for r in R.values()])
    base = M[:, -1:]
    print("random", base.ravel().round(4))
    rel = 100 * (M / M.min(1, keepdims=True) - 1)
    print("best 15 by mean excess")
    for i in np.argsort(rel.mean(0))[:15]:
        print(P[i].stage1, P[i].rule, label(P[i], 100), M[:, i].round(4), "mean", rel[:, i].mean().round(1), "max", rel[:, i].max().round(1))
    print("best in each env")
    for a, n in enumerate(ENVS):
        for i in np.argsort(M[a])[:4]:
            print(n, P[i].stage1, P[i].rule, label(P[i], 100), M[a, i].round(4))
    print("\nstage2 rule x condition, mean excess over Stage 1 rules; and share switched, stage2 share")
    for q in ("A", "conn", "v"):
        conds = {}
        for i, p in enumerate(P[:-1]):
            if p.rule == q:
                k = (p.trigger, [x.theta for x in P[:-1] if x.rule == q and x.stage1 == p.stage1 and x.trigger == p.trigger].index(p.theta))
                conds.setdefault(k, []).append(i)
        for k, ii in conds.items():
            sw = np.array([(r.col("switched_at")[:, ii] >= 0).mean() for r in R.values()])
            s2 = np.array([np.nanmean(r.col("stage2_pairs")[:, ii] / r.col("t")[:, ii]) for r in R.values()])
            print(q, k, "MSE/random", (M[:, ii].mean(1) / base.ravel()).round(3), "switched", sw.round(2), "stage2 share", s2.round(2))
    print("\nstage1 effect (same rule and condition): exposure-connect, random-connect, % of random MSE")
    for q in ("A", "conn", "v"):
        ii = {s: [i for i, p in enumerate(P[:-1]) if p.rule == q and p.stage1 == s] for s in ("connect", "exposure", "random")}
        for s in ("exposure", "random"):
            print(q, s, [f"{100 * c['mean'] / b:+.1f} [{100 * c['lo'] / b:+.1f},{100 * c['hi'] / b:+.1f}]" for r, b in zip(R.values(), base.ravel())
                         for c in [paired(np.nanmean(r.col('mse')[:, ii[s]] - r.col('mse')[:, ii['connect']], 1))]])
    print("\nRQ2: waiting minus immediate (connect), gamma 0 and 1, and their difference on common replicates")
    a0, a1 = R["L1U1"], R["skew"]
    for q in ("A", "conn", "v"):
        i0 = next(i for i, p in enumerate(P) if p.rule == q and p.stage1 == "connect" and p.trigger == "connected")
        for i, p in enumerate(P[:-1]):
            if p.rule == q and p.stage1 == "connect" and p.trigger in ("exp", "testers"):
                d0, d1 = a0.col("mse")[:, i] - a0.col("mse")[:, i0], a1.col("mse")[:, i] - a1.col("mse")[:, i0]
                c0, c1, c = paired(d0), paired(d1), paired(d1 - d0)
                f = lambda c: f"{1000 * c['mean']:+.2f} [{1000 * c['lo']:+.2f},{1000 * c['hi']:+.2f}]"
                print(q, label(p, 100), "g0", f(c0), "g1", f(c1), "diff", f(c), "switch at", round(np.nanmean(a0.col('switched_at')[:, i])), round(np.nanmean(np.where(a1.col('switched_at')[:, i] < 0, np.nan, a1.col('switched_at')[:, i]))))
