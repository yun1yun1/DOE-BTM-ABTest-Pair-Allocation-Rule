"""Experiments 1-2: effects of rule, switching time, scope and batch size."""
import warnings
from stats import *
warnings.filterwarnings("ignore")
ENVS = ["L0U0", "L1U0", "L0U1", "L1U1", "loose1", "loose2", "known10", "skew", "free_span", "M10", "n30M20"]
if __name__ == "__main__":
    R = {n: Result("exp1", n) for n in ENVS}
    P = R["L1U1"].policies
    key = lambda p: (p.stage1, p.trigger, p.rule, p.scope, p.batch)
    ix = {key(p): i for i, p in enumerate(P)}
    rnd, nev = len(P) - 2, len(P) - 1
    print("bad status", {n: int((r.col("status") != 0).sum()) for n, r in R.items()}, "unres", {n: int(np.nansum(r.col("unresolved"))) for n, r in R.items()})
    print("mse common; A,D w v conn exp random by trigger (b=1, scope all)")
    for n, r in R.items():
        m, s = r.mean(), r.mean("slope")
        adj, mae, top = r.mean("mse_adj"), r.mean("mae"), r.mean("top10")
        for t in ("connected", "exp", "testers"):
            print(f"{n:10s}{t:10s}", " ".join(f"{q}:{m[ix['connect', t, q, 'all' if q in 'AD' else 'batch', 1]]:.4f}/{s[ix['connect', t, q, 'all' if q in 'AD' else 'batch', 1]]:.3f}" for q in ("conn", "v", "exp", "random", "A", "D", "w")))
        print(f"{n:10s}random {m[rnd]:.4f} never {m[nev]:.4f} | adj:", " ".join(f"{q}:{adj[ix['connect', 'connected', q, 'all' if q in 'AD' else 'batch', 1]]:.4f}" for q in ("conn", "v", "exp", "random", "A", "D", "w")),
              "| mae:", " ".join(f"{q}:{mae[ix['connect', 'connected', q, 'all' if q in 'AD' else 'batch', 1]]:.3f}" for q in ("conn", "v", "exp", "random", "A", "D", "w")))
    print("\nRQ1 scope all - batch at b=1, connected; then differences between limits")
    for q in "AD":
        d = {n: R[n].col("mse")[:, ix["connect", "connected", q, "all", 1]] - R[n].col("mse")[:, ix["connect", "connected", q, "batch", 1]] for n in ENVS[:6]}
        for n in ENVS[:6]:
            c = paired(d[n]); print(q, n, f"{1000*c['mean']:+.2f} [{1000*c['lo']:+.2f},{1000*c['hi']:+.2f}]e-3")
        for a, b in (("L1U0", "L0U0"), ("L0U1", "L0U0"), ("loose2", "L0U0"), ("loose1", "L0U0"), ("L1U1", "L0U0")):
            c = paired(d[a] - d[b]); print(q, a, "-", b, f"{1000*c['mean']:+.2f} [{1000*c['lo']:+.2f},{1000*c['hi']:+.2f}]e-3")
    print("\nmean effects over envs (percent of random MSE)")
    def eff(a, b):
        return [100 * np.nanmean(R[n].col("mse")[:, a] - R[n].col("mse")[:, b]) / R[n].mean()[rnd] for n in ENVS]
    for q in "AD":
        for t in ("connected", "exp", "testers"):
            print("scope", q, t, np.round(eff(ix["connect", t, q, "all", 1], ix["connect", t, q, "batch", 1]), 1))
    for q in ("A", "D", "v", "w", "conn", "exp", "random"):
        s = "all" if q in "AD" else "batch"
        for b in (5, 0):
            print("batch", q, b, "- 1", np.round(eff(ix["connect", "connected", q, "batch" if b == 0 else s, b], ix["connect", "connected", q, s, 1]), 1))
        print("wait testers - connected", q, np.round(eff(ix["connect", "testers", q, s, 1], ix["connect", "connected", q, s, 1]), 1))
    print("\nlimits: effect on MSE of random and conn")
    for lab, i in (("random", rnd), ("conn", ix["connect", "connected", "conn", "batch", 1]), ("A", ix["connect", "connected", "A", "all", 1]), ("D", ix["connect", "connected", "D", "all", 1])):
        for a in ("L1U0", "L0U1", "loose2", "loose1", "L1U1"):
            c = paired(R[a].col("mse")[:, i] - R["L0U0"].col("mse")[:, i]); print(lab, a, f"{1000*c['mean']:+.2f} [{1000*c['lo']:+.2f},{1000*c['hi']:+.2f}]", end="  ")
        print()
    print("\nfits, seconds, forced share")
    r = R["L1U1"]
    for q in ("conn", "v", "exp", "random", "A", "D", "w"):
        s = "all" if q in "AD" else "batch"
        for b in (1, 5, 0):
            i = ix["connect", "connected", q, "batch" if b == 0 else s, b]; print(q, b, round(r.mean("fits")[i]), round(r.mean("seconds")[i], 3), end=" | ")
        print()
    print("forced share b1 A all", {n: round(float(np.nanmean(R[n].col("forced")[:, ix['connect', 'connected', 'A', 'all', 1]] / R[n].col("t")[:, 0])), 3) for n in ENVS}, "connected at", {n: round(float(R[n].mean("connected_at")[0])) for n in ENVS}, "t", {n: round(float(R[n].mean("t")[0])) for n in ENVS})
