"""Experiment 4: best policy by environment, failures, and which variables change the ranking."""
import csv
import warnings
from experiments import FACTORS, RESOURCES, final_policies, model_matrix
from stats import *
warnings.filterwarnings("ignore")


def load():
    files = sorted((ROOT / "exp4").glob("*.npz"))
    return {f.stem: Result("exp4", f.stem) for f in files}


def coded(env):
    v = lambda c: 1 if c else -1
    return (env.n, env.K, env.M, v(not env.lower), v(not env.upper), v(env.share > .5), v(env.sigma > .7), v(env.gamma > 0), v(env.dist != "normal"), v(env.span == 0))


def table(R):
    """One row per environment and policy."""
    names, _ = final_policies()
    rows = []
    for name, r in R.items():
        ok = r.ok
        common = ok.all(1)
        mse = r.col("mse")
        m = np.nanmean(mse[common], 0)
        b = int(m.argmin())
        for j, p in enumerate(names):
            c = paired(mse[:, j] - mse[:, b]) if j != b else dict(mean=0, lo=0, hi=0, p=1)
            d = paired(mse[:, j] - mse[:, 0])
            rows.append(dict(env=name, n=r.env.n, K=r.env.K, M=r.env.M, lower=int(r.env.lower), upper=int(r.env.upper), share=r.env.share, sigma=r.env.sigma,
                             gamma=r.env.gamma, dist=r.env.dist, free_span=int(r.env.span == 0), policy=p, surveys=len(ok), success=float(ok[:, j].mean()), common=int(common.sum()),
                             mse=m[j], rmse=float(np.nanmean(np.sqrt(mse[common, j]))), excess=100 * (m[j] / m[b] - 1), best=int(j == b), tied=int(j == b or c["lo"] <= 0),
                             vs_random=100 * d["mean"] / m[0], vs_random_lo=100 * d["lo"] / m[0], vs_random_hi=100 * d["hi"] / m[0],
                             mae=float(np.nanmean(r.col("mae")[common, j])), top10=float(np.nanmean(r.col("top10")[common, j])), slope=float(np.nanmean(r.col("slope")[common, j])),
                             mse_adj=float(np.nanmean(r.col("mse_adj")[common, j])), pairs=float(np.nanmean(r.col("t")[common, j])), seconds=float(np.nanmean(r.col("seconds")[common, j])),
                             fits=float(np.nanmean(r.col("fits")[common, j]))))
    return names, rows


if __name__ == "__main__":
    R = load()
    names, rows = table(R)
    with open(ROOT / "exp4_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    E = len(R)
    g = lambda k: np.array([[r[k] for r in rows if r["policy"] == p] for p in names], float)
    ex, best, tied, suc = g("excess"), g("best"), g("tied"), g("success")
    print("environments", E, "status", {s: int(sum((r.col("status") == s).sum() for r in R.values())) for s in range(4)})
    print(f"{'policy':16s} best tied  mean  med   90%   max   fail%  worse5%random  better5%random")
    vr = g("vs_random")
    for j, p in enumerate(names):
        print(f"{p:16s} {int(best[j].sum()):4d} {int(tied[j].sum()):4d} {ex[j].mean():6.1f} {np.median(ex[j]):5.1f} {np.quantile(ex[j], .9):6.1f} {ex[j].max():6.1f} {100 * (1 - suc[j]).mean():5.2f} {int((vr[j] > 5).sum()):5d} {int((vr[j] < -5).sum()):5d}")
    meta = {k: np.array([r[k] for r in rows if r["policy"] == names[0]]) for k in ("n", "K", "M", "lower", "upper", "share", "sigma", "gamma", "dist", "free_span", "env")}
    for k in ("n", "K", "M", "lower", "upper", "share", "sigma", "gamma", "dist", "free_span"):
        for v in sorted(set(meta[k])):
            s = meta[k] == v
            print(f"{k}={v!s:8s} n={s.sum():3d} vs random% " + " ".join(f"{p}:{vr[j][s].mean():+.1f}" for j, p in enumerate(names) if j) + "  best " + " ".join(f"{p}:{int(best[j][s].sum())}" for j, p in enumerate(names)))
    # regression of log ratio to random on all main effects and pairwise interactions
    X = model_matrix([coded(r.env) for r in R.values()])
    lab = ["cell"] * 8 + ["M", "M2"] + list(FACTORS) + [f"{a}*{b}" for i, a in enumerate(FACTORS) for b in FACTORS[i + 1:]] + [f"{r}*{f}" for r in ("n", "K", "M") for f in FACTORS]
    mse = g("mse")
    for j, p in enumerate(names):
        if j == 0:
            continue
        y = np.log(mse[j] / mse[0])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ b
        s2 = res @ res / (len(y) - X.shape[1])
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        t = b / se
        o = [i for i in np.argsort(-np.abs(t)) if i >= 8][:9]
        print(p, "R2", round(1 - res @ res / ((y - y.mean()) @ (y - y.mean())), 2), "resid", round(s2 ** .5, 3), "; ".join(f"{lab[i]} {200 * b[i]:+.0f}% (t={t[i]:.1f})" for i in o))
