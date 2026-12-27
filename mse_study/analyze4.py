"""Experiment 4: best policy by environment, failures, and which variables change the ranking."""
import csv
import sys
import warnings
from experiments import CELLS, features, final_policies
from stats import *
warnings.filterwarnings("ignore")


def load(folder="exp4"):
    files = sorted((ROOT / folder).glob("n*.npz"))
    return {f.stem: Result(folder, f.stem) for f in files}


def table(R):
    """One row per environment and policy."""
    names, _ = final_policies()
    rows = []
    for name, r in R.items():
        ok = r.ok
        common = ok[:, 1:].all(1)                      # the five connecting policies share Stage 1, hence success
        mse = r.col("mse")
        m = np.nanmean(mse[common], 0)
        if (common & ok[:, 0]).sum() < max(10, .5 * common.sum()):
            m[0] = np.nan                              # the random policy mostly fails to connect here
        b = int(np.nanargmin(m))
        same = m <= m[b] * (1 + 1e-8)                  # surveys so short that every connecting policy asks an equivalent set
        six = common & ok[:, 0]                        # the random policy is compared on surveys in which all six succeeded
        both = lambda k: np.nanmean((np.sqrt(mse) if k == "rmse" else r.col(k))[six], 0)
        s = both("mse"); ratio = {k: both(k) / both(k)[0] if np.isfinite(m[0]) else m * np.nan for k in ("mse", "rmse", "mae", "mse_adj")}
        excess = 100 * (s / s[0] - 1) if b == 0 else 100 * (m / m[b] - 1)
        excess[0] = 0 if b == 0 else 100 * (s[0] / s[b] - 1) if np.isfinite(m[0]) else np.nan
        for j, p in enumerate(names):
            c = paired(mse[:, j] - mse[:, b]) if j != b else dict(mean=0, lo=0, hi=0, p=1)
            d = paired(mse[:, j] - mse[:, 0]) if np.isfinite(m[0]) else dict(mean=np.nan, lo=np.nan, hi=np.nan)
            rows.append(dict(env=name, n=r.env.n, K=r.env.K, M=r.env.M, lower=int(r.env.lower), upper=int(r.env.upper), size=round(r.env.share * r.env.n), known_all=int(r.env.share >= 1), sigma=r.env.sigma,
                             full=float(np.nanmean(r.col('full_set')[common, 0] / r.env.K)), gamma=r.env.gamma, dist=r.env.dist, free_span=int(r.env.span == 0), policy=p, surveys=len(ok), success=float(ok[:, j].mean()), common=int(common.sum()),
                             mse=m[j], rmse=float(np.nanmean(np.sqrt(mse[common, j]))), excess=excess[j], best=int(j == b), joint=int(same.sum() > 1 and same[j]), tied=int(same[j] or (c["lo"] <= 0 <= c["hi"] and np.isfinite(m[j]))),
                             vs_random=100 * d["mean"] / m[0], vs_random_lo=100 * d["lo"] / m[0], vs_random_hi=100 * d["hi"] / m[0], **{"rel_" + k: v[j] for k, v in ratio.items()},
                             mae=float(np.nanmean(r.col("mae")[common, j])), top10=float(np.nanmean(r.col("top10")[common, j])), slope=float(np.nanmean(r.col("slope")[common, j])),
                             mse_adj=float(np.nanmean(r.col("mse_adj")[common, j])), pairs=float(np.nanmean(r.col("t")[common, j])), seconds=float(np.nanmean(r.col("seconds")[common, j])),
                             fits=float(np.nanmean(r.live_fits()[common, j]))))
    return names, rows


def summary(rows, names):
    g = lambda k: np.array([[r[k] for r in rows if r["policy"] == p] for p in names], float)
    ex, best, tied, suc, lo, hi = g("excess"), g("best"), g("tied"), g("success"), g("vs_random_lo"), g("vs_random_hi")
    print("conditions without a usable random policy", int(np.isnan(ex[0]).sum()))
    print(f"{'policy':12s} best tied  mean   med   90%   max  fail%  better  worse than random (95%)")
    for j, p in enumerate(names):
        print(f"{p:12s} {int(best[j].sum()):4d} {int(tied[j].sum()):4d} {np.nanmean(ex[j]):6.1f} {np.nanmedian(ex[j]):5.1f} {np.nanquantile(ex[j], .9):6.1f} {np.nanmax(ex[j]):6.1f} {100 * (1 - suc[j]).mean():5.2f} {int((hi[j] < 0).sum()):5d} {int((lo[j] > 0).sum()):5d}")


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "exp4"
    R = load(folder)
    names, rows = table(R)
    with open(ROOT / f"{folder}_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print("conditions", len(R), "surveys", sum(r.data.shape[0] * r.data.shape[1] for r in R.values()), "status", {s: int(sum((r.col("status") == s).sum() for r in R.values())) for s in range(4)}, "undecided", int(sum(np.nansum(r.col("unresolved")) for r in R.values())))
    summary(rows, names)
    mse = np.array([[r["mse"] for r in rows if r["policy"] == p] for p in names])
    vr = np.log(np.array([[r["rel_mse"] for r in rows if r["policy"] == p] for p in names]))      # geometric means: one extreme condition cannot dominate
    meta = {k: np.array([r[k] for r in rows if r["policy"] == names[0]]) for k in ("n", "K", "M", "lower", "upper", "size", "known_all", "sigma", "gamma", "dist", "free_span")}
    for k, x in meta.items():
        for v in sorted(set(x)):
            s = x == v
            print(f"{k}={v!s:8s} n={s.sum():3d} vs random% " + " ".join(f"{p}:{100 * (np.exp(np.nanmean(vr[j][s])) - 1):+.1f}" for j, p in enumerate(names) if j))
    X = np.array([features(r.env) for r in R.values()])
    z = ("lower", "upper", "size", "sigma", "gamma", "uniform", "free")
    lab = ["cell"] * 16 + ["M", "M2"] + list(z) + ["lower2", "upper2", "size2", "sigma2"] + [f"{a}*{b}" for i, a in enumerate(z) for b in z[i + 1:]] + [f"{r}*{f}" for r in ("n", "K", "M") for f in z]
    use = np.isfinite(mse[0])
    X, mse = X[use], mse[:, use]
    if len(X) > X.shape[1]:
        for j, p in enumerate(names[1:], 1):
            y = vr[j][use]
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ b
            s2 = res @ res / (len(y) - X.shape[1])
            t = b / np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
            o = [i for i in np.argsort(-np.abs(t)) if i >= 16][:9]
            print(p, "R2", round(1 - res @ res / ((y - y.mean()) @ (y - y.mean())), 2), "resid", round(s2 ** .5, 3), "; ".join(f"{lab[i]} {200 * b[i]:+.0f}% (t={t[i]:.1f})" for i in o))
