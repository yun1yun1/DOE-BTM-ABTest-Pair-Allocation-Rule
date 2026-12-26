"""Side checks for the authors: does RMSE, or MSE divided by the variance of the truth, change any policy ranking?"""
import sys
import warnings
from math import erfc, sqrt

from experiments import features, final_policies
from scipy.stats import f as fdist
from stats import *
from btsim import world

warnings.filterwarnings("ignore")
SEED = dict(exp4=414, exp5=525)


def load(folder):
    names, _ = final_policies()
    out = []
    for f in sorted((ROOT / folder).glob("n*.npz")):
        r = Result(folder, f.stem)
        ok = r.ok[:, 1:].all(1)
        m = r.col("mse")[ok][:, 1:]
        var = np.array([world(r.env, SEED[folder], k)[0].var() for k in np.flatnonzero(ok)])
        out.append((r.env, m, var))
    return names[1:], out


def compare(folder):
    names, data = load(folder)
    crit = {"MSE": lambda m, v: m.mean(0), "RMSE per survey": lambda m, v: np.sqrt(m).mean(0), "MSE/var": lambda m, v: (m / v[:, None]).mean(0), "log MSE": lambda m, v: np.exp(np.log(m).mean(0))}
    S = {k: np.array([f(m, v) for _, m, v in data]) for k, f in crit.items()}
    best = {k: s.argmin(1) for k, s in S.items()}
    for k, s in S.items():
        ex = 100 * (s / s.min(1, keepdims=True) - 1)
        print(f"{k:16s} same best policy as MSE {100 * (best[k] == best['MSE']).mean():.0f}%  mean excess", " ".join(f"{p}:{x:.1f}" for p, x in zip(names, ex.mean(0))), " wins", np.bincount(best[k], minlength=5))
        if k != "MSE":
            loss = [S["MSE"][i, best[k][i]] / S["MSE"][i].min() - 1 for i in range(len(s))]
            print("    extra MSE from choosing the policy by this criterion: mean %.2f%%, max %.1f%%" % (100 * np.mean(loss), 100 * np.max(loss)))
    # z statistic of a paired contrast: which scale separates policies better?
    zs = {"MSE": [], "RMSE per survey": []}
    for _, m, _v in data:
        for a in range(5):
            for b in range(a):
                for k, x in (("MSE", m), ("RMSE per survey", np.sqrt(m))):
                    d = x[:, a] - x[:, b]
                    if d.std() > 0:
                        zs[k].append(abs(d.mean()) / (d.std(ddof=1) / sqrt(len(d))))
    print("share of pairwise contrasts with |z|>1.96:", {k: round(100 * np.mean(np.array(z) > 1.96), 1) for k, z in zs.items()}, "median |z|", {k: round(float(np.median(z)), 2) for k, z in zs.items()})


def groups():
    """Joint tests: do set size and its spread change which policy is better?"""
    names, data = load("exp4")
    X = np.array([features(e) for e, _, _ in data])
    M = np.log(np.array([m.mean(0) for _, m, _ in data]))
    z = ("lower", "upper", "size", "sigma", "gamma", "uniform", "free")
    lab = ["cell"] * 16 + ["M", "M2"] + list(z) + ["lower2", "upper2", "size2", "sigma2"] + [f"{a}*{b}" for i, a in enumerate(z) for b in z[i + 1:]] + [f"{r}*{f}" for r in ("n", "K", "M") for f in z]
    rss = lambda X, y: ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum()
    for a, b in (("차이 분산", "노출 균형"), ("연결 강도", "노출 균형"), ("지연 A-최적", "노출 균형"), ("즉시 A-최적", "노출 균형")):
        y = M[:, names.index(a)] - M[:, names.index(b)]
        full = rss(X, y); df = len(y) - np.linalg.matrix_rank(X)
        line = []
        for g in z:
            drop = [i for i, l in enumerate(lab) if g in l.replace("2", "").split("*")]
            keep = [i for i in range(X.shape[1]) if i not in drop]
            q = np.linalg.matrix_rank(X) - np.linalg.matrix_rank(X[:, keep])
            F = (rss(X[:, keep], y) - full) / q / (full / df)
            line.append(f"{g}: F({q},{df})={F:.2f} p={fdist.sf(F, q, df):.2g}")
        print(a, "vs", b, "; ".join(line))


if __name__ == "__main__":
    compare("exp4")
    groups()
