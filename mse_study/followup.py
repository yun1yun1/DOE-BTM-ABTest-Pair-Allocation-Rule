"""Follow-up runs of report version 4. python followup.py {low|gap|design|summary} [workers]

low      settings dropped in screening, on the conditions of experiment 5 with fewer than 40 exposures per item
gap      estimated score difference of the pairs each rule chose, at the moment of choice
design   information the finished design carries at the true scores (why the variance rule loses at high exposure)
summary  tables that need no new surveys: shared-block intervals, equivalence, cut points, switching shares
"""
import csv
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from math import ceil, log

import numpy as np

from btsim import Env, Policy, trace, world
from experiments import expansion_cases, final_policies
from runner import run
from stats import C, ROOT, Result, holm, paired

warnings.filterwarnings("ignore")
NAMES = ["완전 무작위", "즉시 A-최적", "연결 강도", "차이 분산", "노출 균형", "지연 A-최적"]
R, A, L, V, B, D = range(6)


def write(name, rows):
    with open(ROOT / name, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------ settings dropped in screening
def dropped(K):
    h = ceil(K / 2)
    return {"차이 분산, 일괄": Policy(rule="v", scope="batch", batch=0), "차이 분산, 한 쌍씩": Policy(rule="v", scope="batch", batch=1),
            "차이 분산, Stage1 비교 횟수 순": Policy(stage1="count", rule="v", scope="batch", batch=5), "연결 강도, 일괄": Policy(rule="conn", scope="batch", batch=0),
            "A-최적, 절반 완료 뒤 전환, 일괄": Policy(trigger="testers", theta=h, rule="A", scope="batch", batch=0),
            "D-최적, 절반 완료 뒤 전환, 한 쌍씩": Policy(trigger="testers", theta=h, rule="D", scope="all", batch=1),
            "D-최적, 연결 직후, 일괄": Policy(rule="D", scope="batch", batch=0),
            "승률 가중치, 절반 완료 뒤 전환, 한 쌍씩": Policy(trigger="testers", theta=h, rule="w", scope="batch", batch=1)}


def low(workers, reps=40):
    env = expansion_cases()
    use = [z for z in load("exp4") if z["d"] < 40]
    run("low", [(z["name"], env[z["name"]], list(dropped(env[z["name"]].K).values()), min(reps, len(z["m"]))) for z in use], 414, workers)


# ------------------------------------------------------------------ what the rules chose
RULES = [("random", "batch"), ("exp", "batch"), ("conn", "batch"), ("v", "batch"), ("A", "all"), ("D", "all"), ("w", "batch")]


def _gap(args):
    sys.path.insert(0, "../code")
    from btplan.model import firth
    M, rep = args
    env = Env(M=M); _, sets, _ = world(env, 909, rep); out = []
    for rule, scope in RULES:
        lg, o = trace(env, Policy(rule=rule, scope=scope), 909, rep); t0 = int(o[7]); W = np.zeros((env.n, env.n)); done = 0; acc = []
        for t in np.unique(np.linspace(t0 + 5, len(lg) - 2, 25).astype(int)):
            for k, i, j, r, s in lg[done:t]:
                W[(i, j) if r else (j, i)] += 1
            done = t; b = firth(W, tol=1e-6); k, i, j = lg[t, :3]; g = abs(b[i] - b[j]); acc.append((g, 1 / (1 + np.exp(-g))))
        out.append(np.mean(acc, 0))
    return out


def gap(workers, reps=100):
    rows = []
    for M in (30, 10):
        with ProcessPoolExecutor(workers) as p:
            x = np.array(list(p.map(_gap, [(M, i) for i in range(reps)], chunksize=5)))
        rows += [dict(M=M, rule=q, surveys=reps, gap=g, favourite=w) for (q, _), (g, w) in zip(RULES, x.mean(0))]
    write("chosen_gap.csv", rows)


DESIGN = [("item 10개, tester 300명, $M=10$, $\\log19$", Env(10, 300, 10, share=.5), 200), ("item 30개, tester 300명, $M=20$, $\\log19$", Env(30, 300, 20, share=2 / 3), 60),
          ("item 30개, tester 300명, $M=20$, 넓음", Env(30, 300, 20, share=2 / 3, span=0.), 60), ("item 30개, tester 300명, $M=20$, 좁음", Env(30, 300, 20, share=2 / 3, span=0., dist="uniform"), 60),
          ("item 30개, tester 50명, $M=10$, $\\log19$", Env(30, 50, 10, share=2 / 3), 200), ("item 50개, tester 50명, $M=10$, $\\log19$", Env(50, 50, 10), 100),
          ("item 50개, tester 10명, $M=20$, $\\log19$", Env(50, 10, 20, share=.8), 200)]


def _design(args):
    c, rep = args
    env = DESIGN[c][1]; b, _, _ = world(env, 77, rep); P = 1 / (1 + np.exp(-(b[:, None] - b[None]))); w = P * (1 - P); out = []
    for p in (Policy(rule="v", scope="batch", batch=5), Policy(rule="exp", scope="batch", batch=0), Policy(rule="conn", scope="batch", batch=5)):
        lg, o = trace(env, p, 77, rep)
        if o[0] != 0:
            return None
        N = np.zeros((env.n, env.n)); np.add.at(N, (lg[:, 1], lg[:, 2]), 1); N += N.T
        X = N * w; I = np.diag(X.sum(1)) - X; S = np.linalg.pinv(I); s = np.diag(S)
        out.append([o[1], s.mean(), X.sum() / N.sum(), np.linalg.eigvalsh(I)[1], (s[:, None] + s[None] - 2 * S).max(), N.sum() / env.n])
    return out


def design(workers):
    rows = []
    for c, (lab, env, reps) in enumerate(DESIGN):
        with ProcessPoolExecutor(workers) as p:
            x = np.array([q for q in p.map(_design, [(c, i) for i in range(reps)], chunksize=5) if q])
        for k, q in enumerate(("차이 분산", "노출 균형", "연결 강도")):
            m = x[:, k].mean(0); d = paired(x[:, k, 0] - x[:, 1, 0]) if k != 1 else dict(lo=0, hi=0)
            rows.append(dict(condition=lab, policy=q, surveys=len(x), mse=m[0], design=m[1], information=m[2], lambda2=m[3], maxv=m[4], exposure=m[5],
                             mse_lo=100 * d["lo"] / x[:, 1, 0].mean(), mse_hi=100 * d["hi"] / x[:, 1, 0].mean()))
    write("design_loss.csv", rows)


# ------------------------------------------------------------------ summaries of stored results
def load(folder):
    """Per condition: block matrix of MSE, usable blocks, means, exposure per item."""
    out = []
    for f in sorted((ROOT / folder).glob("n*.npz")):
        r = Result(folder, f.stem); five = r.ok[:, 1:].all(1); six = five & r.ok[:, 0]; m = r.col("mse")
        out.append(dict(name=f.stem, env=r.env, m=m, five=five, six=six, mean=np.nanmean(m[five], 0), valid=six.sum() >= max(10, .5 * five.sum()),
                        d=2 * np.nanmean(r.col("t")[five][:, 1:]) / r.env.n, r=r))
    return out


def shared(Z, a, b, scaled=False, draws=2000, seed=1):
    """Interval when conditions of one resource combination go together and every condition uses the same block numbers."""
    rng = np.random.default_rng(seed); common = R in (a, b) or scaled
    S = [z for z in Z if z["valid"] or not common]
    cell = [(z["env"].n, z["env"].K, z["env"].M) for z in S]; group = [[i for i, c in enumerate(cell) if c == u] for u in sorted(set(cell))]
    def stat(w):
        out = []
        for z in S:
            k = z["six"] if common else z["five"]; ww = w[:len(k)][k]; f = lambda p: (z["m"][k, p] * ww).sum() / ww.sum()
            out.append((f(b) - f(a)) / f(R) if scaled else log(f(a) / f(b)))
        return np.array(out)
    x = stat(np.ones(400)); s = []
    for _ in range(draws):
        i = np.concatenate([group[j] for j in rng.integers(len(group), size=len(group))]); s.append(stat(rng.exponential(size=400))[i].mean())
    from math import erfc, sqrt
    g = (lambda v: 100 * v) if scaled else (lambda v: 100 * (np.exp(v) - 1)); q = np.quantile(s, [.025, .975, .05, .95])
    return dict(n=len(S), change=float(g(x.mean())), lo=float(g(q[0])), hi=float(g(q[1])), lo90=float(g(q[2])), hi90=float(g(q[3])), wins=int((x < 0).sum()), p=float(erfc(abs(x.mean()) / np.std(s) / sqrt(2))))


def interval(items, draws=2000, seed=1):
    """Geometric mean of MSE-type ratios with the same resampling as `shared`.
    items: (resource combination, block values of the first policy, of the second, usable blocks)."""
    rng = np.random.default_rng(seed); cell = [q[0] for q in items]; group = [[i for i, c in enumerate(cell) if c == u] for u in sorted(set(cell))]
    stat = lambda w: np.array([log((a[k] * w[:len(a)][k]).sum() / (b[k] * w[:len(a)][k]).sum()) for _, a, b, k in items])
    x = stat(np.ones(400)); s = []
    for _ in range(draws):
        i = np.concatenate([group[j] for j in rng.integers(len(group), size=len(group))]); s.append(stat(rng.exponential(size=400))[i].mean())
    g = lambda v: float(100 * (np.exp(v) - 1)); q = np.quantile(s, [.025, .975])
    return dict(n=len(x), change=g(x.mean()), lo=g(q[0]), hi=g(q[1]), wins=int((x < 0).sum()))


def pair(Z, a, b, col="mse"):
    return interval([((z["env"].n, z["env"].K, z["env"].M), z["r"].col(col)[:, a], z["r"].col(col)[:, b], z["five"]) for z in Z])


def rule_gain(Z, cut):
    """Use the variance policy below the cut and the exposure policy above it: MSE against always using either."""
    x = np.array([log(z["mean"][V] / z["mean"][B]) for z in Z]); d = np.array([z["d"] for z in Z])
    return [float(100 * (np.exp((x * (d < cut)).mean()) - 1)), float(100 * (np.exp((-x * (d >= cut)).mean()) - 1))]


def crossing(Z, seed=2, draws=2000):
    """Exposure at which a local mean of the log ratio of the two policies first reaches zero, with a bootstrap over resource combinations."""
    lx = np.log([z["d"] for z in Z]); y = np.array([log(z["mean"][V] / z["mean"][B]) for z in Z]); grid = np.linspace(log(10), log(600), 200)
    def where(i):
        w = np.exp(-.5 * ((grid[:, None] - lx[i][None]) / .5) ** 2); s = (w * y[i]).sum(1) / w.sum(1); k = np.flatnonzero(s >= 0)
        return np.exp(grid[k[0]]) if len(k) else np.nan
    cell = [(z["env"].n, z["env"].K, z["env"].M) for z in Z]; group = [np.array([i for i, c in enumerate(cell) if c == u]) for u in sorted(set(cell))]
    rng = np.random.default_rng(seed); s = [where(np.concatenate([group[j] for j in rng.integers(len(group), size=len(group))])) for _ in range(draws)]
    return dict(at=float(where(np.arange(len(Z)))), lo=float(np.nanquantile(s, .025)), hi=float(np.nanquantile(s, .975)), none=float(np.isnan(s).mean()))


def kind(e):
    return "log19" if e.span else "wide" if e.dist == "normal" else "narrow"


def ratio(S, a, b):
    c = paired(np.array([log(z["mean"][a] / z["mean"][b]) for z in S])); g = lambda v: float(100 * (np.exp(v) - 1))
    return dict(n=len(S), change=g(c["mean"]), lo=g(c["lo"]), hi=g(c["hi"]), wins=int(sum(z["mean"][a] < z["mean"][b] for z in S)))


def summary(workers=1):
    X4, X5 = load("exp4"), load("exp5"); out = {}
    plan = json.loads((ROOT / "confirm_plan.json").read_text())
    side = {"below": [z for z in X5 if z["d"] < plan["threshold"]], "above": [z for z in X5 if z["d"] >= plan["threshold"]]}
    rows = [dict(a=a, b=b, side=s, **shared(side[s], NAMES.index(a), NAMES.index(b))) for a, b, s in plan["fresh"]]
    for q, h in zip(rows, holm(np.array([q["p"] for q in rows]))):
        q["holm"] = float(h)
    out["fresh"] = rows
    out["equivalence"] = shared(side["above"], B, V, scaled=True)
    hi = side["above"]; rel = np.array([(z["mean"][B] - z["mean"][V]) / z["mean"][R] for z in hi]); c = [paired(z["m"][:, B] - z["m"][:, V]) for z in hi]
    first = [NAMES[int(np.argmin(z["mean"]))] for z in hi]
    out["above"] = dict(first={n: first.count(n) for n in NAMES}, variance_better=int((rel > .05).sum()), exposure_better=int((rel < -.05).sum()),
                        variance_clear=int(sum(r > .05 and q["lo"] > 0 for r, q in zip(rel, c))), exposure_clear=int(sum(r < -.05 and q["hi"] < 0 for r, q in zip(rel, c))))
    out["cut"] = {f: {str(t): rule_gain(Z, t) for t in (30, 40, 50, 60, 80, 100, 120, 160)} for f, Z in (("exp4", X4), ("exp5", X5))}
    out["always_variance_over_rule"] = -rule_gain(X5, 40)[1] / (100 + rule_gain(X5, 40)[1]) * 100
    out["crossing"] = crossing(X4)
    out["range"] = {f"{k}_{g}_{s}": pair(S, V, B) for k in ("narrow", "log19", "wide") for g in (0, 1) for s in ("below", "above") if len(S := [z for z in side[s] if kind(z["env"]) == k and z["env"].gamma == g]) > 2}
    # does the variance policy win on the order of the items or on the spread of the scores?
    out["parts"] = [dict(data=f, lo=lo, up=up, n=len(S), **{k: pair(S, V, B, k) for k in ("mse", "mse_adj", "mae")},
                         slope={NAMES[j]: float(np.mean([np.nanmean(z["r"].col("slope")[z["five"], j]) for z in S])) for j in (V, B)})
                    for f, Z in (("exp4", X4), ("exp5", X5)) for lo, up in ((0, 40), (0, 10), (10, 40), (40, 1e9)) if (S := [z for z in Z if lo <= z["d"] < up])]
    W = [z for z in hi if kind(z["env"]) == "wide" and z["env"].gamma == 0]
    out["delayed_wide"] = dict(**ratio(W, D, B), shared=shared(W, D, B), clear=int(sum(paired(z["m"][:, D] - z["m"][:, B])["hi"] < 0 for z in W)))
    def planned(z):
        e = z["env"]; m = e.share * e.n; return 2 * e.K / e.n * min(e.M, m * (m - 1) / 2)
    out["planned"] = {f: dict(wrong=int(sum((planned(z) < 40) != (z["d"] < 40) for z in Z)), values=sorted({round(planned(z), 1) for z in Z if (planned(z) < 40) != (z["d"] < 40)}),
                              gain=float(100 * (np.exp(np.mean([log(z["mean"][V] / z["mean"][B]) * (planned(z) < 40) for z in Z])) - 1))) for f, Z in (("exp4", X4), ("exp5", X5))}
    sw = []
    for lo, up in ((0, 40), (40, 80), (80, 160), (160, 1e9)):
        S = [z for z in X4 if lo <= z["d"] < up]; q = dict(lo=lo, n=len(S))
        for g in (0, 1):
            T = [z for z in S if (z["env"].gamma > 0) == g]
            q[f"switched{g}"] = float(100 * np.mean([(z["r"].data[z["five"], D, C["switched_at"]] > 0).mean() for z in T]))
            q[f"stage2_{g}"] = float(100 * np.mean([np.nanmean(z["r"].col("stage2_pairs")[z["five"], D] / z["r"].col("t")[z["five"], D]) for z in T]))
        q["switched"] = float(100 * np.mean([(z["r"].data[z["five"], D, C["switched_at"]] > 0).mean() for z in S])); sw.append(q)
    out["switching"] = sw
    first = lambda z: np.nanmin(np.where(z["valid"] or np.arange(6) > 0, z["mean"], np.nan))
    best = [z for z in X4 if z["mean"][D] <= first(z) * (1 + 1e-9)]     # shared first places count
    out["delayed_first"] = dict(n=len(best), never=int(sum((z["r"].data[z["five"], D, C["switched_at"]] <= 0).all() for z in best)))
    rank = {}
    for lab, S in (("from80", [z for z in X4 if z["d"] >= 80 and z["valid"]]), ("below80", [z for z in X4 if z["d"] < 80 and z["valid"]])):
        rank[lab] = {n: {k: float(100 * (np.exp(np.mean([log(np.nanmean(z["r"].col(k)[z["six"], j]) / np.nanmean(z["r"].col(k)[z["six"], R])) for z in S])) - 1)) for k in ("mae", "mse")} for j, n in enumerate(NAMES)}
        rank[lab]["n"] = len(S)
        c = paired(np.array([log(np.nanmean(z["r"].col("mae")[z["six"], D]) / np.nanmean(z["r"].col("mae")[z["six"], B])) for z in S])); rank[lab]["delayed_exposure"] = [float(100 * (np.exp(c[k]) - 1)) for k in ("mean", "lo", "hi")]
    out["rank"] = rank
    out["slope"] = [dict(lo=lo, slope=float(np.mean([np.nanmean(z["r"].col("slope")[z["five"], V]) for z in X4 if lo <= z["d"] < up]))) for lo, up in ((0, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 1e9))]
    out["hard_random"] = int(sum(.1 <= 1 - z["r"].ok[:, 0].mean() < .5 for z in X4)); out["usable_random"] = int(sum(z["valid"] for z in X4))
    out["below95"] = [int(sum(z["five"].mean() < .95 for z in X4)), float(min(z["five"].mean() for z in X4))]
    out["failing_winner"] = [z["name"] for Z in (X4, X5) for z in Z if z["valid"] and int(np.argmin(z["mean"])) == R and z["r"].ok[:, 0].mean() < z["five"].mean()]
    if list((ROOT / "low").glob("n*.npz")):
        q = {z["name"]: z for z in X4}; items = [[] for _ in range(9)]; d = []; lab = list(dropped(100)) + ["노출 균형"]
        for f in sorted((ROOT / "low").glob("n*.npz")):
            r = Result("low", f.stem); z = q[f.stem]; e = z["env"]; m = z["m"][:len(r.data)]; k = z["five"][:len(m)] & r.ok.all(1); d.append(z["d"])
            for j, x in enumerate([*r.col("mse").T, m[:, B]]):
                items[j].append(((e.n, e.K, e.M), x, m[:, V], k))
        d = np.array(d); out["low"] = []; pick = lambda j, lo, up: [q for q, x in zip(items[j], d) if lo <= x < up]
        for j, n in enumerate(lab):
            e = dict(setting=n)
            for t, lo, up in (("all", 0, 40), ("0", 0, 10), ("10", 10, 20), ("20", 20, 40)):
                c = interval(pick(j, lo, up)); e[t] = [c["change"], c["lo"], c["hi"], c["n"]]
            out["low"].append(e)
        both = lambda lo, up: interval([(a[0], a[1], b[1], a[3]) for a, b in zip(pick(0, lo, up), pick(8, lo, up))])
        c = both(0, 40); out["batch_against_exposure"] = [c["change"], c["lo"], c["hi"]]; out["batch_against_exposure_below10"] = both(0, 10)["change"]
    (ROOT / "followup.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    globals()[sys.argv[1]](int(sys.argv[2]) if len(sys.argv) > 2 else 2)
