"""Recompute the numbers quoted in the report's text. Every line prints the claim and the value found."""
import csv
import json
import sys
import warnings

from analyze5 import bias
from btsim import Env, world
from figures import table4
from stats import *

warnings.filterwarnings("ignore")
bad = 0


def claim(text, value, target, tol):
    global bad
    ok = abs(value - target) <= tol + 1e-12
    bad += not ok
    print(("ok   " if ok else "DIFF ") + f"{text}: report {target:g}, found {value:.5g}")


z = np.genfromtxt(ROOT / "exp0_connect.csv", delimiter=",", names=True)
s = z["K"] == 10
claim("K=10 connectable %", 100 * z["p_possible"][s].mean(), 69, .5)
claim("K=10 skew connectable %", 100 * z["p_possible"][s & (z["gamma"] == 1)].mean(), 47, .5)
s = z["K"] <= 50
claim("missed by connect-first %p", 100 * (z["p_possible"] - z["p_connect"])[s].mean(), 2.3, .05)
claim("missed by random %p", 100 * (z["p_possible"] - z["p_random"])[s].mean(), 10.2, .05)
cells = [(n, K, M) for n in (10, 30, 50, 100) for K in (10, 50, 100, 300) for M in (10, 20, 30)]
low = lambda c, k: z[k][(z["n"] == c[0]) & (z["K"] == c[1]) & (z["M"] == c[2])].min()
claim("cells >=90% connect", sum(low(c, "p_connect") >= .9 for c in cells), 30, 0)
claim("cells >=90% random", sum(low(c, "p_random") >= .9 for c in cells), 24, 0)
used = [c for c in cells if (c[0], c[1]) in ((10, 50), (10, 100), (10, 300), (30, 100), (30, 300), (50, 100), (50, 300), (100, 300))]
claim("lowest connect-first in the 24 cells %", 100 * min(low(c, "p_connect") for c in used), 96, .5)
s = (z["K"] >= 50) & (z["gamma"] == 0)
claim("K>=50, no skew, lowest connection %", 100 * z["p_connect"][s].min(), 100, 1)
th = json.loads((ROOT / "exp0_thresholds.json").read_text())["connected"]
claim("median connection base", th[0]["median_t"], 212, 0); claim("median testers", th[0]["median_testers"], 7, 0); claim("median connection skew", th[1]["median_t"], 440, 0)

E1 = ["L1U1", "L0U0", "L1U0", "L0U1", "skew", "free_span", "M10", "n30M20"]
R = {e: Result("exp1", e) for e in E1}
ix = {(p.stage1, p.trigger, p.rule, p.scope, p.batch): i for i, p in enumerate(R["L1U1"].policies)}
rnd = [i for i, p in enumerate(R["L1U1"].policies) if p.stage1 == "random"][0]
I = lambda q, t="connected", b=1, sc=None: ix["connect", t, q, sc or ("all" if q in "AD" and b else "batch"), b]
m = {e: r.mean() for e, r in R.items()}
claim("A over random base %", 100 * (m["L1U1"][I("A")] / m["L1U1"][rnd] - 1), 32, .6)
claim("A over random M10 ratio", m["M10"][I("A")] / m["M10"][rnd], 2.15, .05)
claim("w over random base %", 100 * (m["L1U1"][I("w")] / m["L1U1"][rnd] - 1), 78, .6)
claim("w over random M10 %", 100 * (m["M10"][I("w")] / m["M10"][rnd] - 1), 460, 1)
claim("w late", m["L1U1"][I("w", "testers")], .043, .0005); claim("A late", m["L1U1"][I("A", "testers")], .043, .0005)
adj, mae, sl = R["L1U1"].mean("mse_adj"), R["L1U1"].mean("mae"), R["L1U1"].mean("slope")
claim("adj A", adj[I("A")], .031, .0005); claim("adj D", adj[I("D")], .031, .0005); claim("adj random", adj[I("random")], .034, .0005)
for q, v in (("random", 3.39), ("A", 3.28), ("D", 3.23)):
    claim("rank error " + q, mae[I(q)], v, .005)
for q, v in (("A", 1.12), ("D", 1.18), ("w", 1.18)):
    claim("slope " + q, sl[I(q)], v, .005)
for q, v in (("A", 1.38), ("D", 1.63), ("w", 1.70)):
    claim("slope M10 " + q, R["M10"].mean("slope")[I(q)], v, .005)
c = paired(R["L1U1"].col("mse")[:, I("D")] - R["L0U0"].col("mse")[:, I("D")])
claim("limits on D", c["mean"], -.022, .0005); claim("lo", c["lo"], -.028, .0005); claim("hi", c["hi"], -.015, .0005)
c = paired(R["L1U1"].col("mse")[:, rnd] - R["L0U0"].col("mse")[:, rnd])
claim("limits on random", c["mean"], -.002, .0005); claim("random interval covers 0", float(c["lo"] < 0 < c["hi"]), 1, 0)
sc = {e: R[e].col("mse")[:, I("A")] - R[e].col("mse")[:, I("A", sc="batch")] for e in ("L0U0", "L1U1")}
claim("scope A none", paired(sc["L0U0"])["mean"], -.0029, .00005)
c = paired(sc["L1U1"] - sc["L0U0"]); claim("scope x limits", c["mean"], .0041, .00005); claim("lo", c["lo"], .0004, .00005); claim("hi", c["hi"], .0078, .00005)
claim("D batch M10", m["M10"][I("D", sc="batch")], .416, .0005); claim("D all M10", m["M10"][I("D")], .516, .0006)
worst = max(abs(100 * (m[e][I(q, b=b)] - m[e][I(q)]) / m[e][rnd]) for e in E1 for q in ("conn", "v") for b in (5, 0))
claim("batch size effect conn,v stays within 5%", float(worst <= 5), 1, 0)
claim("fits b=1", R["L1U1"].mean("fits")[I("conn")], 2730, 3); claim("fits all", R["L1U1"].mean("fits")[I("conn", b=0)], 94, .5)

X = {e: Result("exp3", e) for e in ("L1U1", "skew", "free_span", "M10")}
P = X["L1U1"].policies
grp = lambda q, t, lev: [i for s1 in ("connect", "exposure", "random") for i in [[k for k, p in enumerate(P[:-1]) if p.rule == q and p.stage1 == s1 and p.trigger == t][lev]]]
rel = lambda e, ii: X[e].mean()[ii].mean() / X[e].mean()[-1]
claim("A immediate", rel("L1U1", grp("A", "connected", 0)), 1.32, .006); claim("A half", rel("L1U1", grp("A", "testers", 2)), 1.13, .006); claim("A last quarter", rel("L1U1", grp("A", "A", 2)), 1.05, .006)
claim("A never switched M10", rel("M10", grp("A", "A", 2)), .957, .0006)
for e, a, b in (("L1U1", 1.01, 1.05), ("M10", .91, .96)):
    v = [rel(e, grp("conn", t, k)) for t, n in (("connected", 1), ("exp", 3), ("testers", 3), ("A", 3), ("v", 3), ("D", 3), ("conn", 3), ("w", 3)) for k in range(n)]
    claim(f"conn range low {e}", min(v), a, .005); claim(f"conn range high {e}", max(v), b, .005)
i0, i1 = [next(i for i, p in enumerate(P) if p.rule == "A" and p.stage1 == "connect" and p.trigger == t and p.theta == x) for t, x in (("connected", 0), ("testers", 50))]
d0, d1 = [X[e].col("mse")[:, i1] - X[e].col("mse")[:, i0] for e in ("L1U1", "skew")]
claim("wait gain g0", paired(d0)["mean"], -.0074, .00005); claim("wait gain g1", paired(d1)["mean"], -.0023, .00005)
c = paired(d1 - d0); claim("diff", c["mean"], .0051, .00005); claim("lo", c["lo"], .0011, .00005); claim("hi", c["hi"], .0090, .00005)
for e, q, v, tol in (("skew", "conn", 9, .6), ("skew", "v", 9, .6), ("skew", "A", 9, .6), ("M10", "conn", 7, .5), ("M10", "v", 5, .5)):
    a, b = [[i for i, p in enumerate(P[:-1]) if p.rule == q and p.stage1 == s1] for s1 in ("random", "connect")]
    claim(f"random Stage 1 {e} {q} %", 100 * np.nanmean(X[e].col("mse")[:, a] - X[e].col("mse")[:, b]) / X[e].mean()[-1], v, tol)

T = table4(); pol = lambda p: [r for r in T if r["policy"] == p]
avg = lambda p, f: np.mean([r["vs_random"] for r in pol(p) if f(r)])
claim("skew: exposure %", avg("노출 균형", lambda r: r["gamma"] == 1), -21, .5); claim("skew: v %", avg("차이 분산", lambda r: r["gamma"] == 1), -21, .5)
claim("largest |mean| without skew (4 policies)", max(abs(avg(p, lambda r: r["gamma"] == 0)) for p in ("연결 강도", "차이 분산", "노출 균형", "늦은 A")), 1.5, .5)
claim("skew n10", avg("노출 균형", lambda r: r["gamma"] == 1 and r["n"] == 10), -8, .5); claim("skew n100", avg("노출 균형", lambda r: r["gamma"] == 1 and r["n"] == 100), -34, .5)
claim("A n100 no skew", avg("기본안(A)", lambda r: r["gamma"] == 0 and r["n"] == 100), 92, .5); claim("A M10", avg("기본안(A)", lambda r: r["M"] == 10), 26, .5)
for n, v in ((10, -4.6), (30, -6.1), (50, 21.1), (100, 66.6)):
    claim(f"A n{n}", avg("기본안(A)", lambda r: r["n"] == n), v, .05)
k = [r["mse"] * 2 * r["pairs"] / r["n"] for r in pol("노출 균형") if r["env"].endswith("base")]
claim("rule min", min(k), 4.3, .05); claim("rule max", max(k), 5.1, .05); claim("rule mean", np.mean(k), 4.8, .05)
q = [r["mse"] for r in pol("노출 균형") if r["env"].endswith("base")]; claim("mse min", min(q), .009, .0005); claim("mse max", max(q), .127, .0005)
w = []
for r in range(200):
    b = world(Env(), 1, r)[0]; p = 1 / (1 + np.exp(b[None] - b[:, None])); w.append((p * (1 - p))[~np.eye(50, dtype=bool)].mean())
claim("mean information per comparison", np.mean(w), .21, .01)
for n, d, v in ((50, "normal", 4.5), (50, "uniform", 1.9)):
    claim(f"span {d}", np.mean([np.ptp(world(Env(n=n, K=10, dist=d, span=0.), 1, i)[0]) for i in range(2000)]), v, .06)
for r, v in zip(json.loads((ROOT / "exp5_table.json").read_text()), (-18, 2, -56, -5, -28, -12, -2, -2, -53, -66)):
    claim(f"confirm {r['env']} {r['a']}-{r['b']} %", 100 * r["mean"] / r["mb"], v, .55)
_, b = bias()
claim("bias share M30 %", 100 * b[0][1][1][1] / b[0][1][2][1], 10, .5); claim("bias share M10 %", 100 * b[1][1][1][1] / b[1][1][2][1], 24, .5)
claim("var A M10", b[1][1][0][1], .204, .0005); claim("var random M10", b[1][1][0][0], .127, .0005)
c = {M: Result("case", f"M{M}") for M in (20, 25, 30, 35)}
x = c[20].contrast(6, 0); claim("case exposure-base", x["mean"], -.031, .0005); claim("lo", x["lo"], -.035, .0005); claim("hi", x["hi"], -.028, .0005)
for M, v in ((20, -.0088), (25, -.0037)):
    claim(f"case wait M{M}", c[M].contrast(1, 0)["mean"], v, .00005)
k = [p.stage1 for p in c[20].policies].index("random"); claim("case exposure-random M20", c[20].contrast(6, k)["mean"], .0025, .00005)
n = sum(int(np.prod(Result(f, g.stem).data.shape[:2])) for f in ("exp1", "exp3", "exp4", "exp5", "case") for g in (ROOT / f).glob("*.npz")) + 6 * 400 * 6
claim("complete surveys (10,000)", n / 1e4, 25, .5)
bad_status = sum(int((Result(f, g.stem).data[:, :, 0] >= 2).sum()) for f in ("exp1", "exp3", "exp4", "exp5", "case") for g in (ROOT / f).glob("*.npz")); claim("allocation or numeric failures", bad_status, 0, 0)
claim("undecided completions", sum(np.nansum(Result(f, g.stem).data[:, :, C["unresolved"]]) for f in ("exp1", "exp3", "exp4", "exp5", "case") for g in (ROOT / f).glob("*.npz")), 0, 0)
# theory: constraints, batches and share of non-optimal choices
rows = [r for r in csv.DictReader(open(ROOT / "expT.csv")) if r["study"] == "T2"]
t2 = lambda rule, col, strict="1", batch="1", span=2.944: next(
    float(r[col]) for r in rows if r["rule"] == rule and str(int(r["strict"] in ("1", "True"))) == strict and r["batch"] == batch and abs(float(r["span"]) - span) < .01)
for rule, v in dict(conn=13, v=14, A_full=14, exp=15, D_full=19, random=24, w=24).items():
    claim(f"T2 non-optimal % {rule}", 100 * t2(rule, "nonoptimal_rate"), v, .5)
for v, kw in ((.572, {}), (.560, dict(strict="0")), (.576, dict(batch="2")), (.488, dict(span=1.)), (.533, dict(batch="2", span=1.))):
    claim(f"T2 optimum {kw}", t2("optimum", "conditional_mse", **kw), v, .0005)

# responses from connection to switching in the baseline
r = Result("exp3", "L1U1")
wait = {}
for i, p in enumerate(r.policies[:-1]):
    if p.stage1 == "connect" and p.rule == "A":
        s, c = r.col("switched_at")[:, i], r.col("connected_at")[:, i]
        wait.setdefault(p.trigger, []).append(np.median((s - c)[s >= 0]))
for k, target in dict(exp=(150, 330, 671), testers=(78, 510, 1252), w=(670, 1180, 1630)).items():
    for a, b in zip(wait[k], target):
        claim(f"wait after connection {k}", a, b, 5)
for k in ("A", "v", "D", "conn"):
    for a, b in zip(wait[k], (530, 1270, 2010)):
        claim(f"wait after connection {k}", a, b, 25)

print("differences:", bad)
