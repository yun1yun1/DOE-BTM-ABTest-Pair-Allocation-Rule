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
z = z[z["limit"] == 1]
s = z["K"] == 10
claim("10 testers: connectable %, no skew", 100 * z["p_possible"][s & (z["gamma"] == 0)].mean(), 50, .5)
claim("10 testers: connectable %, skew", 100 * z["p_possible"][s & (z["gamma"] == 1)].mean(), 28, .5)
s = (z["K"] == 100) & (z["gamma"] == 0) & (z["size"] == 5)
claim("100 testers knowing 5 items: not connected %", 100 * (1 - z["p_connect"][s].mean()), 11, .5)
s = z["K"] <= 50
for k in ("connect", "count", "join"):
    claim(f"missed by {k} %p", 100 * (z["p_possible"] - z["p_" + k])[s].mean(), 1.8, .1)
    claim(f"missed by {k} %p, M=10", 100 * (z["p_possible"] - z["p_" + k])[s & (z["M"] == 10)].mean(), 3.2, .06)
claim("missed by random %p", 100 * (z["p_possible"] - z["p_random"])[s].mean(), 4.3, .05)
claim("missed by random %p, M=10", 100 * (z["p_possible"] - z["p_random"])[s & (z["M"] == 10)].mean(), 8.8, .05)
th = json.loads((ROOT / "exp0_thresholds.json").read_text())["connected"]
claim("median connection base", th[0]["median_t"], 212, 0); claim("median testers", th[0]["median_testers"], 7, 0); claim("median connection skew", th[1]["median_t"], 440, 0)

E1 = ["L1U1", "L0U0", "L1U0", "L0U1", "loose1", "loose2", "known10", "skew", "free_span", "M10", "n30M20"]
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
for e, v in (("L0U0", .085), ("loose2", .086), ("loose1", .082), ("L1U1", .064)):
    claim(f"D-optimal, limits {e}", m[e][I("D")], v, .0005)
claim("A over random, 10 known items %", 100 * (m["known10"][I("A")] / m["known10"][rnd] - 1), 5, .6)
claim("D: planning ahead worse in all six limit settings", sum(m[e][I("D")] > m[e][I("D", sc="batch")] for e in E1[:6]), 6, 0)
for e, v in (("loose2", -.0054), ("loose1", .0002), ("L1U1", .0012)):
    claim(f"scope A {e}", paired(R[e].col("mse")[:, I("A")] - R[e].col("mse")[:, I("A", sc="batch")])["mean"], v, .00005)
claim("D batch M10", m["M10"][I("D", sc="batch")], .416, .0005); claim("D all M10", m["M10"][I("D")], .516, .0006)
worst = max(abs(100 * (m[e][I(q, b=b)] - m[e][I(q)]) / m[e][rnd]) for e in E1 for q in ("conn", "v") for b in (5, 0))
claim("batch size effect conn,v stays within 5%", float(worst <= 5), 1, 0)
claim("fits b=1", R["L1U1"].mean("fits")[I("conn")], 2730, 3); claim("fits all", R["L1U1"].mean("fits")[I("conn", b=0)], 94, .5)

X = {e: Result("exp3", e) for e in ("L1U1", "skew", "free_span", "M10")}
P = X["L1U1"].policies
grp = lambda q, t, lev: [i for s1 in ("connect",) for i in [[k for k, p in enumerate(P[:-1]) if p.rule == q and p.stage1 == s1 and p.trigger == t][lev]]]
rel = lambda e, ii: X[e].mean()[ii].mean() / X[e].mean()[-1]
claim("A immediate", rel("L1U1", grp("A", "connected", 0)), 1.32, .006); claim("A half", rel("L1U1", grp("A", "testers", 2)), 1.13, .006); claim("A last quarter", rel("L1U1", grp("A", "A", 2)), 1.06, .006)
claim("A never switched M10", rel("M10", grp("A", "A", 2)), .918, .0006)
for e, a, b in (("L1U1", .97, 1.05), ("M10", .88, .95)):
    v = [rel(e, grp("conn", t, k)) for t, n in (("connected", 1), ("exp", 3), ("testers", 3), ("A", 3), ("v", 3), ("D", 3), ("conn", 3), ("w", 3)) for k in range(n)]
    claim(f"conn range low {e}", min(v), a, .005); claim(f"conn range high {e}", max(v), b, .005)
i0, i1 = [next(i for i, p in enumerate(P) if p.rule == "A" and p.stage1 == "connect" and p.trigger == t and p.theta == x) for t, x in (("connected", 0), ("testers", 50))]
d0, d1 = [X[e].col("mse")[:, i1] - X[e].col("mse")[:, i0] for e in ("L1U1", "skew")]
claim("wait gain g0", paired(d0)["mean"], -.0074, .00005); claim("wait gain g1", paired(d1)["mean"], -.0023, .00005)
c = paired(d1 - d0); claim("diff", c["mean"], .0051, .00005); claim("lo", c["lo"], .0011, .00005); claim("hi", c["hi"], .0090, .00005)
for e in ("L1U1", "skew", "free_span", "M10"):
    x = Result("exp3b", e); b = X[e].mean()[-1]
    for q in ("conn", "v", "A"):
        i = [k for k, p in enumerate(P) if p.stage1 == "connect" and p.rule == q]
        d = {s1: paired(np.nanmean(x.col("mse")[:, [k for k, p in enumerate(x.policies) if p.stage1 == s1 and p.rule == q]], 1) - np.nanmean(X[e].col("mse")[:len(x.data), i], 1)) for s1 in ("count", "join")}
        claim(f"count = exposure {e} {q}: interval covers 0", float(d["count"]["lo"] < 0 < d["count"]["hi"]), 1, 0)
        if e == "skew":
            claim(f"join - exposure {q} %", 100 * d["join"]["mean"] / b, 7, 1.5)

T = table4()
claim("conditions", len({r["env"] for r in T}), 192, 0)
w = []
for r in range(200):
    b = world(Env(), 1, r)[0]; p = 1 / (1 + np.exp(b[None] - b[:, None])); w.append((p * (1 - p))[~np.eye(50, dtype=bool)].mean())
claim("mean information per comparison", np.mean(w), .21, .01)
for n, d, v in ((50, "normal", 4.5), (50, "uniform", 1.9)):
    claim(f"span {d}", np.mean([np.ptp(world(Env(n=n, K=10, dist=d, span=0.), 1, i)[0]) for i in range(2000)]), v, .06)
names = [p for p in ("완전 무작위", "즉시 A-최적", "연결 강도", "차이 분산", "노출 균형", "지연 A-최적")]
for r, v in zip(json.loads((ROOT / "exp5_fresh.json").read_text()), ((-15, 35, 42), (-20, 36, 36), (None, None, 42), (-1.5, 26, 54), (-11, 41, 54), (None, None, 54))):
    if v[0] is not None:
        claim(f"fresh {r['side']} {r['a']}-{r['b']} %", r["change"], v[0], .55 if v[0] != -1.5 else .05); claim("  conditions better", r["wins"], v[1], 0)
    claim("  conditions", r["n"], v[2], 0)
F5 = table4("exp5"); expo5 = {r["env"]: 2 * r["pairs"] / r["n"] for r in F5 if r["policy"] == "노출 균형"}
for p, hi, mean, top in (("차이 분산", False, .7, 10), ("노출 균형", True, 3.9, None), ("차이 분산", True, 5.6, None)):
    x = np.array([r["excess"] for r in F5 if r["policy"] == p and (expo5[r["env"]] >= 40) == hi])
    claim(f"fresh excess {p}", x.mean(), mean, .06)
    if top: claim("  max", x.max(), top, .5)
for r, v in zip(json.loads((ROOT / "exp5_contrasts.json").read_text()), (-21, -2.1, -57, -8, -74, -4, -7, -61, -20, 5)):
    claim(f"confirm {r['env']} {r['a']}-{r['b']} %", 100 * r["mean"] / r["mb"], v, .55)
x = Result("size", "n100_M10_10").mean(common=True); claim("n=100, K=300, 10 known: A / random", x[1] / x[0], 1.51, .006)

_, b = bias()
claim("bias share M30 %", 100 * b[0][1][1][1] / b[0][1][2][1], 10, .5); claim("bias share M10 %", 100 * b[1][1][1][1] / b[1][1][2][1], 24, .5)
claim("var A M10", b[1][1][0][1], .204, .0005); claim("var random M10", b[1][1][0][0], .127, .0005)
c = {M: Result("case", f"M{M}") for M in (20, 25, 30, 35)}
x = c[20].contrast(6, 0); claim("case exposure-base", x["mean"], -.031, .0005); claim("lo", x["lo"], -.035, .0005); claim("hi", x["hi"], -.028, .0005)
for M, v in ((20, -.0088), (25, -.0037)):
    claim(f"case wait M{M}", c[M].contrast(1, 0)["mean"], v, .00005)
k = [p.stage1 for p in c[20].policies].index("random"); claim("case exposure-random M20", c[20].contrast(6, k)["mean"], .0025, .00005)
FOLDERS = ("exp1", "exp3", "exp3b", "exp4", "exp5", "exp5c", "size", "case")
files = [(f, g.stem) for f in FOLDERS for g in (ROOT / f).glob("*.npz")]
print("complete surveys:", sum(int(np.prod(Result(f, g).data.shape[:2])) for f, g in files) + 6 * 400 * 6)
claim("allocation or numeric failures", sum(int((Result(f, g).data[:, :, 0] >= 2).sum()) for f, g in files), 0, 0)
claim("undecided completions", sum(np.nansum(Result(f, g).data[:, :, C["unresolved"]]) for f, g in files), 0, 0)
# version 3: numbers added to sections 5 and 6
from itertools import combinations
r = Result("exp1", "L1U1"); ix = {(p.stage1, p.trigger, p.rule, p.scope, p.batch): i for i, p in enumerate(r.policies)}
one = lambda q: ix["connect", "connected", q, "batch", 1]
x, y = r.col("mse")[:, one("random")], r.col("mse")[:, one("conn")]
claim("sd of the MSE between blocks", x.std(ddof=1), .008, .0005); claim("random - minimum exposure", -r.contrast(one("random"), one("exp"))["mean"], .0015, .00006)
claim("sd of a difference, same blocks", (x - y).std(ddof=1), .010, .0005); claim("sd of a difference, separate blocks", np.hypot(x.std(ddof=1), y.std(ddof=1)), .012, .0005)
ps, rel4 = [], {}
for e in E1:
    q = Result("exp1", e); b = q.mean()[len(q.policies) - 2]
    for a, c_ in combinations(("random", "exp", "conn", "v"), 2):
        d = q.contrast(one(a), one(c_)); ps.append(d["p"]); rel4[e, a, c_] = 100 * d["mean"] / b
claim("four rules: comparisons", len(ps), 66, 0); claim("four rules: significant after Holm", int((holm(np.array(ps)) < .05).sum()), 2, 0)
claim("difference variance, skew %", rel4["skew", "random", "v"], 15.1, .05); claim("difference variance, free range %", -rel4["free_span", "random", "v"], 12.5, .06)
claim("four rules, baseline: all within 4%", float(max(abs(v) for k, v in rel4.items() if k[0] == "L1U1") < 4), 1, 0)
ps = []
for e in E1[:6]:
    q = Result("exp1", e); ps += [q.contrast(ix["connect", "connected", a, "all", 1], ix["connect", "connected", a, "batch", 1])["p"] for a in "AD"]
claim("planning: significant after Holm", int((holm(np.array(ps)) < .05).sum()), 2, 0)
for e, v in (("L1U1", 50), ("M10", 82)):
    q = Result("exp1", e); k = ix["connect", "connected", "D", "all", 1]; claim(f"D: share of scale error {e} %", 100 * (1 - q.mean("mse_adj")[k] / q.mean()[k]), v, 1.1)
import csv
z = {(a["env"], a["rule"], int(a["tries"])): float(a["mse"]) for a in csv.DictReader(open(ROOT / "exchange_check.csv"))}
for t, v in zip((0, 16, 64, 256), (.41, .50, .52, .59)):
    claim(f"D, M=10, {t} exchanges", z["M10", "D", t], v, .005)
claim("A: lowest and highest over exchanges", min(z["M30", "A", t] for t in (0, 16, 64, 256)), .049, .0005); claim("  highest", max(z["M30", "A", t] for t in (0, 16, 64, 256)), .051, .0005)
claim("A, M=10: lowest", min(z["M10", "A", t] for t in (0, 16, 64, 256)), .26, .005); claim("  highest", max(z["M10", "A", t] for t in (0, 16, 64, 256)), .28, .005)
z = np.genfromtxt(ROOT / "plan_check.csv", delimiter=",", names=True)
for a, v in zip(z[z["tries"] == 0]["mean_percent_of_4096"], (97.3, 98.1)): claim("greedy plan, % of the gain after 4,096 tries", a, v, .06)
for a in z[z["tries"] == 64]["mean_percent_of_4096"]: claim("64 tries, %", a, 98, .5)
z = {(a["env"], a["rule"]): a for a in csv.DictReader(open(ROOT / "exposure_shares.csv"))}
for q, k, v in (("random", "final10", .06), ("random", "final30", .04), ("w", "final10", .21), ("w", "final30", .19)): claim(f"left over {q} {k}", float(z["M30", q][k]), v, .0051)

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
