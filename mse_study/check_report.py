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
claim("100 testers knowing 5 items, 100 items: not connected %", 100 * (1 - z["p_connect"][s & (z["n"] == 100)].mean()), 44, .5)
claim("the same with 10 to 50 items", 100 * (1 - z["p_connect"][s & (z["n"] < 100)].mean()), 0, 0)
claim("300 testers knowing 5 items, 100 items: connected %", 100 * z["p_connect"][(z["K"] == 300) & (z["gamma"] == 0) & (z["size"] == 5) & (z["n"] == 100)].mean(), 100, 0)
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
claim("D batch M10", m["M10"][I("D", sc="batch")], .416, .0005); claim("D all M10", m["M10"][I("D")], .515, .0005)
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
FOLDERS = ("exp1", "exp3", "exp3b", "exp4", "exp5", "exp5c", "size", "low")
files = [(f, g.stem) for f in FOLDERS for g in (ROOT / f).glob("*.npz")]
n_surveys = sum(Result(f, g).data.shape[0] * (67 if f == "exp3" else Result(f, g).data.shape[1]) for f, g in files) + 6 * 400 * 6
claim("surveys that estimate scores", n_surveys, 361400, 0)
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

# version 4
q = json.loads((ROOT / "followup.json").read_text())
for r, v in zip(q["fresh"], ((-15.5, -20.4, -10.8, 35, 42), (-20.3, -24.9, -15.2, 36, 36), (-73.3, -82.0, -60.9, 40, 42), (-1.5, -4.1, 1.2, 26, 54), (-10.7, -15.1, -6.6, 41, 54), (-14.4, -22.3, -7.0, 35, 54))):
    for k, x in zip(("change", "lo", "hi", "wins", "n"), v):
        claim(f"fresh {r['side']} {r['a']}-{r['b']} {k}", r[k], x, .06 if k in ("change", "lo", "hi") else 0)
for k, v in (("change", 1.5), ("lo", -1.1), ("hi", 4.1)): claim(f"difference on the 5% scale {k}", q["equivalence"][k], v, .06)
a = q["above"]; claim("above 40: beyond 5%, exposure better", a["exposure_better"], 12, 0); claim("  variance better", a["variance_better"], 7, 0)
claim("  first places variance", a["first"]["차이 분산"], 18, 0); claim("  first places exposure", a["first"]["노출 균형"], 8, 0)
cut = lambda f: [v[0] for k, v in q["cut"][f].items() if 40 <= int(k) <= 160]
for f, lo, hi in (("exp4", -6.0, -5.6), ("exp5", -7.4, -7.1)): claim(f"cut points {f} low", min(cut(f)), lo, .06); claim("  high", max(cut(f)), hi, .06)
claim("always variance against the rule %", q["always_variance_over_rule"], .8, .06)
for k, v in (("at", 68), ("lo", 55), ("hi", 83)): claim(f"exposure of equal means {k}", q["crossing"][k], v, .5)
w = q["delayed_wide"]; claim("delayed A, wide range: conditions", w["n"], 8, 0); claim("  better", w["wins"], 8, 0); claim("  change", w["change"], -3.8, .06); claim("  lo", w["shared"]["lo"], -8.0, .06); claim("  hi", w["shared"]["hi"], .5, .06); claim("  clear alone", w["clear"], 1, 0)
claim("planned exposure misplaces, expansion", q["planned"]["exp4"]["wrong"], 14, 0); claim("rule with planned exposure %", q["planned"]["exp5"]["gain"], -6.9, .06)
claim("below 40: surveys that switched %", q["switching"][0]["switched"], .1, .06); claim("delayed A first", q["delayed_first"]["n"], 26, 0); claim("  never switched", q["delayed_first"]["never"], 14, 0)
import csv
T4 = list(csv.DictReader(open("results/exp4_table.csv"))); firsts = lambda p: sum(r["best"] == "1" or r["joint"] == "1" for r in T4 if r["policy"] == p)
for p, v in (("노출 균형", 32), ("차이 분산", 85), ("연결 강도", 30), ("지연 A-최적", 26), ("완전 무작위", 11), ("즉시 A-최적", 20)): claim(f"first places {p}", firsts(p), v, 0)
claim("random below 10: conditions compared", sum(r["policy"] == "완전 무작위" and r["excess"] not in ("", "nan") and 2 * float(r["pairs"]) / float(r["n"]) < 10 for r in T4), 17, 0)

z = q["rank"]; claim("rank from 80, delayed A / random", z["from80"]["지연 A-최적"]["mae"], -4.7, .06); claim("  / exposure", z["from80"]["delayed_exposure"][0], -1.9, .06); claim("  conditions", z["from80"]["n"], 72, 0); claim("below 80 / exposure", z["below80"]["delayed_exposure"][0], -.2, .06)
for r, v in zip(q["slope"], (.83, .95, .96, .98, .99, .99)): claim(f"slope of the variance rule from {r['lo']}", r["slope"], v, .0055)
claim("conditions below 95% connected", q["below95"][0], 5, 0); claim("  lowest", q["below95"][1], 25 / 30, .001)
E4 = {(r["env"], r["policy"]): r for r in T}; env4 = sorted({e for e, _ in E4}); d4 = {e: 2 * E4[e, "노출 균형"]["pairs"] / E4[e, "노출 균형"]["n"] for e in env4}
gm = lambda v: 100 * (np.exp(np.nanmean(np.log(v))) - 1)
ratio = lambda p, b, keep: gm([E4[e, p]["mse"] / E4[e, b]["mse"] for e in env4 if keep(e)])
claim("variance / exposure below 40 %", ratio("차이 분산", "노출 균형", lambda e: d4[e] < 40), -13, .5); claim("exposure / variance from 40 %", ratio("노출 균형", "차이 분산", lambda e: d4[e] >= 40), -2.3, .06)
xs = lambda p, keep: np.array([E4[e, p]["excess"] for e in env4 if keep(e)])
claim("excess variance below 40", xs("차이 분산", lambda e: d4[e] < 40).mean(), .8, .06); claim("  max", xs("차이 분산", lambda e: d4[e] < 40).max(), 9, .5)
claim("excess exposure from 40", xs("노출 균형", lambda e: d4[e] >= 40).mean(), 3.7, .06); claim("excess variance from 40", xs("차이 분산", lambda e: d4[e] >= 40).mean(), 6.3, .06)
claim("excess of the connection policy below 20", xs("연결 강도", lambda e: d4[e] < 20).mean(), 43, .5)
rel = lambda p, keep: 100 * (np.exp(np.nanmean([np.log(E4[e, p]["rel_mse"]) for e in env4 if keep(E4[e, p])])) - 1)
for p, g, v in (("노출 균형", 0, -2.4), ("노출 균형", 1, -23), ("차이 분산", 1, -26)): claim(f"{p} / random, skew {g} %", rel(p, lambda r: r["gamma"] == g), v, .5)
claim("variance / random, no upper limit %", rel("차이 분산", lambda r: r["upper"] == 0), -26, .5); claim("  strict", rel("차이 분산", lambda r: r["upper"] == 1), -3, .5)
from latex_tables import excess1, excess2
ex, P1 = excess1(); f1 = lambda q, t, b: ex[:, next(i for i, p in enumerate(P1) if (p.stage1, p.trigger, p.rule, p.batch) == ("connect", t, q, b) and (p.scope == "all" or q not in "AD" or not b))]
for q_, t, b, v, x in (("conn", "connected", 5, 3.0, 5), ("v", "connected", 5, 4.2, 16), ("exp", "connected", 0, 5.2, 7), ("conn", "connected", 1, 3.2, None), ("A", "connected", 1, 40, None), ("A", "testers", 1, 18, None)):
    claim(f"screening excess {q_} {t} {b}", f1(q_, t, b).mean(), v, .5 if v > 10 else .06)
    if x: claim("  max", f1(q_, t, b).max(), x, .5)
claim("D and w always worse than A", float(all(f1(o, t, 1).mean() > f1("A", t, 1).mean() for o in "Dw" for t in ("connected", "exp", "testers"))), 1, 0)
ex, P2 = excess2(); k = next(i for i, p in enumerate(P2) if p.rule == "A" and p.trigger == "v" and abs(p.theta - .2811) < .001); claim("delayed A in the free-range screening condition", ex[2, k], .3, .06)
x = Result("exp3", "M10"); claim("M=10, last variance threshold: switched", float((x.col("switched_at")[:, grp("A", "A", 2)] >= 0).sum()), 0, 0)
y = 100 * np.array([m["skew"][I("A")] / m["skew"][I(o)] - 1 for o in ("v", "conn", "exp")]); claim("A over the other rules, skew: largest %", y.max(), 19, .5); claim("  smallest", y.min(), 14, .6)
x = Result("size", "n50_base_20").mean(common=True); claim("delayed A / random, 20 known items %", 100 * (x[5] / x[0] - 1), 12, .5)
low = {r["setting"]: r for r in q["low"]}
claim("rejected settings: variance rule, whole batch %", low["차이 분산, 일괄"]["all"][0], 2.0, .06); claim("  below 10", low["차이 분산, 일괄"]["0"][0], 3.9, .06)
claim("  against exposure balance %", q["batch_against_exposure"][0], -10, .5)
late = [1 + r["all"][0] / 100 for k, r in low.items() if "절반" in k]; claim("  late switching, smallest ratio", min(late), 2.4, .05); claim("  largest", max(late), 4.0, .05)
claim("  settings clearly better than the variance rule", sum(r["all"][2] < 0 for r in low.values()), 0, 0)
import csv
dz = {}
for r in csv.DictReader(open(ROOT / "design_loss.csv")): dz.setdefault(r["condition"], {})[r["policy"]] = {k: float(v) for k, v in r.items() if k not in ("condition", "policy")}
dz = list(dz.values()); chg = lambda c, k, p="차이 분산": 100 * (c[p][k] / c["노출 균형"][k] - 1)
claim("design variance, high exposure, smallest %", min(chg(c, "design") for c in dz[:4]), 2, .5); claim("  largest", max(chg(c, "design") for c in dz[:4]), 25, .5)
claim("exposure 33: MSE of the variance rule %", chg(dz[4], "mse"), -10, .5); claim("exposure 8: design variance of the connection rule %", chg(dz[6], "design", "연결 강도"), -3, .5); claim("  its MSE %", chg(dz[6], "mse", "연결 강도"), 25, .5)

for r, v in zip([p for p in q["parts"] if p["lo"] != 0 or p["up"] == 10], ((-21.3, -1.0, .3, .83, .92), (-8.3, .8, 1.5, .96, 1.00), (2.4, 5.0, 2.9, .99, 1.00), (-24.0, -.5, .3, .83, .94), (-10.9, 1.5, 1.9, .95, 1.01), (1.5, 4.6, 2.6, .99, 1.00))):
    for k, x in zip(("mse", "mse_adj", "mae"), v): claim(f"parts {r['data']} from {r['lo']} {k}", r[k]["change"], x, .06)
    claim("  slope variance", r["slope"]["차이 분산"], v[3], .0055); claim("  slope exposure", r["slope"]["노출 균형"], v[4], .0055)
r = next(p for p in q["parts"] if p["data"] == "exp5" and p["lo"] == 10); claim("fresh 10-40 lo", r["mse"]["lo"], -15.0, .06); claim("  hi", r["mse"]["hi"], -6.5, .06)
claim("range groups whose interval excludes 0", sum(v["lo"] > 0 or v["hi"] < 0 for k, v in q["range"].items() if k.endswith("above")), 0, 0)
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
