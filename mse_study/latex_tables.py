"""Write the report's tables from the stored results. python latex_tables.py OUTDIR"""
import sys
import warnings
from pathlib import Path

from stats import *

warnings.filterwarnings("ignore")
RULE = dict(A="A-최적", D="D-최적", v="차이 분산", w="승률 가중치", conn="연결 강도", exp="최소 노출", random="무작위")
ENVS = ["L1U1", "L0U0", "loose2", "loose1", "L1U0", "L0U1", "known10", "skew", "free_span", "M10", "n30M20"]


def screen(out):
    R = [Result("exp1", e) for e in ENVS]
    ix = {(p.stage1, p.trigger, p.rule, p.scope, p.batch): i for i, p in enumerate(R[0].policies)}
    rows = [("random", len(ix) and [i for i, p in enumerate(R[0].policies) if p.stage1 == "random"][0])]
    M = {}
    for q in ("random", "exp", "conn", "v", "A", "D", "w"):
        M[q] = [r.mean()[ix["connect", "connected", q, "all" if q in "AD" else "batch", 1]] for r in R]
    base = [r.mean()[[i for i, p in enumerate(r.policies) if p.stage1 == "random"][0]] for r in R]
    best = [min(M[q][k] for q in M) for k in range(len(R))]
    text = ["완전 무작위 정책 & " + " & ".join(f"{x:.3f}" for x in base) + r"\\", r"\midrule"]
    for q, m in M.items():
        text.append(RULE[q] + " & " + " & ".join((r"\textbf{%.3f}" if round(x, 3) == round(b, 3) else "%.3f") % x for x, b in zip(m, best)) + r"\\")
    (out / "screen.tex").write_text("\n".join(text))


def scope(out):
    names = dict(L0U0="제약 없음", loose2=r"느슨함 ($\pm2$)", loose1=r"느슨함 ($\pm1$)", L1U1="엄격함", L1U0="엄격한 하한만", L0U1="엄격한 상한만")
    text = []
    for e, lab in names.items():
        r = Result("exp1", e)
        ix = {(p.trigger, p.rule, p.scope, p.batch): i for i, p in enumerate(r.policies) if p.stage1 == "connect"}
        cells = []
        for q in "AD":
            a, b = ix["connected", q, "all", 1], ix["connected", q, "batch", 1]
            c = r.contrast(a, b)
            cells += [f"{r.mean()[b]:.4f}", f"{r.mean()[a]:.4f}", f"${1000 * c['mean']:+.1f}$ [{1000 * c['lo']:+.1f}, {1000 * c['hi']:+.1f}]".replace("[-", "[$-$").replace(", -", ", $-$")]
        text.append(lab + " & " + " & ".join(cells) + r"\\")
    (out / "scope.tex").write_text("\n".join(text))


POL = ["완전 무작위", "즉시 A-최적", "연결 강도", "차이 분산", "노출 균형", "지연 A-최적"]
SHOW = ["노출 균형", "차이 분산", "연결 강도", "지연 A-최적", "완전 무작위", "즉시 A-최적"]


def rows4(name="exp4"):
    from figures import table4
    return table4(name)


def reach(out):
    """Set sizes usable in the policy comparison for every pair of item and tester counts (default spread, sigma .5)."""
    z = np.genfromtxt(ROOT / "exp0_connect.csv", delimiter=",", names=True)
    z = z[(z["limit"] == 1) & (z["uniform"] == 0) & (z["free_span"] == 0) & (z["sigma"] == .5)]
    text = []
    for n in (10, 30, 50, 100):
        for g in (0, 1):
            c = []
            for K in (10, 50, 100, 300):
                q = z[(z["n"] == n) & (z["K"] == K) & (z["gamma"] == g)]
                ok = [int(m) for m in sorted(set(q["size"])) if (q[q["size"] == m]["p_connect"] >= .95).all()]
                full = [m for m in ok if m < n]
                if g == 1:                          # with every item known skew has no meaning
                    q0 = z[(z["n"] == n) & (z["K"] == K) & (z["size"] == n)]
                    ok = full
                c.append(f"{min(full)}개 이상" if full else ("전부 알 때만" if n in ok and g == 0 else "--"))
            text.append((f"{n}" if g == 0 else "") + f" & {g} & " + " & ".join(c) + r"\\" + (r"\addlinespace" if g else ""))
    (out / "reach.tex").write_text("\n".join(text))


def stage1(out):
    """Stage 1 rules: paired change against the exposure-first rule, averaged over the 22 switching conditions."""
    lab = dict(L1U1="기준 실험조건", skew="편중도 1", free_span="점수 범위 비고정", M10="$M=10$")
    f = lambda c, b: f"${100 * c['mean'] / b:+.1f}$ [{100 * c['lo'] / b:+.1f}, {100 * c['hi'] / b:+.1f}]".replace("[-", "[$-$").replace(", -", ", $-$")
    text = []
    for e, name in lab.items():
        a, b = Result("exp3", e), Result("exp3b", e)
        base = a.mean()[-1]
        cells = []
        for s in ("count", "join"):
            for q in ("conn", "v", "A"):
                i = [k for k, p in enumerate(a.policies) if p.stage1 == "connect" and p.rule == q]
                j = [k for k, p in enumerate(b.policies) if p.stage1 == s and p.rule == q]
                n = len(b.data)
                cells.append(f(paired(np.nanmean(b.col("mse")[:, j], 1) - np.nanmean(a.col("mse")[:n, i], 1)), base))
        text.append(name + " & " + " & ".join(cells) + r"\\")
    (out / "stage1.tex").write_text("\n".join(text))


def overall(out, name="exp4", file="overall"):
    rows = rows4(name)
    text = []
    for p in SHOW:
        q = [r for r in rows if r["policy"] == p]
        ex = np.array([r["excess"] for r in q])
        sig = lambda f: "--" if p == "완전 무작위" else str(sum(f(r) for r in q))
        text.append(f"\\pn{{{NUM[p]}}} {p} & {sum(max(r['best'], r['joint']) for r in q):.0f} & {sum(r['tied'] for r in q):.0f} & {np.nanmean(ex):.1f} & {np.nanmedian(ex):.1f} & {np.nanquantile(ex, .9):.1f} & {np.nanmax(ex):,.0f} & {sig(lambda r: r['vs_random_hi'] < 0)} & {sig(lambda r: r['vs_random_lo'] > 0)}" + r"\\")
    (out / f"{file}.tex").write_text("\n".join(text))


def byexpo(out, name="exp4", file="byexpo"):
    """Mean and largest excess by the mean exposure per item."""
    rows = {(r["env"], r["policy"]): r for r in rows4(name)}
    E = sorted({e for e, _ in rows}); text = []
    x = np.array([2 * rows[e, "노출 균형"]["pairs"] / rows[e, "노출 균형"]["n"] for e in E])
    for u, v, lab in ((0, 10, "10회 미만"), (10, 20, "10--20회"), (20, 40, "20--40회"), (40, 80, "40--80회"), (80, 160, "80--160회"), (160, 1e9, "160회 이상")):
        s = (x >= u) & (x < v)
        ex = {p: np.array([rows[e, p]["excess"] for e in E])[s] for p in SHOW}
        m = {p: np.nanmean(q) for p, q in ex.items()}
        text.append(f"{lab} & {s.sum()} & " + " & ".join((r"\textbf{%s}" if m[p] == min(m.values()) else "%s") % f"{m[p]:,.1f}" + f" ({np.nanmax(ex[p]):,.0f})" for p in SHOW) + r"\\" + (r"\midrule" if v == 40 else ""))
    (out / f"{file}.tex").write_text("\n".join(text))


def guide(out):
    rows = [r for r in rows4() if 2 * r["pairs"] / r["n"] >= 40]
    text = []
    for g, gl in ((0, "0"), (1, "1")):
        for k, lab in (("narrow", "좁음 (약 2)"), ("log19", r"$\log19\approx2.9$"), ("wide", "넓음 (3--5)")):
            q = {p: np.array([r["excess"] for r in rows if r["policy"] == p and r["gamma"] == g and r["range"] == k]) for p in POL}
            m = {p: np.nanmean(v) for p, v in q.items()}
            b = min(m.values())
            text.append((gl if k == "narrow" else "") + f" & {lab} & {len(q['완전 무작위'])} & " + " & ".join((r"\textbf{%.1f}" if m[p] == b else "%.1f") % m[p] for p in SHOW) + r"\\" + (r"\midrule" if g == 0 and k == "wide" else ""))
    (out / "guide.tex").write_text("\n".join(text))


def limits(out):
    """Mean excess by how strict the exposure limits are and by the number of known items."""
    rows = rows4(); text = []
    for k, lab in ((0, "없음"), (3, r"느슨함 ($\pm2$)"), (2, r"느슨함 ($\pm1$)"), (1, "엄격함")):
        m = {p: np.nanmean([r["excess"] for r in rows if r["policy"] == p for z in ("lower", "upper") if r[z] == k]) for p in POL}
        text.append(("노출 제약" if k == 0 else "") + f" & {lab} & " + " & ".join((r"\textbf{%.1f}" if m[p] == min(m.values()) else "%.1f") % m[p] for p in SHOW) + r"\\" + (r"\midrule" if k == 1 else ""))
    for k, lab in ((5, "5개"), (10, "10개"), (20, "20개"), (40, "40개"), (999, "전부")):
        m = {p: np.nanmean([r["excess"] for r in rows if r["policy"] == p and (999 if r["known_all"] else r["size"]) == k]) for p in POL}
        text.append(("아는 item 수" if k == 5 else "") + f" & {lab} & " + " & ".join((r"\textbf{%.1f}" if m[p] == min(m.values()) else "%.1f") % m[p] for p in SHOW) + r"\\" + (r"\midrule" if k == 999 else ""))
    for k in (0, .5, 1, 1.5):
        m = {p: np.nanmean([r["excess"] for r in rows if r["policy"] == p and r["sigma"] == k and not r["known_all"]]) for p in POL}
        if k == .5:                                  # 42 conditions keep every variable but the resources at its baseline value
            b = {p: np.nanmean([r["excess"] for r in rows if r["policy"] == p and r["sigma"] == k and not r["known_all"] and not r["env"].endswith("base")]) for p in POL}
        text.append((r"크기 차이 $\sigma_{\mathrm{testers}}$" if k == 0 else "") + f" & {k:g} & " + " & ".join((r"\textbf{%.1f}" if m[p] == min(m.values()) else "%.1f") % m[p] for p in SHOW) + r"\\")
        if k == .5:
            text.append(r" & 0.5 (42개 제외) & " + " & ".join((r"\textbf{%.1f}" if b[p] == min(b.values()) else "%.1f") % b[p] for p in SHOW) + r"\\")
    (out / "limits.tex").write_text("\n".join(text))


def knowntab(out):
    """The size experiment with 50 items: share of testers asked every possible pair, connection, MSE."""
    from experiments import final_policies
    names, _ = final_policies(); text = []
    for tag, lab in (("base", "$M=30$"), ("M10", "$M=10$"), ("skewM10", "$M=10$, 편중도 1")):
        first = True
        for m in (5, 7, 10, 20, 40, 50):
            f = ROOT / "size" / f"n50_{tag}_{m}.npz"
            if not f.exists():
                continue
            r = Result("size", f.stem); mu = r.mean(common=True)
            text.append((lab if first else "") + f" & {m} & {100 * np.nanmean(r.col('full_set')[:, 0] / r.env.K):.0f} & {100 * r.ok[:, 1:].mean():.0f} & {np.nanmean(r.col('t')[:, 0]):,.0f} & " + " & ".join((r"\textbf{%.4f}" if mu[names.index(p)] == mu.min() else "%.4f") % mu[names.index(p)] for p in SHOW) + r"\\")
            first = False
        text[-1] += r"\addlinespace"
    (out / "known.tex").write_text("\n".join(text))


def cells(out):
    """Exposure rule: product of MSE and mean exposure for the reachable baseline conditions."""
    rows = {(int(r["n"]), int(r["K"]), int(r["M"]), r["policy"]): r for r in rows4() if r["env"].endswith("base")}
    text, prod = [], []
    for n in (10, 30, 50, 100):
        for K in (10, 50, 100, 300):
            c = []
            for M in (10, 20, 30):
                r = rows.get((n, K, M, "노출 균형"))
                if r is None:
                    c += ["--"] * 3; continue
                x = 2 * r["pairs"] / n; prod.append(r["mse"] * x)
                c += [f"{x:.0f}", f"{r['mse']:.3f}", f"{r['mse'] * x:.1f}"]
            if any(x != "--" for x in c):
                text.append(f"{n} & {K} & " + " & ".join(c) + r"\\")
    print("product range", min(prod), max(prod), np.median(prod))
    (out / "cells.tex").write_text("\n".join(text))


def budget(out):
    """Same planned number of questions, split over different numbers of testers (baseline conditions)."""
    rows = {(int(r["n"]), int(r["K"]), int(r["M"]), r["policy"]): r for r in rows4() if r["env"].endswith("base")}
    text = []
    for n, pairs in ((10, ((100, 30), (300, 10))), (30, ((100, 30), (300, 10))), (50, ((100, 30), (300, 10))), (100, ((100, 30), (300, 10)))):
        for a, (K, M) in enumerate(pairs):
            q = {p: rows[n, K, M, p] for p in POL}
            text.append((f"{n} & {K * M:,}" if a == 0 else " & ") + f" & {K} & {M} & {q['완전 무작위']['pairs']:,.0f} & " + " & ".join(f"{q[p]['mse']:.4f}" for p in SHOW) + r"\\" + (r"\addlinespace" if a else ""))
    (out / "budget.tex").write_text("\n".join(text))


def every(out):
    """Appendix: the best policy and its statistical ties in each condition of experiment 4."""
    rows = rows4()
    names = {}
    for r in rows:
        names.setdefault(r["env"], []).append(r)
    short = {"완전 무작위": "무", "즉시 A-최적": "즉", "연결 강도": "연", "차이 분산": "차", "노출 균형": "노", "지연 A-최적": "지"}
    lim = {0: "없음", 1: r"$\pm0$", 2: r"$\pm1$", 3: r"$\pm2$"}
    text = []
    for e in sorted(names, key=lambda e: (names[e][0]["n"], names[e][0]["K"], names[e][0]["M"], not e.endswith("base"), e)):
        q = names[e]; r = q[0]
        b = next(x for x in q if x["best"])
        others = " ".join(short[x["policy"]] for x in q if x["tied"] and not x["best"]) or "없음"
        rng = {"log19": r"$\log19$", "wide": "넓음", "narrow": "좁음"}[r["range"]]
        void = r["known_all"]
        text.append(f"{r['n']:.0f} & {r['K']:.0f} & {r['M']:.0f} & {lim[int(r['lower'])]} & {lim[int(r['upper'])]} & {'전부' if void else '%d' % r['size']} & {'--' if void else '%.1f' % r['sigma']} & {'--' if void else '%d' % r['gamma']} & {'정규' if r['dist'] == 'normal' else '균등'} & {rng} & {'실패' if np.isnan(q[0]['mse']) else '%.4f' % q[0]['mse']} & {b['mse']:.4f} & {b['policy']} & {others}" + r"\\")
    (out / "every.tex").write_text("\n".join(text))


def metrics(out):
    rows = rows4(); text = []
    for p in SHOW:
        q = [r for r in rows if r["policy"] == p]; b = {r["env"]: r for r in rows if r["policy"] == "완전 무작위"}
        rel = lambda k: 100 * (np.exp(np.nanmean([np.log(r["rel_" + k]) for r in q if np.isfinite(b[r["env"]]["mse"])])) - 1)
        text.append(f"\\pn{{{NUM[p]}}} {p} & ${rel('mse'):+.1f}$ & ${rel('rmse'):+.1f}$ & ${rel('mae'):+.1f}$ & {100 * np.nanmean([r['top10'] for r in q if r['n'] >= 30]):.1f} & {np.nanmean([r['slope'] for r in q]):.3f} & ${rel('mse_adj'):+.1f}$ & {np.nanmean([r['fits'] for r in q if r['n'] == 50 and r['K'] == 100]):,.0f}" + r"\\")
    (out / "metrics.tex").write_text("\n".join(text))


def rangetab(out):
    import csv
    text = []
    for r in csv.DictReader(open(ROOT / "score_range.csv")):
        r = {k: float(v) for k, v in r.items()}
        if r["exposure"] == 120:
            text.append(f"{r['n']:.0f} & {r['gap']:.3f} & {r['sd']:.2f} & {r['mse']:.4f} & {r['theory']:.4f} & {r['prob_rmse']:.1f} & {r['nmse']:.3f} & {r['swap']:.0f}" + r"\\")
    (out / "range.tex").write_text("\n".join(text))


def thresholds(out):
    d = json.loads((ROOT / "exp0_thresholds.json").read_text())["connect"]
    lab = dict(A=r"평균 분산 $\mathrm{tr}(\Sigma)/n_{\mathrm{items}}$ (이하)", v=r"최대 차이 분산 $\max v_{ij}$ (이하)", D=r"로그 행렬식 $\log\det I_{-1}/(n_{\mathrm{items}}-1)$ (이상)", conn=r"연결 강도 $\lambda_2$ (이상)", w=r"가중치의 최대 변화량 (이하)")
    text = []
    for k, l in lab.items():
        q = [r for r in d if r["trigger"] == k]
        text.append(l + " & " + " & ".join(f"{r['theta']:.4g}" for r in q) + " & " + " & ".join(f"{100 * r['switched']:.0f}/{100 * r['switched_skew']:.0f}" for r in q) + r"\\")
    (out / "thresholds.tex").write_text("\n".join(text))


def case(out):
    text = []
    for M in (5, 10, 20, 25, 30, 35):
        r = Result("case", f"M{M}"); m = r.mean(common=True); x = 2 * r.mean("t")[0] / r.env.n
        cells = [f"{m[k]:.4f}" for k in (6, 5, 4, 7, 2, 1, 0)]
        c = r.contrast(1, 0)
        text.append(f"{M} & {x:.0f} & " + " & ".join(cells) + (f" & {4.8 / x:.4f}" if x >= 40 else " & --") + r"\\" + (r"\midrule" if M == 10 else ""))
    (out / "case.tex").write_text("\n".join(text))


# ------------------------------------------------------------------ version 4
NUM = dict(zip(SHOW, range(1, 7)))
num = lambda x, d=1: f"${x:+.{d}f}$"
span = lambda q, d=1: f"{num(q['change'], d)} [{num(q['lo'], d)}, {num(q['hi'], d)}]"


def follow():
    return json.loads((ROOT / "followup.json").read_text())


def excess1():
    """Excess over the best of the 77 settings of the first screening, per rule and switching time."""
    M = np.array([Result("exp1", e).mean() for e in ("L1U1", "L0U0", "L1U0", "L0U1", "loose1", "loose2", "known10", "skew", "free_span", "M10", "n30M20")])
    return 100 * (M / M.min(1, keepdims=True) - 1), Result("exp1", "L1U1").policies


def excess2():
    """The same for the second screening with the exposure order in Stage 1."""
    R = [Result("exp3", e) for e in ("L1U1", "skew", "free_span", "M10")]
    k = [i for i, p in enumerate(R[0].policies) if p.stage1 == "connect"] + [len(R[0].policies) - 1]
    M = np.array([r.mean()[k] for r in R])
    return 100 * (M / M.min(1, keepdims=True) - 1), [R[0].policies[i] for i in k]


def select(out):
    f = lambda x: f"{x.mean():.1f} ({x.max():.0f})"
    ex, P = excess1(); ix = {(p.stage1, p.trigger, p.rule, p.scope, p.batch): i for i, p in enumerate(P)}; text = []
    for q in ("exp", "v", "conn", "random", "A", "D", "w"):
        text.append(RULE[q] + " & " + " & ".join(f(ex[:, ix["connect", t, q, "all" if q in "AD" else "batch", 1]]) for t in ("connected", "exp", "testers")) + r"\\")
    (out / "select1.tex").write_text("\n".join(text))
    ex, P = excess2(); text = []
    for lab, t, th in (("연결 직후", "connected", 0), ("모든 item이 20번 이상 나온 뒤", "exp", 20), ("tester의 절반이 마친 뒤", "testers", 50), (r"최대 차이 분산이 0.281 이하", "v", .2811), (r"평균 분산이 0.083 이하", "A", .08281), (r"$\lambda_2$가 2.02 이상", "conn", 2.018)):
        text.append(lab + " & " + " & ".join(f(ex[:, next(i for i, p in enumerate(P) if p.rule == q and p.trigger == t and abs(p.theta - th) < .002)]) for q in ("v", "conn", "A")) + r"\\")
    (out / "select2.tex").write_text("\n".join(text))


def lowtab(out):
    text = []
    for r in follow()["low"]:
        c = lambda t: f"${r[t][0]:+,.1f}$" if abs(r[t][0]) < 100 else f"${r[t][0]:+,.0f}$"
        d = 1 if abs(r["all"][0]) < 100 else 0
        text.append((r"\midrule " if r["setting"] == "노출 균형" else "") + f"{r['setting']} & {c('all')} [${r['all'][1]:+.{d}f}$, ${r['all'][2]:+.{d}f}$] & {c('0')} & {c('10')} & {c('20')}" + r"\\")
    (out / "low.tex").write_text("\n".join(text).replace("$-0.0$", "$0.0$"))


def gaptab(out):
    import csv
    z = {(int(r["M"]), r["rule"]): r for r in csv.DictReader(open(ROOT / "chosen_gap.csv"))}; Q = ("random", "exp", "conn", "v", "A", "D", "w")
    text = [f"{lab} & " + " & ".join(f"{float(z[M, q][k]):.2f}" for q in Q) + r"\\" + e for lab, M, k, e in (("기준 실험조건: 추정 점수 차이", 30, "gap", ""), ("기준 실험조건: 추정 승률", 30, "favourite", r"\addlinespace"), ("$M=10$: 추정 점수 차이", 10, "gap", ""), ("$M=10$: 추정 승률", 10, "favourite", ""))]
    (out / "gap.tex").write_text("\n".join(text))


def designtab(out):
    import csv
    z = {}
    for r in csv.DictReader(open(ROOT / "design_loss.csv")):
        z.setdefault(r["condition"], {})[r["policy"]] = {k: float(v) for k, v in r.items() if k not in ("condition", "policy")}
    text = []
    for c, q in list(z.items())[:5]:
        v, b = q["차이 분산"], q["노출 균형"]
        text.append(f"{c} & {b['exposure']:.0f} & {v['information']:.3f} & {b['information']:.3f} & {num(100 * (v['design'] / b['design'] - 1))} & {num(100 * (v['mse'] / b['mse'] - 1))} [{num(v['mse_lo'])}, {num(v['mse_hi'])}]" + r"\\")
    (out / "design.tex").write_text("\n".join(text))


def switchtab(out):
    lab = {0: "40회 미만", 40: "40--80회", 80: "80--160회", 160: "160회 이상"}; text = []
    for r in follow()["switching"]:
        text.append(f"{lab[r['lo']]} & {r['n']} & " + " & ".join(f"{r[k]:.1f}" if r[k] < 1 else f"{r[k]:.0f}" for k in ("switched0", "switched1", "stage2_0", "stage2_1")) + r"\\")
    (out / "switch.tex").write_text("\n".join(text))


def confirmtab(out):
    text = []
    for i, r in enumerate(follow()["fresh"]):
        text.append(("40회 미만" if i == 0 else "40회 이상" if i == 3 else "") + f" & {r['a']} $-$ {r['b']} & {r['n']} & {span(r)} & {r['wins']} & " + ("$<0.001$" if r["holm"] < .001 else f"{r['holm']:.3f}" if r["holm"] < .01 else f"{r['holm']:.2f}") + r"\\" + (r"\midrule" if i == 2 else ""))
    (out / "fresh.tex").write_text("\n".join(text))


def parts(out):
    q = {(r["data"], r["lo"], r["up"]): r for r in follow()["parts"]}; text = []
    for lab, f in (("확장", "exp4"), ("확인", "exp5")):
        for i, (n, lo, up) in enumerate((("10회 미만", 0, 10), ("10--40회", 10, 40), ("40회 이상", 40, 1e9))):
            r = q[f, lo, up]
            text.append(f"{lab if not i else ''} & {n} & {r['n']} & {span(r['mse'])} & {span(r['mse_adj'])} & {span(r['mae'])} & {r['slope']['차이 분산']:.2f} & {r['slope']['노출 균형']:.2f}" + r"\\" + (r"\midrule" if f == "exp4" and i == 2 else ""))
    (out / "parts.tex").write_text("\n".join(text))


def rangeeffect(out):
    z = follow()["range"]; text = []
    for k, lab in (("narrow", "좁음 (약 2)"), ("log19", r"$\log19\approx2.9$"), ("wide", "넓음 (3--5)")):
        text.append(lab + " & " + " & ".join(f"{span(z[f'{k}_{g}_above'])} & {z[f'{k}_{g}_above']['n']}" for g in (0, 1)) + r"\\")
    (out / "rangeeffect.tex").write_text("\n".join(text).replace("$-0.0$", "$0.0$"))


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for f in sys.argv[2:] or ["screen", "scope", "stage1", "reach", "thresholds", "case", "rangetab", "overall", "byexpo", "guide", "limits", "knowntab", "budget", "every", "cells", "metrics", "select", "lowtab", "gaptab", "designtab", "switchtab", "confirmtab", "rangeeffect", "parts"]:
        globals()[f](out)
