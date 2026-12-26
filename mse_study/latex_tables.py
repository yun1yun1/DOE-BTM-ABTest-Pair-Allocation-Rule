"""Write the report's tables from the stored results. python latex_tables.py OUTDIR"""
import sys
import warnings
from pathlib import Path

from stats import *

warnings.filterwarnings("ignore")
RULE = dict(A="A", D="D", v="차이 분산", w="승률 가중치", conn="연결 강도", exp="노출 횟수", random="무작위")
ENVS = ["L1U1", "L0U0", "L1U0", "L0U1", "skew", "free_span", "M10", "n30M20"]


def screen(out):
    R = [Result("exp1", e) for e in ENVS]
    ix = {(p.stage1, p.trigger, p.rule, p.scope, p.batch): i for i, p in enumerate(R[0].policies)}
    rows = [("random", len(ix) and [i for i, p in enumerate(R[0].policies) if p.stage1 == "random"][0])]
    M = {}
    for q in ("random", "exp", "conn", "v", "A", "D", "w"):
        M[q] = [r.mean()[ix["connect", "connected", q, "all" if q in "AD" else "batch", 1]] for r in R]
    base = [r.mean()[[i for i, p in enumerate(r.policies) if p.stage1 == "random"][0]] for r in R]
    best = [min(M[q][k] for q in M) for k in range(len(R))]
    text = ["무작위 (두 단계 모두) & " + " & ".join(f"{x:.3f}" for x in base) + r"\\", r"\midrule"]
    for q, m in M.items():
        text.append(RULE[q] + " & " + " & ".join((r"\textbf{%.3f}" if round(x, 3) == round(b, 3) else "%.3f") % x for x, b in zip(m, best)) + r"\\")
    (out / "screen.tex").write_text("\n".join(text))


def scope(out):
    names = dict(L0U0="제약 없음", L1U0="하한만", L0U1="상한만", L1U1="하한과 상한")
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


POL = ["무작위", "기본안(A)", "연결 강도", "차이 분산", "노출 균형", "늦은 A"]


def rows4():
    from figures import table4
    return table4()


def overall(out):
    rows = rows4()
    text = []
    for p in ["노출 균형", "차이 분산", "연결 강도", "늦은 A", "무작위", "기본안(A)"]:
        q = [r for r in rows if r["policy"] == p]
        ex = np.array([r["excess"] for r in q])
        sig = lambda f: "--" if p == "무작위" else str(sum(f(r) for r in q))
        text.append(f"{p} & {sum(r['best'] for r in q):.0f} & {sum(r['tied'] for r in q):.0f} & {ex.mean():.1f} & {np.quantile(ex, .9):.1f} & {ex.max():.1f} & {sig(lambda r: r['vs_random_hi'] < 0)} & {sig(lambda r: r['vs_random_lo'] > 0)}" + r"\\")
    (out / "overall.tex").write_text("\n".join(text))


def guide(out):
    rows = rows4()
    text = []
    for g, gl in ((0, "없음"), (1, "있음")):
        for k, lab in (("narrow", "좁음 (약 2)"), ("log19", r"$\log19\approx2.9$"), ("wide", "넓음 (3--5)")):
            q = {p: np.array([r["excess"] for r in rows if r["policy"] == p and r["gamma"] == g and r["range"] == k]) for p in POL}
            m = {p: v.mean() for p, v in q.items()}
            b = min(m.values())
            text.append((gl if k == "narrow" else "") + f" & {lab} & {len(q['무작위'])} & " + " & ".join((r"\textbf{%.1f}" if m[p] == b else "%.1f") % m[p] for p in ("노출 균형", "차이 분산", "연결 강도", "늦은 A", "무작위", "기본안(A)")) + r"\\" + (r"\midrule" if g == 0 and k == "wide" else ""))
    (out / "guide.tex").write_text("\n".join(text))


def budget(out):
    """Same total number of questions, split over different numbers of testers (baseline conditions)."""
    rows = {(int(r["n"]), int(r["K"]), int(r["M"]), r["policy"]): r for r in rows4() if r["env"].endswith("base")}
    text = []
    for n, pairs in ((10, ((50, 20), (100, 10))), (10, ((100, 30), (300, 10))), (30, ((100, 30), (300, 10))), (50, ((100, 30), (300, 10)))):
        for a, (K, M) in enumerate(pairs):
            q = {p: rows[n, K, M, p] for p in POL}
            text.append((f"{n} & {K * M:,}" if a == 0 else " & ") + f" & {K} & {M} & {q['무작위']['pairs']:,.0f} & " + " & ".join(f"{q[p]['mse']:.4f}" for p in ("노출 균형", "차이 분산", "연결 강도", "무작위", "기본안(A)")) + r"\\" + (r"\addlinespace" if a else ""))
    (out / "budget.tex").write_text("\n".join(text))


def every(out):
    """Appendix: the best policy and its statistical ties in each of the 144 environments."""
    rows = rows4()
    names = {}
    for r in rows:
        names.setdefault(r["env"], []).append(r)
    short = {"무작위": "무", "기본안(A)": "A", "연결 강도": "연", "차이 분산": "차", "노출 균형": "노", "늦은 A": "늦"}
    text = []
    for e in sorted(names, key=lambda e: (names[e][0]["n"], names[e][0]["K"], names[e][0]["M"], not e.endswith("base"), e)):
        q = names[e]; r = q[0]
        b = next(x for x in q if x["best"])
        others = " ".join(short[x["policy"]] for x in q if x["tied"] and not x["best"]) or "--"
        rng = {"log19": r"$\log19$", "wide": "넓음", "narrow": "좁음"}[r["range"]]
        lim = {(1, 1): "모두", (1, 0): "하한", (0, 1): "상한", (0, 0): "없음"}[int(r["lower"]), int(r["upper"])]
        text.append(f"{r['n']:.0f} & {r['K']:.0f} & {r['M']:.0f} & {lim} & {100 * r['share']:.0f} & {r['sigma']:.1f} & {r['gamma']:.0f} & {'정규' if r['dist'] == 'normal' else '균등'} & {rng} & {q[0]['mse']:.4f} & {b['mse']:.4f} & {b['policy']} & {others}" + r"\\")
    (out / "every.tex").write_text("\n".join(text))


def cells(out):
    rows = {(int(r["n"]), int(r["K"]), int(r["M"]), r["policy"]): r for r in rows4() if r["env"].endswith("base")}
    text = []
    for n, K in ((10, 50), (10, 100), (10, 300), (30, 100), (30, 300), (50, 100), (50, 300), (100, 300)):
        c = []
        for M in (10, 20, 30):
            r = rows[n, K, M, "노출 균형"]; x = 2 * r["pairs"] / n
            c += [f"{x:.0f}", f"{r['mse']:.3f}", f"{r['mse'] * x:.1f}"]
        text.append(f"{n} & {K} & " + " & ".join(c) + r"\\")
    (out / "cells.tex").write_text("\n".join(text))


def metrics(out):
    rows = rows4(); text = []
    for p in ("노출 균형", "차이 분산", "연결 강도", "늦은 A", "무작위", "기본안(A)"):
        q = [r for r in rows if r["policy"] == p]; b = {r["env"]: r for r in rows if r["policy"] == "무작위"}
        rel = lambda k: 100 * (np.mean([r[k] / b[r["env"]][k] for r in q]) - 1)
        text.append(f"{p} & ${rel('mse'):+.1f}$ & ${rel('rmse'):+.1f}$ & ${rel('mae'):+.1f}$ & {100 * np.mean([r['top10'] for r in q if r['n'] >= 30]):.1f} & {np.mean([r['slope'] for r in q]):.3f} & ${rel('mse_adj'):+.1f}$ & {np.mean([r['fits'] for r in q if r['n'] == 50]):,.0f}" + r"\\")
    (out / "metrics.tex").write_text("\n".join(text))


def thresholds(out):
    d = json.loads((ROOT / "exp0_thresholds.json").read_text())["connect"]
    lab = dict(A=r"평균 분산 $\mathrm{tr}(\Sigma)/n$ (이하)", v=r"최대 차이 분산 $\max v_{ij}$ (이하)", D=r"로그 행렬식 $\log\det I/(n-1)$ (이상)", conn=r"연결 강도 $\lambda_2$ (이상)", w=r"가중치 변화 $\max|w_{ij}-w_{ij}^{\mathrm{prev}}|$ (이하)")
    text = []
    for k, l in lab.items():
        q = [r for r in d if r["trigger"] == k]
        text.append(l + " & " + " & ".join(f"{r['theta']:.4g}" for r in q) + " & " + " & ".join(f"{100 * r['switched']:.0f}/{100 * r['switched_skew']:.0f}" for r in q) + r"\\")
    (out / "thresholds.tex").write_text("\n".join(text))


def case(out):
    text = []
    for M in (20, 25, 30, 35):
        r = Result("case", f"M{M}"); m = r.mean(common=True); x = 2 * r.mean("t")[0] / r.env.n
        cells = [f"{m[k]:.4f}" for k in (6, 5, 4, 7, 2, 1, 0)]
        c = r.contrast(1, 0)
        text.append(f"{M} & {x:.0f} & " + " & ".join(cells) + f" & {4.8 / x:.4f}" + r"\\")
    (out / "case.tex").write_text("\n".join(text))


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    screen(out); scope(out); overall(out); guide(out); budget(out); every(out); cells(out); metrics(out); thresholds(out); case(out)
    for f in ("case",):
        print((out / f"{f}.tex").read_text(), "\n")
