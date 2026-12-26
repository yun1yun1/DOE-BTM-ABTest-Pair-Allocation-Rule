"""Figures of the report. python figures.py OUTDIR [name ...]"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from stats import *  # noqa: E402,F403

warnings.filterwarnings("ignore")
for f in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in f or "NotoSansCJK-Bold" in f:
        font_manager.fontManager.addfont(f)
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647", "#9a9a9a"
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 8, "axes.edgecolor": "#bbbbbb", "axes.linewidth": .6,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.unicode_minus": False, "pdf.fonttype": 3, "xtick.major.size": 0, "ytick.major.size": 0,
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
RULE = dict(A="A-최적", D="D-최적", v="차이 분산", w="승률 가중치", conn="연결 강도", exp="최소 노출", random="무작위")
RCOL = dict(conn=BLUE, A=ORANGE, v=AQUA, w=RED, D=VIOLET, exp=YELLOW, random="#444444")


def connection(out):
    z = np.genfromtxt(ROOT / "exp0_connect.csv", delimiter=",", names=True); z = z[z["limit"] == 1]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.45), sharey=True)
    for a, g, t in zip(ax, (0, 1), ("편중도 0", "편중도 1")):
        for m, c in zip((5, 10, 20, 40), ("#9ec5f4", "#5c9fe8", "#257de0", "#0f4a92")):
            q = z[(z["size"] == m) & (z["n"] > m) & (z["gamma"] == g)]
            y = [100 * q[q["K"] == K]["p_connect"].mean() for K in (10, 50, 100, 300)]
            a.plot(range(4), y, "-o", color=c, lw=1.6, ms=4, mec="white", mew=.6, label=f"평균 {m}개")
        a.axhline(95, color=GRAY, lw=.7, ls=(0, (3, 3)))
        a.set_xticks(range(4), ["10명", "50명", "100명", "300명"]); a.set_title(t); a.set_ylim(0, 104); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
        a.set_xlabel("tester 수")
    ax[0].set_ylabel("모든 item이 연결된 조사(%)")
    ax[1].legend(frameon=False, fontsize=7.5, loc="lower right", title="tester가 아는 item", title_fontsize=7.5); ax[0].text(-.12, 97, "95%", fontsize=7, color=MUTED, va="bottom")
    fig.tight_layout(); fig.savefig(out / "connection.pdf")


def index(res):
    return {(p.stage1, p.trigger, p.rule, p.scope, p.batch): i for i, p in enumerate(res.policies)}


def switching(out):
    envs = [("L1U1", "기준 조건"), ("M10", "질문 수 $M=10$"), ("skew", "편중도 1"), ("n30M20", "item 30개, $M=20$")]
    fig, ax = plt.subplots(1, 4, figsize=(6.9, 2.75), sharey=True)
    for a, (e, t) in zip(ax, envs):
        r = Result("exp1", e); ix = index(r); m = r.mean(); base = m[len(r.policies) - 2]
        for q in ("w", "D", "A", "random", "exp", "v", "conn"):
            y = [100 * (m[ix["connect", tr, q, "all" if q in "AD" else "batch", 1]] / base) for tr in ("connected", "exp", "testers")]
            a.plot(range(3), y, "-o", color=RCOL[q], lw=1.6, ms=3.8, mec="white", mew=.6, label=RULE[q], zorder=3 if q in ("conn", "v") else 2)
        a.set_yscale("log"); a.set_yticks([80, 100, 150, 200, 300, 500], ["80", "100", "150", "200", "300", "500"]); a.minorticks_off(); a.set_ylim(80, 620)
        a.axhline(100, color=GRAY, lw=.7, ls=(0, (3, 3))); a.set_xticks(range(3), ["연결\n직후", "최소\n20회", "절반\n완료"]); a.set_xlim(-.25, 2.25)
        a.set_title(t); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
    ax[0].set_ylabel("MSE (완전 무작위 = 100)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, frameon=False, fontsize=7.5, loc="lower center", columnspacing=1.2, handlelength=1.4)
    fig.tight_layout(rect=(0, .07, 1, 1), w_pad=.6); fig.savefig(out / "switching.pdf")


def scale(out):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5))
    order = ("random", "exp", "conn", "v", "A", "D", "w")
    for a, (e, t) in zip(ax, (("L1U1", "기준 조건 ($M=30$)"), ("M10", "질문 수 $M=10$"))):
        r = Result("exp1", e); ix = index(r)
        k = [ix["connect", "connected", q, "all" if q in "AD" else "batch", 1] for q in order]
        adj, mse, s = r.mean("mse_adj")[k], r.mean()[k], r.mean("slope")[k]
        y = np.arange(len(order))[::-1]
        a.barh(y, adj, height=.62, color=BLUE, label="척도를 맞춰도 남는 오차")
        a.barh(y, mse - adj, left=adj + mse.max() * .004, height=.62, color=ORANGE, label="척도를 맞추면 사라지는 오차")
        for yy, m, sl in zip(y, mse, s):
            a.text(m + mse.max() * .02, yy, f"{m:.3f}  (기울기 {sl:.2f})", va="center", fontsize=7)
        a.set_yticks(y, [RULE[q] for q in order]); a.set_xlim(0, mse.max() * 1.42); a.set_title(t); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True)
        a.set_xlabel("평균 MSE"); a.tick_params(axis="y", colors=INK)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, frameon=False, fontsize=7.5, loc="lower center")
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(out / "scale.pdf")


PCOL = {"완전 무작위": "#444444", "즉시 A-최적": ORANGE, "연결 강도": BLUE, "차이 분산": AQUA, "노출 균형": YELLOW, "지연 A-최적": VIOLET}


def table4(name="exp4"):
    import csv
    rows = list(csv.DictReader(open(ROOT / f"{name}_table.csv")))
    for r in rows:
        for k, v in r.items():
            if k not in ("env", "dist", "policy"):
                r[k] = float(v)
        r["range"] = "log19" if not r["free_span"] else "wide" if r["dist"] == "normal" else "narrow"
    return rows


def spread(out):
    rows = table4(); names = [p for p in PCOL if p != "완전 무작위"][::-1]
    rng = np.random.default_rng(1)
    fig, a = plt.subplots(figsize=(6.5, 2.5))
    lim = (-60, 200)
    for y, p in enumerate(names):
        v = np.array([r["vs_random"] for r in rows if r["policy"] == p and np.isfinite(r["vs_random"])]); c = np.clip(v, *lim)
        a.scatter(c, y + rng.uniform(-.24, .24, len(v)), s=9, color=PCOL[p], alpha=.55, lw=0)
        a.plot([np.median(v)] * 2, [y - .36, y + .36], color=INK, lw=1.6)
        a.text(np.median(v) + 1.5, y + .37, f"중앙값 {np.median(v):+.1f}%", fontsize=7, va="bottom")
        if (v > lim[1]).any():
            a.text(lim[1] + 3, y, f"200% 초과\n{int((v > lim[1]).sum())}개", fontsize=6.8, va="center", color=MUTED)
    a.axvline(0, color=GRAY, lw=.8, ls=(0, (3, 3))); a.set_yticks(range(len(names)), names); a.tick_params(axis="y", colors=INK)
    a.set_xlim(lim[0], lim[1] + 2); a.set_ylim(-.6, len(names) - .3); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True)
    a.set_xlabel("완전 무작위 정책 대비 MSE 변화(%).  0보다 왼쪽이면 더 정확하다")
    fig.tight_layout(); fig.savefig(out / "spread.pdf")


def factors(out):
    rows = table4(); names = ["연결 강도", "차이 분산", "노출 균형", "지연 A-최적"]
    groups = [("item 수", "n", [(10, "10개"), (30, "30개"), (50, "50개"), (100, "100개")]), ("tester 수", "K", [(10, "10명"), (50, "50명"), (100, "100명"), (300, "300명")]),
              ("최대 질문 수", "M", [(10, "10개"), (20, "20개"), (30, "30개")]), ("아는 item 수", "known", [(5, "5개"), (10, "10개"), (20, "20개"), (40, "40개"), (999, "전부")]),
              ("크기 차이 $\\sigma_{\\mathrm{testers}}$", "sigma", [(0, "0"), (.5, "0.5"), (1, "1.0"), (1.5, "1.5")]), ("편중도 $\\gamma_{\\mathrm{testers}}$", "gamma", [(0, "0"), (1, "1")]),
              ("점수 범위", "range", [("wide", "넓음"), ("log19", "log 19"), ("narrow", "좁음")]),
              ("노출 하한", "lower", [(1, "내림"), (2, "내림−1"), (3, "내림−2"), (0, "없음")]), ("노출 상한", "upper", [(1, "올림"), (2, "올림+1"), (3, "올림+2"), (0, "없음")])]
    for r in rows:
        r["known"] = 999 if r["known_all"] else r["size"]
    base = {r["env"]: r["mse"] for r in rows if r["policy"] == "완전 무작위"}
    fig, a = plt.subplots(figsize=(6.5, 6.6)); y = 0; ticks = []
    for g, k, lv in groups:
        for v, lab in lv:
            xs = [100 * (np.exp(np.nanmean([np.log(r["mse"] / base[r["env"]]) for r in rows if r["policy"] == p and r[k] == v])) - 1) for p in names]
            a.plot([min(xs), max(xs)], [y, y], color=GRID, lw=2, zorder=1, solid_capstyle="round")
            for p, x in zip(names, xs):
                a.scatter(x, y, s=24, color=PCOL[p], edgecolor="white", lw=.7, zorder=3, label=p if y == 0 else None)
            ticks.append((y, lab)); y -= 1
        a.text(-.17, y + 1 + (len(lv) - 1) / 2, g, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold")
        y -= .7
    a.axvline(0, color=GRAY, lw=.8, ls=(0, (3, 3))); a.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); a.set_ylim(y + .6, .8)
    a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True); a.set_xlabel("완전 무작위 정책 대비 평균 MSE 변화(%)")
    fig.legend(*a.get_legend_handles_labels(), ncol=4, frameon=False, fontsize=7.5, loc="lower center")
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(out / "factors.pdf")


def exposure(out):
    """Which of the two leading policies wins, against the mean exposure per item."""
    rows = {(r["env"], r["policy"]): r for r in table4()}
    E = sorted({e for e, _ in rows})
    x = np.array([2 * rows[e, "노출 균형"]["pairs"] / rows[e, "노출 균형"]["n"] for e in E])
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.9))
    a = ax[0]
    y = np.array([100 * rows[e, "차이 분산"]["mse"] / rows[e, "노출 균형"]["mse"] for e in E]); n = np.array([rows[e, "노출 균형"]["n"] for e in E])
    for m, c in zip((10, 30, 50, 100), ("#9ec5f4", "#5c9fe8", "#257de0", "#0f4a92")):
        a.scatter(x[n == m], y[n == m], s=11, color=c, lw=0, alpha=.85, label=f"item {m}개")
    a.axhline(100, color=GRAY, lw=.8, ls=(0, (3, 3))); a.axvline(40, color=INK, lw=.8)
    a.set_title("차이 분산의 MSE (노출 균형 = 100)"); a.legend(frameon=False, fontsize=7, loc="lower right", handletextpad=.2, borderpad=.1)
    a.text(38, 133, "차이 분산이 유리", ha="right", fontsize=7, color=MUTED); a.text(43, 133, "노출 균형이 유리", fontsize=7, color=MUTED); a.set_ylim(55, 138)
    b = ax[1]; edges = [0, 10, 20, 40, 80, 160, 1e9]; lab = ["<10", "10–20", "20–40", "40–80", "80–160", "≥160"]
    for p in ("연결 강도", "차이 분산", "노출 균형", "지연 A-최적", "즉시 A-최적"):
        ex = np.array([rows[e, p]["excess"] for e in E])
        b.plot(range(6), [ex[(x >= u) & (x < v)].mean() for u, v in zip(edges, edges[1:])], "-o", color=PCOL[p], lw=1.5, ms=4, mec="white", mew=.6, label=p)
    b.set_xticks(range(6), lab); b.set_ylim(-2, 72); b.set_title("평균 초과율(%)"); b.axvline(2.5, color=INK, lw=.8); b.legend(frameon=False, fontsize=7, loc="upper right")
    a.set_xscale("log"); a.set_xticks([3, 10, 40, 160, 640], ["3", "10", "40", "160", "640"]); a.minorticks_off()
    for q in ax:
        q.grid(axis="y", color=GRID, lw=.5); q.set_axisbelow(True); q.set_xlabel("item당 평균 노출 횟수")
    fig.tight_layout(w_pad=1.2); fig.savefig(out / "exposure.pdf")


def known(out):
    """MSE against the number of items a tester knows, relative to the random policy."""
    from experiments import final_policies
    names, _ = final_policies()
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.75), sharey=True)
    for a, tag, t in zip(ax, ("base", "M10", "skewM10"), ("$M=30$", "$M=10$", "$M=10$, 편중도 1")):
        ms = [m for m in (4, 5, 7, 10, 15, 20, 30, 40, 50) if (ROOT / "size" / f"n50_{tag}_{m}.npz").exists()]
        R = [Result("size", f"n50_{tag}_{m}") for m in ms]
        full = [np.nanmean(r.col("full_set")[:, 0] / r.env.K) for r in R]
        keep = [i for i, r in enumerate(R) if r.ok.mean() >= .5]
        for p in ("즉시 A-최적", "지연 A-최적", "연결 강도", "차이 분산", "노출 균형"):
            j = names.index(p)
            y = [100 * r.mean(common=True)[j] / r.mean(common=True)[0] for r in R]
            a.plot([ms[i] for i in keep], [y[i] for i in keep], "-o", color=PCOL[p], lw=1.5, ms=3.6, mec="white", mew=.5, label=p)
        a.axhline(100, color=GRAY, lw=.8, ls=(0, (3, 3))); a.set_xscale("log"); a.set_xticks([5, 10, 20, 50], ["5", "10", "20", "50"]); a.minorticks_off()
        half = next((m for m, f in zip(ms, full) if f < .5), None)
        a.axvspan(3.6, (half or 5) * .93, color="#f1f1f1", zorder=0, lw=0); a.set_xlim(3.6, 56)
        a.set_yscale("log"); a.set_yticks([60, 80, 100, 150, 200, 300], ["60", "80", "100", "150", "200", "300"]); a.minorticks_off()
        a.set_title(t); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True); a.set_xlabel("tester가 아는 item 수(평균)")
    ax[0].set_ylabel("MSE (완전 무작위 = 100)")
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=5, frameon=False, fontsize=7.5, loc="lower center", columnspacing=1.2, handlelength=1.4)
    fig.tight_layout(rect=(0, .07, 1, 1), w_pad=.6); fig.savefig(out / "known.pdf")


def confirm(out):
    rows = json.loads((ROOT / "exp5_contrasts.json").read_text())
    fig, a = plt.subplots(figsize=(6.5, .42 * len(rows) + .5)); n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i; sig = r["holm"] < .05; c = BLUE if sig else GRAY
        pct = lambda x: 100 * x / r["mb"]
        a.plot([pct(r["lo"]), pct(r["hi"])], [y, y], color=c, lw=2, solid_capstyle="round")
        a.scatter(pct(r["mean"]), y, s=30, color=c, edgecolor="white", lw=.8, zorder=3)
        a.scatter(100 * r["explored_ratio"], y, s=22, marker="D", facecolor="none", edgecolor=MUTED, lw=.8, zorder=2)
        a.text(-.015, y + .17, f"{r['a']} − {r['b']}", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7.6, fontweight="bold")
        a.text(-.015, y - .24, r["label"], transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.3, color=MUTED)
        a.text(1.015, y, f"{pct(r['mean']):+.1f}%  " + (f"p={r['holm']:.2g}" if r["holm"] >= .001 else "p<0.001"), transform=a.get_yaxis_transform(), va="center", fontsize=7.2)
    a.axvline(0, color=GRAY, lw=.8, ls=(0, (3, 3))); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_ylim(-.7, n - .3)
    a.set_xlabel("뒤 정책 대비 MSE 차이(%).  0보다 왼쪽이면 앞 정책이 정확하다"); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True)
    fig.subplots_adjust(left=.38, right=.83, top=.99, bottom=.5 / (.42 * n + .5)); fig.savefig(out / "confirm.pdf")


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(exist_ok=True, parents=True)
    for name in sys.argv[2:] or ["connection", "switching", "scale"]:
        globals()[name](out)
