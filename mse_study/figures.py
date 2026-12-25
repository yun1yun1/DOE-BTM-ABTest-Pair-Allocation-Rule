"""Figures of the report. python figures.py OUTDIR [name ...]"""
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
RULE = dict(A="A", D="D", v="차이 분산", w="승률 가중치", conn="연결 강도", exp="노출 횟수", random="무작위")
RCOL = dict(conn=BLUE, A=ORANGE, v=AQUA, w=RED, D=VIOLET, exp=YELLOW, random="#444444")


def connection(out):
    z = np.genfromtxt(ROOT / "exp0_connect.csv", delimiter=",", names=True)
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.35), sharey=True)
    for a, g, t in zip(ax, (0, 1), ("편중도 0", "편중도 1")):
        for n, c in zip((10, 30, 50, 100), ("#9ec5f4", "#5c9fe8", "#257de0", "#0f4a92")):
            y = [100 * z[(z["n"] == n) & (z["K"] == K) & (z["gamma"] == g)]["p_connect"].mean() for K in (10, 50, 100, 300)]
            a.plot(range(4), y, "-o", color=c, lw=1.6, ms=4, mec="white", mew=.6, label=f"item {n}개")
        a.axhline(90, color=GRAY, lw=.7, ls=(0, (3, 3)))
        a.set_xticks(range(4), ["10명", "50명", "100명", "300명"]); a.set_title(t); a.set_ylim(0, 104); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
        a.set_xlabel("tester 수")
    ax[0].set_ylabel("모든 item이 연결된 조사(%)")
    ax[1].legend(frameon=False, fontsize=7.5, loc="lower right"); ax[1].text(-.1, 91.5, "90%", fontsize=7, color=MUTED)
    fig.tight_layout(); fig.savefig(out / "connection.pdf")


def index(res):
    return {(p.stage1, p.trigger, p.rule, p.scope, p.batch): i for i, p in enumerate(res.policies)}


def switching(out):
    envs = [("L1U1", "기준 환경"), ("M10", "질문 수 $M=10$"), ("skew", "편중도 1"), ("n30M20", "item 30개, $M=20$")]
    fig, ax = plt.subplots(1, 4, figsize=(6.9, 2.75), sharey=True)
    for a, (e, t) in zip(ax, envs):
        r = Result("exp1", e); ix = index(r); m = r.mean(); base = m[len(r.policies) - 2]
        for q in ("w", "D", "A", "random", "exp", "v", "conn"):
            y = [100 * (m[ix["connect", tr, q, "all" if q in "AD" else "batch", 1]] / base) for tr in ("connected", "exp", "testers")]
            a.plot(range(3), y, "-o", color=RCOL[q], lw=1.6, ms=3.8, mec="white", mew=.6, label=RULE[q], zorder=3 if q in ("conn", "v") else 2)
        a.set_yscale("log"); a.set_yticks([80, 100, 150, 200, 300, 500], ["80", "100", "150", "200", "300", "500"]); a.minorticks_off(); a.set_ylim(80, 620)
        a.axhline(100, color=GRAY, lw=.7, ls=(0, (3, 3))); a.set_xticks(range(3), ["연결\n직후", "최소\n20회", "절반\n완료"]); a.set_xlim(-.25, 2.25)
        a.set_title(t); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
    ax[0].set_ylabel("MSE (무작위 정책 = 100)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, frameon=False, fontsize=7.5, loc="lower center", columnspacing=1.2, handlelength=1.4)
    fig.tight_layout(rect=(0, .07, 1, 1), w_pad=.6); fig.savefig(out / "switching.pdf")


def scale(out):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5))
    order = ("random", "exp", "conn", "v", "A", "D", "w")
    for a, (e, t) in zip(ax, (("L1U1", "기준 환경 ($M=30$)"), ("M10", "질문 수 $M=10$"))):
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


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(exist_ok=True, parents=True)
    for name in sys.argv[2:] or ["connection", "switching", "scale"]:
        globals()[name](out)
