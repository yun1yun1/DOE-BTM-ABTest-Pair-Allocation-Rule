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


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    screen(out); scope(out)
    for f in ("screen", "scope"):
        print((out / f"{f}.tex").read_text(), "\n")
