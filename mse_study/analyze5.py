"""Experiment 5 (contrasts fixed in confirm_plan.json), bias decomposition, recommendation case."""
import json
import sys
import warnings
from pathlib import Path

from experiments import final_policies
from stats import *

warnings.filterwarnings("ignore")


def confirm():
    plan = json.loads((ROOT / "confirm_plan.json").read_text())
    old = {n: Result("exp4", n) for n in {p["env"] for p in plan}}
    names, _ = final_policies()
    rows = []
    for p in plan:
        r = Result("exp5", p["env"])
        for a, b in p["contrasts"]:
            c = r.contrast(p["policies"].index(a), p["policies"].index(b))
            o = old[p["env"]].contrast(names.index(a), names.index(b))
            rnd = r.mean()[p["policies"].index("무작위")]
            rows.append(dict(env=p["env"], a=a, b=b, **c, random=rnd, ma=np.nanmean(r.col("mse")[:, p["policies"].index(a)]), mb=np.nanmean(r.col("mse")[:, p["policies"].index(b)]),
                             explored=o["mean"], fail=1 - r.ok.mean(), rel=100 * c["mean"] / rnd, rel_lo=100 * c["lo"] / rnd, rel_hi=100 * c["hi"] / rnd, explored_rel=100 * o["mean"] / old[p["env"]].mean()[0],
                             explored_ratio=o["mean"] / np.nanmean(old[p["env"]].col("mse")[:, names.index(b)])))
    for r, h in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = h
    return rows


def bias():
    names, _ = final_policies()
    out = []
    for tag in ("M30", "M10"):
        acc = []
        for t in range(3):
            z = np.load(ROOT / "bias" / f"{tag}_{t}.npz")
            e, b = z["estimates"], z["truth"]
            e = e[np.isfinite(e).all((1, 2))]
            m = e.mean(0)
            n = len(e)
            var = e.var(0, ddof=1).mean(1)
            acc.append([var, ((m - b) ** 2).mean(1) - var / n, ((e - b) ** 2).mean((0, 2))])
        out.append((tag, np.mean(acc, 0)))
    return names, out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if (ROOT / "exp5").exists():
        rows = confirm()
        (ROOT / "exp5_table.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        for r in rows:
            print(f"{r['env']:20s} {r['a']} - {r['b']}: {r['ma']:.4f} vs {r['mb']:.4f} diff {r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}] rel {r['rel']:+.1f}% (explored {r['explored_rel']:+.1f}%) p {r['p']:.2g} holm {r['holm']:.2g} n {r['n']} fail {r['fail']:.3f}")
    if (ROOT / "bias").exists() and len(list((ROOT / "bias").glob("*.npz"))) == 6:
        names, b = bias()
        for tag, (v, s, m) in b:
            print(tag); [print(f"  {p:10s} var {a:.4f} bias2 {c:.4f} mse {d:.4f} bias share {100 * c / d:.0f}%") for p, a, c, d in zip(names, v, s, m)]
    if (ROOT / "case").exists():
        for M in (20, 25, 30, 35):
            if (ROOT / "case" / f"M{M}.npz").exists():
                r = Result("case", f"M{M}"); lab = ["즉시 A", "최소 10회 A"] + final_policies()[0]
                print("case", M, "fail", (1 - r.ok.mean(0)).round(3), " ".join(f"{l}:{x:.4f}" for l, x in zip(lab, r.mean(common=True))))
                for a, b in ((1, 0), (6, 2), (4, 2), (5, 2), (6, 0)):
                    c = r.contrast(a, b); print("   ", lab[a], "-", lab[b], f"{c['mean']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}]", end="")
                print()
