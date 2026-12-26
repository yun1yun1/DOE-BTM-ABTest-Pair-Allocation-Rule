"""Experiment 5 (contrasts fixed in confirm_plan.json), bias decomposition, recommendation case."""
import json
import sys
import warnings
from pathlib import Path

from experiments import final_policies
from stats import *

warnings.filterwarnings("ignore")


def confirm():
    """Contrasts fixed in confirm_plan.json, run on fresh random numbers (folder exp5c)."""
    plan = json.loads((ROOT / "confirm_plan.json").read_text())["contrasts"]
    old = {p["env"]: Result("exp4", p["env"]) for p in plan}
    names, _ = final_policies()
    rows = []
    for p in plan:
        r = Result("exp5c", p["env"])
        for a, b in p["pairs"]:
            c = r.contrast(p["policies"].index(a), p["policies"].index(b))
            o = old[p["env"]].contrast(names.index(a), names.index(b))
            mb = np.nanmean(r.col("mse")[:, p["policies"].index(b)])
            rows.append(dict(env=p["env"], label=p["label"], a=a, b=b, **c, ma=np.nanmean(r.col("mse")[:, p["policies"].index(a)]), mb=mb, rel=100 * c["mean"] / mb,
                             explored_ratio=o["mean"] / np.nanmean(old[p["env"]].col("mse")[:, names.index(b)]), fail=1 - r.ok.mean()))
    for r, h in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = h
    return rows


def crossfit(folder):
    """Excess over the best policy without optimism: choose the best policy in one half, evaluate in the other."""
    names, _ = final_policies()
    out = []
    for f in sorted((ROOT / folder).glob("n*.npz")):
        r = Result(folder, f.stem)
        m = r.col("mse")[r.ok[:, 1:].all(1)][:, 1:]
        half = np.arange(len(m)) % 2 == 0
        e = np.zeros(len(names) - 1)
        for h in (half, ~half):
            best = m[h].mean(0).argmin()
            e += 50 * (m[~h].mean(0) / m[~h][:, best].mean() - 1)
        out.append(e)
    return names[1:], np.array(out)


def fresh():
    """Claims fixed in confirm_plan.json, tested with the fresh conditions as units, by mean exposure per item."""
    plan = json.loads((ROOT / "confirm_plan.json").read_text())
    names, _ = final_policies()
    logs, expo = [], []
    for f in sorted((ROOT / "exp5").glob("n*.npz")):
        r = Result("exp5", f.stem)
        common = r.ok[:, 1:].all(1)
        m = np.log(np.nanmean(r.col("mse")[common], 0))
        if (common & r.ok[:, 0]).sum() < max(10, .5 * common.sum()):
            m[0] = np.nan
        logs.append(m)
        expo.append(2 * np.nanmean(r.col("t")[common][:, 1:]) / r.env.n)
    logs, expo = np.array(logs), np.array(expo)
    res = []
    for a, b, side in plan["fresh"]:
        s = expo < plan["threshold"] if side == "below" else expo >= plan["threshold"]
        d = logs[s, names.index(a)] - logs[s, names.index(b)]
        c = paired(d)
        res.append(dict(a=a, b=b, side=side, change=100 * (np.exp(c["mean"]) - 1), lo=100 * (np.exp(c["lo"]) - 1), hi=100 * (np.exp(c["hi"]) - 1), p=c["p"], n=c["n"], wins=int((d[np.isfinite(d)] < 0).sum())))
    for r, h in zip(res, holm([r["p"] for r in res])):
        r["holm"] = h
    return res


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
    if (ROOT / "exp5c").exists():
        rows = confirm()
        (ROOT / "exp5_contrasts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        for r in rows:
            print(f"{r['env']:20s} {r['a']} - {r['b']}: {r['ma']:.4f} vs {r['mb']:.4f} rel {r['rel']:+.1f}% [{100 * r['lo'] / r['mb']:+.1f},{100 * r['hi'] / r['mb']:+.1f}] (explored {100 * r['explored_ratio']:+.1f}%) p {r['p']:.2g} holm {r['holm']:.2g} n {r['n']} fail {r['fail']:.3f}")
    if (ROOT / "exp5").exists():
        res = fresh()
        (ROOT / "exp5_fresh.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        for r in res:
            print(f"{r['side']} {r['a']} - {r['b']}: {r['change']:+.1f}% [{r['lo']:+.1f},{r['hi']:+.1f}] holm {r['holm']:.2g} better in {r['wins']} of {r['n']}")
        for folder in ("exp4", "exp5"):
            names, e = crossfit(folder)
            print(folder, "cross-fitted excess mean / 90% / max:", "; ".join(f"{p} {e[:, k].mean():.1f}/{np.quantile(e[:, k], .9):.1f}/{e[:, k].max():.1f}" for k, p in enumerate(names)))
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
