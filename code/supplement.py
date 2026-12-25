"""Report tables from the saved surveys. Exact sign-flip tests use all blocks."""
import csv
import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import lcm, prod, sqrt
from pathlib import Path

import numpy as np
from inference import paired_exact

ROOT = Path(__file__).resolve().parents[1]


def read(name, folder="data"):
    with (ROOT / folder / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (ROOT / "results" / (name + ".csv")).open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def average(values):
    seq = list(values)
    return sum(seq, Q(0)) / len(seq)


def holm(rows):
    last = Q(0)
    for i, row in enumerate(sorted(rows, key=lambda x: Q(x["p_fraction"]))):
        last = max(last, min(Q(1), (len(rows) - i) * Q(row["p_fraction"])))
        row.update(holm_fraction=str(last), holm=float(last))
    return rows


def contrast(term, values):
    seq = list(values)
    m = average(seq)
    n = len(seq)
    scale = lcm(*(v.denominator for v in seq))
    p = paired_exact([int(x * scale) for x in seq])
    se = sqrt(sum((x - m)**2 for x in seq) / (n * (n - 1)))
    return dict(term=term, n=n, mean_fraction=str(m), estimate=float(m),
                mcse=se, t=float(m)/se if se else "", p_fraction=str(p), p=float(p))


def factorial():
    blocks = {}
    for z in read("factor"):
        if z["status"] != "ok" or z["C"] == "2":
            continue
        key = tuple(int(z[k]) for k in "SLUC") + ((int(z["b"])-1)//4,)
        blocks.setdefault(z["block"], {})[key] = Q(z["mae"])
    assert all(len(row) == 32 for row in blocks.values())
    rows = []
    for order in (1, 2):
        for cols in combinations(range(5), order):
            name = "".join("SLUCB"[i] for i in cols)
            signs = {k: prod(2*k[i]-1 for i in cols) for k in product((0,1), repeat=5)}
            values = [sum(y * signs[k] for k, y in row.items()) / 2**(5-order)
                      for row in blocks.values()]
            rows.append(contrast(name, values))
    known = {z["term"]: z for z in read("factor_exact", "results")}
    for r in rows:
        if r["term"] in known:
            for attr in ("p_fraction", "mean_fraction"):
                assert r[attr] == known[r["term"]][attr]
    save("factor_family15", holm(rows))
    means = {}
    for pair in product((0, 1), repeat=2):
        means[pair] = [average(y for key, y in row.items() if key[1:3] == pair)
                       for row in blocks.values()]
    save("factor_limits", [dict(L=l, U=u, n=len(v), exact=str(average(v)), mae=float(average(v)))
                           for (l,u), v in means.items()])
    delta = contrast("both - neither", (a-b for a,b in zip(means[1,1], means[0,0])))
    lu = average(means[1,1]) - average(means[1,0]) - average(means[0,1]) + average(means[0,0])
    assert lu == Q(known["LU"]["mean_fraction"])
    save("limits_contrast", [delta])


def surface():
    blocks = {}
    for z in read("surface"):
        if z["status"] == "ok":
            x, y = Q(int(z["b"])-3, 2), Q(int(z["h"])-10, 5)
            blocks.setdefault(z["block"], {})[x, y] = Q(z["mae"])
    grid = set(product((-1,0,1), repeat=2))
    assert all(set(row) == grid for row in blocks.values())
    # Dual basis for the balanced 3 by 3 grid. Each row gives one block's OLS fit.
    def fit(row):
        return [sum(v * w(x,z) for (x,z), v in row.items()) for w in (
            lambda x,z: (5-3*x*x-3*z*z)/9, lambda x,z: x/6, lambda x,z: z/6,
            lambda x,z: x*z/4, lambda x,z: (3*x*x-2)/6, lambda x,z: (3*z*z-2)/6)]
    fits = [fit(row) for row in blocks.values()]
    means = list(map(average, zip(*fits)))
    coeff = read("surface_coef","results")
    assert means == [Q(z["exact"]) for z in coeff]
    rows = [contrast(z["term"], (v[i] for v in fits)) for i,z in enumerate(coeff) if i]
    save("surface_tests", holm(rows))
    def predict(v, b, h):
        x,z = Q(b-3,2), Q(h-10,5)
        return sum(u*t for u,t in zip(v, (1,x,z,x*z,x*x,z*z)))
    pred = {(b,h): predict(means,b,h) for b,h in product(range(1,6),range(5,16))}
    assert pred == {(int(z["b"]),int(z["h"])):Q(z["fraction"])
                    for z in read("surface_grid","results")}
    lo, hi = min(pred, key=pred.get), max(pred, key=pred.get)
    assert list(lo) == json.loads((ROOT/"results/chosen.json").read_text())
    limits = []
    for label, pair in (("minimum",lo),("maximum",hi)):
        y = [predict(v, *pair) for v in fits]
        m = average(y)
        se = sqrt(sum((v-m)**2 for v in y)/(len(y)*(len(y)-1)))
        limits.append(dict(which=label, b=pair[0], h=pair[1], fraction=str(m),
                           prediction=float(m), pointwise_mcse=se, range_exact=str(pred[hi]-pred[lo])))
    save("surface_range", limits)


def operating_conditions():
    # Eligibility differs with gamma. Report both the conditional and common-block estimands.
    valid = {}
    for z in read("switch"):
        if z["status"] == "ok":
            valid.setdefault((Q(z["gamma"]),int(z["h"])), {})[int(z["block"])] = Q(z["mae"])
    same = set.intersection(*(set(x) for x in valid.values()))
    rows = []
    for g in sorted({g for g,h in valid}):
        matched = set.intersection(*(set(v) for (k,h),v in valid.items() if k == g))
        for h in (0,5,10,15):
            vals = valid[g,h]
            for scope, ids in (("within_gamma",matched),("all_gamma",same)):
                m = average(vals[i] for i in sorted(ids))
                rows.append(dict(gamma=float(g), h=h, scope=scope, n=len(ids),
                                 mean_fraction=str(m), mae=float(m)))
    save("switch_matched", rows)
    data = read("budget")
    stats, groups = [], {}
    for people, c in product((100,150,300),(0,1,2)):
        v = [z for z in data if int(z["C"])==c and int(z["people"])==people]
        assert len(v)==256 and all(z["status"]=="ok" for z in v)
        groups[people,c] = {int(z["block"]): Q(z["mae"]) for z in v}
        b, e = (np.array([json.loads(z[k]) for z in v]) for k in ("beta","estimate"))
        stats.append(dict(people=people, M=600//people, rule=("A","D","random")[c],
                          connect=float(average(int(z["connect"]) for z in v)),
                          mae=float(average(groups[people,c].values())), mse=np.mean((e-b)**2),
                          pooled_beta_sd=b.std(), pooled_estimate_sd=e.std()))
    save("budget_dispersion", stats)
    effects = []
    for c in (0,1):
        diff = [groups[300,c][i]-groups[100,c][i]-groups[300,2][i]+groups[100,2][i]
                for i in range(256)]
        effects.append(contrast(("A","D")[c]+" change - random change", diff))
    save("budget_interactions",holm(effects))
    data = read("original")
    hit = {(int(z["block"]),int(z["C"])): Q(z["overlap"]) for z in data}
    tests = [contrast(f"{c}-{k}", (hit[r,c]-hit[r,k] for r in range(256)))
             for c,k in ((0,2),(1,2),(0,1))]
    save("original_top10", holm(tests))
    verify = read("verify")
    paired = {(int(z["block"]),int(z["b"]),int(z["h"])): Q(z["mae"]) for z in verify}
    timing = [contrast(f"5-1 at h={h}", (paired[r,5,h]-paired[r,1,h] for r in range(256)))
              for h in (0,5)]
    save("verify_batch", holm(timing))


def main():
    factorial()
    surface()
    operating_conditions()
    # These secondary families do not replace the primary tests in inference.py.
    for name, n in [("budget",6),("equal",6),("switch",9),("verify",4)]:
        rows = read(name+"_exact", "results")
        assert len(rows) == n
        save(name+"_family", holm(rows))


if __name__ == "__main__":
    main()
