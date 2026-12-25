"""Replay the 300 x 2 budget arms without changing the survey or the input CSV."""
import argparse
import csv
import ctypes as ct
import json
import os
from multiprocessing import Pool
from pathlib import Path

import large
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N = large.N
RULES = {1: "D", 2: "random", 0: "A"}


def replay(block, rule, reference, E, answers, seeds):
    W = np.zeros((N, N), np.int32)
    info = np.zeros(7, np.int64)
    fit = np.zeros(N + 1)
    pairs = np.zeros((600, 2), np.int32)
    path = np.full((600, N), np.nan)
    survey = large.lib().survey_with_trace
    survey.argtypes = [ct.c_int]*8 + [ct.c_void_p]*8
    survey.restype = ct.c_int
    arrays = (E, answers, seeds, W, info, fit, pairs, path)
    if survey(300, 2, 0, 1, 1, rule, 1, 0, *(v.ctypes.data for v in arrays)):
        raise RuntimeError((block, rule, "survey"))
    conn = int(info[1])
    assert conn == info[2] == int(reference["connect"]) == int(reference["switch"])
    assert W.sum() == info[0] == 600 and info[4] == int(reference["fits"])
    err = float(np.max(np.abs(fit[:N] - json.loads(reference["estimate"]))))
    return pairs, path, conn, err


def one(task):
    block, refs, audit_only = task
    beta, matrices, answers, seeds, _ = large.world("budget", block)
    E = matrices[0]
    stats, counts = [], []
    for c in ([1, 2, 0] if audit_only else [1, 2]):
        ref = refs[c]
        assert np.max(np.abs(beta - json.loads(ref["beta"]))) < 1e-12
        pairs, path, conn, err = replay(block, c, ref, E, answers, seeds)
        stats.append(dict(block=block, rule=RULES[c], connect=conn, max_error=err,
                          differs_gt_1e_minus8=int(err > 1e-8)))
        if audit_only:
            continue
        if c == 1:
            common = pairs[:conn].copy()
            first = path[conn]
            initial = np.argsort(-np.abs(first - first.mean()), kind="stable")[:10]
        else:
            assert np.array_equal(pairs[:conn], common)
        # Omit the entire respondent during whom connection first occurred.
        k = (conn + 1) // 2
        eligible = E[k:]
        asked = pairs[2*k:].reshape(-1, 4)
        chosen = (eligible[:, :, None] == asked[:, None, :]).any(2)
        assert (chosen.sum(1) == 4).all()
        masks = {"fixed": np.isin(eligible, initial)}
        if c == 1:
            current = path[2*k::2]
            assert np.isfinite(current).all()
            scores = np.abs(current - current.mean(1, keepdims=True))
            order = np.argsort(-scores, axis=1, kind="stable").argsort(axis=1)
            masks["updated"] = np.take_along_axis(order, eligible, axis=1) < 10
        for analysis, mask in masks.items():
            for label, group in (("top10", mask), ("other40", ~mask)):
                counts.append(dict(block=block, rule=RULES[c], analysis=analysis, group=label,
                                   eligible=int(group.sum()), selected=int((chosen & group).sum())))
    return stats, counts


def save(name, rows):
    with (ROOT / "results" / (name + ".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main(workers, audit_only):
    ref = {i: {} for i in range(256)}
    with (ROOT / "data/budget.csv").open() as f:
        for z in csv.DictReader(f):
            if z["M"] == "2":
                r, c = int(z["block"]), int(z["C"])
                assert c not in ref[r] and z["status"] == "ok" and z["people"] == "300"
                ref[r][c] = z
    assert all(set(row) == set(RULES) for row in ref.values())
    stats, counts = [], []
    jobs = [(r, row, audit_only) for r, row in ref.items()]
    with Pool(workers) as pool:
        for i, (audit, obs) in enumerate(pool.imap(one, jobs), 1):
            stats.extend(audit)
            counts.extend(obs)
            if i == 1 or i % 16 == 0:
                print("blocks", i, "maximum deviation", max(x["max_error"] for x in stats),
                      flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    for row in stats:
        row["requested_core"] = os.getenv("OPENBLAS_CORETYPE", "auto")
    if audit_only:
        save("replay_diagnostic", stats)
        for rule in RULES.values():
            print(rule, sum(z["differs_gt_1e_minus8"] for z in stats if z["rule"] == rule))
        return
    save("replay_reference", stats)
    if any(x["differs_gt_1e_minus8"] for x in stats):
        raise ValueError("Replay differs from saved scores. Check OpenBLAS before interpreting exposure.")
    assert len(counts) == 256 * 6
    save("exposure_blocks", counts)
    totals, first = {}, {}
    for x in counts:
        key = (x["rule"], x["analysis"], x["group"])
        v = totals.setdefault(key, [0, 0])
        v[0] += x["selected"]
        v[1] += x["eligible"]
        if key[1:] == ("fixed", "top10"):
            first[x["block"], x["rule"]] = (x["selected"], x["eligible"])
    assert all(first[i,"D"][1] == first[i,"random"][1] for i in range(256))
    lower = sum(first[i,"D"][0] < first[i,"random"][0] for i in range(256))
    rows = [dict(rule=c, analysis=a, group=g, selected=s, eligible=t, rate=s/t,
                 blocks_D_lower=lower if (c,a,g) == ("D","fixed","top10") else "")
            for (c,a,g), (s,t) in totals.items()]
    save("exposure_summary", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--audit-only", action="store_true", help="Check all three rules, no exposure output")
    args = p.parse_args()
    main(args.workers, args.audit_only)
