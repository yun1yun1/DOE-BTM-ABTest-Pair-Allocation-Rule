"""Experiment T: exact expected MSE of the optimum and of every Stage 2 rule (T1, T2)."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from math import log
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import finite_risk  # noqa: E402

SPANS = (1., 2., log(19), 4.)


def solve(args):
    kind, span, strict, batch = args
    rows = finite_risk.experiment(spacing=span / 2) if kind == "T1" else finite_risk.experiment(strict=strict, batch=batch, span=span)
    return [dict(r, span=span) for r in rows]


if __name__ == "__main__":
    jobs = [("T1", s, False, 1) for s in (1., log(19), 4.)]
    jobs += [("T2", s, strict, b) for s in SPANS for strict in (False, True) for b in (1, 2)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        rows = sum(pool.map(solve, jobs), [])
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / "results" / "expT.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
