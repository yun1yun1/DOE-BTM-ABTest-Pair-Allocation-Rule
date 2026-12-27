"""All designs of the study. python experiments.py {0a|0b|1|3|4|size|5|case|bias} [workers]"""
import json
import sys
from dataclasses import asdict, replace
from itertools import product
from math import ceil, log
from pathlib import Path

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse.csgraph import connected_components

from btsim import COLS, Env, Policy, path, simulate, world
from runner import ROOT, run

BASE = Env()
ITEMS, TESTERS, QUOTAS = (10, 30, 50, 100), (10, 50, 100, 300), (10, 20, 30)
RANDOM = Policy("random", "connected", 0, "random", "batch", 1)
PATHCOL = dict(A=3, v=4, D=5, conn=6, w=7)
LOWER = {"A", "v", "w"}


# ------------------------------------------------------------------ 0a. connectivity
SIZES = {10: (5, 10), 30: (5, 10, 20, 30), 50: (5, 10, 20, 40, 50), 100: (5, 10, 20, 40, 100)}      # mean number of known items
SPREADS = (0., .5, 1., 1.5)
LIMITS = (0, 3, 2, 1)                                # none, mean +-2, mean +-1, strict


def base_size(n):
    return 5 if n == 10 else 20


def conditions(n, K, M):
    """Set size, tester spread, skew, distribution, span. With every item known the spread and skew are void."""
    for m, sd, g, d, sp in product(SIZES[n], SPREADS, (0., 1.), ("normal", "uniform"), (log(19), 0.)):
        if m < n or (sd, g) == (.5, 0.):
            yield Env(n, K, M, 1, 1, m / n, sd, g, d, sp)


def _connect(args):
    env, reps = args
    pols = [Policy(s, "never", 0, "random", "batch", 1) for s in ("connect", "count", "join", "random")]
    hit = np.zeros((reps, 5), bool)
    at = np.full((reps, 4), np.nan)
    for r in range(reps):
        o = simulate(env, pols, 10, r, mode=1)
        hit[r, :4] = o[:, 0] == 0
        at[r] = np.where(hit[r, :4], o[:, COLS.index("connected_at")], np.nan)
        if hit[r, :4].any():
            hit[r, 4] = True
        else:                                        # necessary conditions with all sets known
            _, sets, _ = world(env, 10, r)
            m = sets.sum(1)
            adj = sets.T.astype(int) @ sets.astype(int)
            hit[r, 4] = np.minimum(env.M, m * (m - 1) // 2).sum() >= env.n - 1 and connected_components(adj)[0] == 1
    return [env.n, env.K, env.M, env.lower, round(env.share * env.n), env.sigma, env.gamma, env.dist != "normal", env.span == 0,
            *hit.mean(0), *[np.nanmean(x) if np.isfinite(x).any() else np.nan for x in at.T]]


def exp0a(workers, reps=60):
    """Every resource combination and set condition under strict limits, then relaxed limits at the default span."""
    envs = [e for n, K, M in product(ITEMS, TESTERS, QUOTAS) for e in conditions(n, K, M)]
    envs += [replace(e, lower=l, upper=l) for e in envs if e.sigma == .5 and e.dist == "normal" and e.span for l in (0, 2, 3)]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_connect, [(e, reps if e.K < 300 else reps // 4) for e in envs], chunksize=8))
    ROOT.mkdir(exist_ok=True)
    np.savetxt(ROOT / "exp0_connect.csv", np.array(rows, float), delimiter=",", comments="", fmt="%.6g",
               header="n,K,M,limit,size,sigma,gamma,uniform,free_span,p_connect,p_count,p_join,p_random,p_possible,t_connect,t_count,t_join,t_random")


# ------------------------------------------------------------------ 0b. transition thresholds
def _paths(args):
    env, s, reps = args
    return [path(env, s, 1, 20, r) for r in reps]


def exp0b(workers, reps=200):
    out = {}
    for s in ("connect", "count", "join"):
        with ProcessPoolExecutor(workers) as pool:
            base = sum(pool.map(_paths, [(BASE, s, range(a, a + 10)) for a in range(0, reps, 10)]), [])
            skew = sum(pool.map(_paths, [(replace(BASE, gamma=1.), s, range(a, a + 10)) for a in range(0, reps, 10)]), [])
        for name, col in PATHCOL.items():
            sign = 1 if name in LOWER else -1        # smallest signed value reached by the cutoff
            for frac in (.25, .5, .75):
                cut = ceil(frac * BASE.K)
                best = np.array([np.nanmin(sign * p[p[:, 1] <= cut, col]) if (p[:, 1] <= cut).any() else np.inf for p in base])
                theta = sign * np.median(best)
                first = lambda ps: np.array([next((r[0] for r in p if sign * r[col] <= sign * theta + 1e-11), np.nan) for p in ps])
                a, b = first(base), first(skew)
                out.setdefault(s, []).append(dict(trigger=name, fraction=frac, theta=float(theta),
                    rate=float(np.mean(best <= sign * theta + 1e-11)), switched=float(np.isfinite(a).mean()), median_t=float(np.nanmedian(a)),
                    switched_skew=float(np.isfinite(b).mean()), median_t_skew=float(np.nanmedian(b)) if np.isfinite(b).any() else None))
        for lab, ps in (("base", base), ("skew", skew)):
            c = np.array([p[0, 0] if len(p) else np.nan for p in ps])
            k = np.array([p[0, 1] if len(p) else np.nan for p in ps])
            out.setdefault("connected", []).append(dict(stage1=s, env=lab, rate=float(np.isfinite(c).mean()), median_t=float(np.nanmedian(c)), median_testers=float(np.nanmedian(k))))
    (ROOT / "exp0_thresholds.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ 1-2. Stage 2, scope, batch size x switching time
def stage2_grid():
    """The 25 Stage 2 settings of the plan: 7 rules, scope for A and D, three batch sizes."""
    for b in (1, 5, 0):
        for rule in ("A", "D", "v", "w", "conn", "exp", "random"):
            for scope in ("all", "batch") if rule in "AD" and b else ("batch",):
                yield dict(rule=rule, scope=scope, batch=b)


def screen_envs():
    skew = replace(BASE, gamma=1.)
    return {"L0U0": replace(BASE, lower=False, upper=False), "L1U0": replace(BASE, upper=False),
            "L0U1": replace(BASE, lower=False), "L1U1": BASE,
            "loose1": replace(BASE, lower=2, upper=2), "loose2": replace(BASE, lower=3, upper=3), "known10": replace(BASE, share=.2),
            "skew": skew, "free_span": replace(BASE, span=0.), "M10": replace(BASE, M=10), "n30M20": replace(BASE, n=30, M=20)}


def exp1(workers, reps=100):
    cases = []
    for name, env in screen_envs().items():
        pols = [Policy("connect", t, th, **g) for t, th in (("connected", 0), ("exp", 20), ("testers", env.K // 2)) for g in stage2_grid()]
        pols += [RANDOM, Policy("connect", "never", 0, "random", "batch", 1)]
        cases.append((name, env, pols, reps))
    run("exp1", cases, 101, workers)


# ------------------------------------------------------------------ 3. Stage 1 x every switching condition
def transitions(stage1, K, thresholds):
    out = [("connected", 0.)] + [("exp", x) for x in (5, 10, 20)] + [("testers", ceil(x * K)) for x in (.1, .25, .5)]
    return out + [(r["trigger"], r["theta"]) for r in thresholds[stage1]]


def exp3(workers, reps=100):
    """The exposure order on 100 blocks; the two other Stage 1 rules on the first 40 of the same blocks (folder exp3b)."""
    th = json.loads((ROOT / "exp0_thresholds.json").read_text())
    rules = json.loads((ROOT / "selected_stage2.json").read_text())
    envs = screen_envs()
    for folder, stages, k in (("exp3", ("connect",), reps), ("exp3b", ("count", "join"), 40)):
        cases = []
        for name in ("L1U1", "skew", "free_span", "M10"):
            env = envs[name]
            pols = [Policy(s, t, x, **g) for g in rules for s in stages for t, x in transitions(s, env.K, th)]
            cases.append((name, env, pols + ([RANDOM] if folder == "exp3" else []), k))
        run(folder, cases, 101, workers)             # same blocks as experiment 1-2


# ------------------------------------------------------------------ 4. all condition variables
CELLS = [(n, K, M) for n in ITEMS for K in TESTERS for M in QUOTAS]
PER_CELL = 4


def reachable(share=.95, reps=60):
    """Conditions of each resource cell in which the connect-first rule links every item in at least 95% of surveys."""
    z = np.genfromtxt(ROOT / "exp0_connect.csv", delimiter=",", names=True)
    ok = {(int(r["n"]), int(r["K"]), int(r["M"]), int(r["size"]), r["sigma"], r["gamma"], int(r["uniform"]), int(r["free_span"])): r["p_connect"] for r in z if r["limit"] == 1}
    key = lambda e: (e.n, e.K, e.M, round(e.share * e.n), e.sigma, e.gamma, int(e.dist != "normal"), int(e.span == 0))
    return {c: [e for e in conditions(*c) if ok[key(e)] >= share] for c in CELLS}


def features(env):
    """Resource cell, quota, limits (none, +-2, +-1, strict), set size, spread, skew, distribution, span and their interactions."""
    cells = sorted({c[:2] for c in CELLS})
    n, K, M = np.log(env.n / 40) / 1.2, np.log(env.K / 100) / 1.6, (env.M - 20) / 10
    lo, up = [{0: -1., 3: -1 / 3, 2: 1 / 3, 1: 1.}[int(x)] for x in (env.lower, env.upper)]
    size, sd = np.log(env.share * env.n / 18) / 1.4, (env.sigma - .75) / .75
    z = [lo, up, size, sd, 2 * (env.gamma > 0) - 1, 2 * (env.dist != "normal") - 1, 2 * (env.span == 0) - 1]
    x = [float((env.n, env.K) == c) for c in cells] + [M, M * M] + z + [lo * lo, up * up, size * size, sd * sd]
    return np.array(x + [a * b for i, a in enumerate(z) for b in z[i + 1:]] + [r * v for r in (n, K, M) for v in z])


def levels(env):
    """Every level of every condition variable and every pair of levels as an indicator, used to balance the design."""
    m = round(env.share * env.n)
    groups = [[env.lower == x for x in LIMITS], [env.upper == x for x in LIMITS], [m == x and m < env.n for x in (5, 10, 20, 40)] + [m == env.n],
              [env.sigma == x for x in SPREADS], [env.gamma == 0, env.gamma > 0], [env.dist == "normal", env.dist != "normal"], [env.span > 0, env.span == 0],
              [env.n == x for x in ITEMS], [env.K == x for x in TESTERS], [env.M == x for x in QUOTAS]]
    groups = [np.array(g, float) - 1 / len(g) for g in groups]
    return np.concatenate(groups + [np.outer(a, b).ravel() for i, a in enumerate(groups) for b in groups[i + 1:]])


def baseline(n, K, M):
    return Env(n, K, M, share=base_size(n) / n)


def expansion_design(seed=20261227, sweeps=5, exclude=(), per_cell=PER_CELL, with_base=True):
    """Per resource cell: the baseline condition if reachable, then conditions that spread all levels and pairs of
    levels evenly (Bayesian D-optimality with a unit prior on every indicator)."""
    rng = np.random.default_rng(seed)
    pool = reachable()
    cand, fixed = {}, []
    for c, envs in pool.items():
        full = [replace(e, lower=a, upper=b) for e in envs for a in LIMITS for b in LIMITS]
        full = [e for e in full if e != baseline(*c) and e not in exclude]
        if with_base and baseline(*c) in envs:
            fixed.append(baseline(*c))
        idx = rng.permutation(len(full))[:600]        # a random subset of each cell keeps the exchange fast
        cand[c] = [full[i] for i in idx]
    F = {c: np.array([levels(e) for e in v]) for c, v in cand.items() if v}
    base = np.array([levels(e) for e in fixed]) if fixed else np.zeros((0, len(levels(BASE))))
    has = {c: any((e.n, e.K, e.M) == c for e in fixed) for c in F}
    pick = {c: list(rng.choice(len(F[c]), min(len(F[c]), per_cell - has[c]), replace=False)) for c in F}
    X = np.vstack([base] + [F[c][p] for c, p in pick.items()])
    P = np.linalg.inv(X.T @ X + np.eye(X.shape[1]))
    for _ in range(sweeps):
        changed = 0
        for c, p in pick.items():
            for b in range(len(p)):
                x = F[c][p[b]]
                d_x, d_c, d_xc = x @ P @ x, np.einsum("ij,jk,ik->i", F[c], P, F[c]), F[c] @ P @ x
                gain = (1 + d_c) * (1 - d_x) + d_xc ** 2      # det ratio after replacing x by each candidate
                gain[p] = 0
                j = int(gain.argmax())
                if gain[j] > 1 + 1e-6:
                    for v, sg in ((F[c][j], 1), (x, -1)):
                        u = P @ v
                        P -= sg * np.outer(u, u) / (1 + sg * v @ u)
                    p[b] = j
                    changed += 1
        if not changed:
            break
    return fixed + [cand[c][j] for c, p in pick.items() for j in p]


def label(env, k):
    return f"n{env.n}_K{env.K}_M{env.M}_{k}"


def expansion_cases():
    """Read the stored design so that later code changes cannot move it."""
    f = ROOT / "design4.json"
    if not f.exists():
        count, out = {}, {}
        for env in expansion_design():
            c = (env.n, env.K, env.M)
            k = "base" if env == baseline(*c) else count.setdefault(c, 0) + 1
            if k != "base":
                count[c] = k
            out[label(env, k)] = asdict(env)
        f.write_text(json.dumps(out, indent=0))
    return {k: Env(**{**v, "counts": tuple(v["counts"])}) for k, v in json.loads(f.read_text()).items()}


def final_policies():
    """Name -> policy for the current environment; tester shares become head counts."""
    spec = json.loads((ROOT / "selected_final.json").read_text())
    def build(env):
        return [Policy(**{k: (ceil(v * env.K) if k == "theta" and p["trigger"] == "testers" else v) for k, v in p.items() if k != "name"}) for p in spec]
    return [p["name"] for p in spec], build


def budget(env, reps):
    """Fewer repetitions where one survey is expensive."""
    return reps if env.n * env.K <= 9000 else reps // 2 if env.n < 100 else 3 * reps // 10


def exp4(workers, reps=100):
    _, build = final_policies()
    run("exp4", [(name, env, build(env), budget(env, reps)) for name, env in expansion_cases().items()], 414, workers, chunk=5)


# ------------------------------------------------------------------ how many items one tester knows
SETTINGS = {"base": dict(M=30), "M10": dict(M=10), "skewM10": dict(M=10, gamma=1.)}


def size_cases():
    """Mean set size from 4 items to every item with everything else fixed."""
    out = {}
    for tag, kw in SETTINGS.items():
        for m in (4, 5, 7, 10, 15, 20, 30, 40, 50):
            if m < 50 or tag != "skewM10":
                out[f"n50_{tag}_{m}"] = Env(50, 100, share=m / 50, **kw)
    for m in (5, 7, 10, 20, 40, 100):
        out[f"n100_M10_{m}"] = Env(100, 300, share=m / 100, M=10)
    for n in (10, 30):                                # the same number of known items in smaller surveys
        for m in (5, 10, 20):
            if m <= n:
                out[f"n{n}_M10_{m}"] = Env(n, 100, share=m / n, M=10)
    return out


def expsize(workers, reps=150):
    _, build = final_policies()
    run("size", [(name, env, build(env), reps if env.n < 100 else 40) for name, env in size_cases().items()], 808, workers)


# ------------------------------------------------------------------ 5. fresh random numbers, claims fixed in advance
def fresh_cases():
    """Two conditions per resource cell drawn at random from all reachable conditions, none of them used in experiment 4."""
    f = ROOT / "design5.json"
    if not f.exists():
        rng = np.random.default_rng(5051227)
        used = set(expansion_cases().values())
        out = {}
        for c, envs in reachable().items():
            full = [replace(e, lower=a, upper=b) for e in envs for a in LIMITS for b in LIMITS]
            full = [e for e in full if e not in used]
            if full:
                for k, i in enumerate(rng.choice(len(full), 2, replace=False), 1):
                    out[label(full[0], f"new{k}")] = asdict(full[i])
        f.write_text(json.dumps(out, indent=0))
    return {k: Env(**{**v, "counts": tuple(v["counts"])}) for k, v in json.loads(f.read_text()).items()}


def check_plan(names):
    """Stop before hours of simulation if the plan names a policy or a condition that does not exist."""
    plan, known = json.loads((ROOT / "confirm_plan.json").read_text()), expansion_cases()
    used = {q for p in plan["contrasts"] for q in p["policies"]} | {q for a, b, _ in plan["fresh"] for q in (a, b)}
    missing = sorted(used - set(names)) + sorted({p["env"] for p in plan["contrasts"]} - set(known))
    if missing:
        raise SystemExit("confirm_plan.json names unknown policies or conditions: " + ", ".join(missing))


def exp5(workers, reps=100):
    names, build = final_policies()
    check_plan(names)
    run("exp5", [(name, env, build(env), budget(env, reps)) for name, env in fresh_cases().items()], 525, workers, chunk=5)
    plan = json.loads((ROOT / "confirm_plan.json").read_text())
    allc = expansion_cases()
    cases = [(p["env"], allc[p["env"]], [dict(zip(names, build(allc[p["env"]])))[q] for q in p["policies"]], 300) for p in plan["contrasts"]]
    run("exp5c", cases, 525, workers)


# ------------------------------------------------------------------ recommendation counts (Option 2)
def expcase(workers, reps=300):
    """Counts file: one integer per line, recommendations out of 100 respondents. Not distributed."""
    counts = tuple(int(x) for x in (Path(__file__).resolve().parent / "private" / "counts.txt").read_text().split())
    names, build = final_policies()
    cases = []
    for M in (5, 10, 20, 25, 30, 35):
        env = Env(len(counts), 100, M, dist="recommend", counts=counts)
        cases.append((f"M{M}", env, [Policy(), Policy(trigger="exp", theta=10)] + build(env), reps))
    run("case", cases, 606, workers)
    whole = Policy(rule="v", scope="batch", batch=0)  # the variance rule, one tester's questions at once
    run("case_batch", [(n, e, [whole], k) for n, e, _, k in cases if e.M <= 10], 606, workers)


# ------------------------------------------------------------------ variance and bias at one fixed truth
def expbias(workers, reps=400):
    names, build = final_policies()
    for tag, env in (("M30", BASE), ("M10", replace(BASE, M=10))):
        for truth in range(3):
            e = replace(env, truth_rep=truth)
            f = ROOT / "bias" / f"{tag}_{truth}.npz"
            if f.exists():
                continue
            f.parent.mkdir(exist_ok=True)
            with ProcessPoolExecutor(workers) as pool:
                est = np.concatenate(list(pool.map(_estimates, [(e, build(e), range(a, a + 20)) for a in range(0, reps, 20)])))
            np.savez_compressed(f, estimates=est, truth=world(e, 707, 0)[0])


def _estimates(args):
    env, pols, reps = args
    return np.stack([simulate(env, pols, 707, r, estimates=True)[1] for r in reps])


if __name__ == "__main__":
    kind, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    globals()["exp" + kind](workers)
