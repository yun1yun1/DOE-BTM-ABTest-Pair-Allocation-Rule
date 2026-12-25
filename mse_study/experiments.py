"""All designs of the study. python experiments.py {0a|0b|1|3|4|5|case|bias} [workers]"""
import json
import sys
from dataclasses import replace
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
SHARES, SIGMAS = (.4, .6), (.5, 1.)
RANDOM = Policy("random", "connected", 0, "random", "batch", 1)
PATHCOL = dict(A=3, v=4, D=5, conn=6, w=7)
LOWER = {"A", "v", "w"}


# ------------------------------------------------------------------ 0a. connectivity in all 48 resources
def _connect(args):
    env, reps = args
    pols = [Policy(s, "never", 0, "random", "batch", 1) for s in ("connect", "exposure", "random")]
    hit = np.zeros((reps, 4), bool)
    at = np.full((reps, 3), np.nan)
    for r in range(reps):
        o = simulate(env, pols, 10, r, mode=1)
        hit[r, :3] = o[:, 0] == 0
        at[r] = np.where(hit[r, :3], o[:, COLS.index("connected_at")], np.nan)
        if hit[r, :3].any():
            hit[r, 3] = True
        else:                                        # Appendix A: necessary conditions with all sets known
            _, sets, _ = world(env, 10, r)
            m = sets.sum(1)
            adj = sets.T.astype(int) @ sets.astype(int)
            hit[r, 3] = np.minimum(env.M, m * (m - 1) // 2).sum() >= env.n - 1 and connected_components(adj)[0] == 1
    unknown = (hit[:, 3] & ~hit[:, :3].any(1)).mean()
    return [env.n, env.K, env.M, env.lower, env.upper, env.gamma, env.share, env.sigma, env.span == 0,
            *hit.mean(0), unknown, *np.nanmean(np.vstack([at, np.full(3, np.nan)]), 0)]


def exp0a(workers, reps=100):
    envs = [replace(BASE, n=n, K=K, M=M, lower=lo, upper=hi, gamma=g, share=s, sigma=sd, span=sp)
            for n, K, M, lo, hi, g, s, sd, sp in product(ITEMS, TESTERS, QUOTAS, (False, True), (False, True), (0., 1.), SHARES, SIGMAS, (log(19), 0.))]
    for e in {replace(e, K=100, M=30, lower=True, upper=True) for e in envs}:
        e.mu
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_connect, [(e, reps) for e in envs], chunksize=8))
    ROOT.mkdir(exist_ok=True)
    np.savetxt(ROOT / "exp0_connect.csv", np.array(rows, float), delimiter=",", comments="", fmt="%.6g",
               header="n,K,M,lower,upper,gamma,share,sigma,free_span,p_connect,p_exposure,p_random,p_possible,p_unknown,t_connect,t_exposure,t_random")


# ------------------------------------------------------------------ 0b. transition thresholds
def _paths(args):
    env, s, reps = args
    return [path(env, s, 1, 20, r) for r in reps]


def exp0b(workers, reps=200):
    out = {}
    for s in ("connect", "exposure", "random"):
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
    th = json.loads((ROOT / "exp0_thresholds.json").read_text())
    rules = json.loads((ROOT / "selected_stage2.json").read_text())
    envs = screen_envs()
    cases = []
    for name in ("L1U1", "skew", "free_span", "M10"):
        env = envs[name]
        pols = [Policy(s, t, x, **g) for g in rules for s in ("connect", "exposure", "random") for t, x in transitions(s, env.K, th)]
        cases.append((name, env, pols + [RANDOM], reps))
    run("exp3", cases, 101, workers)            # same blocks as experiment 1-2


# ------------------------------------------------------------------ 4. all environment variables
RESOURCES = [(n, K, M) for n, K in ((10, 50), (10, 100), (10, 300), (30, 100), (30, 300), (50, 100), (50, 300), (100, 300)) for M in QUOTAS]
FACTORS = ("lower", "upper", "share", "sigma", "gamma", "dist", "span")
LEVELS = dict(lower=(True, False), upper=(True, False), share=(.4, .6), sigma=(.5, 1.), gamma=(0., 1.), dist=("normal", "uniform"), span=(log(19), 0.))


def model_matrix(rows):
    """Intercept, resource cells (n,K) and M, seven two-level factors, all their pairs, and factor x resource slopes."""
    cells = sorted({(r[0], r[1]) for r in rows})
    X = []
    for n, K, M, *z in rows:
        z = np.array(z, float)
        res = [np.log(n / 40) / 1.2, np.log(K / 150) / .9, (M - 20) / 10]
        x = [float((n, K) == c) for c in cells] + [res[2], res[2] ** 2 - 2 / 3]
        x += list(z) + [z[i] * z[j] for i in range(7) for j in range(i + 1, 7)] + [r * v for r in res for v in z]
        X.append(x)
    return np.array(X)


def expansion_design(extra=5, seed=20261226, sweeps=6):
    """Baseline conditions in every resource cell plus `extra` runs chosen to maximise log det X'X."""
    rng = np.random.default_rng(seed)
    grid = np.array(list(product((-1, 1), repeat=7)))
    grid = grid[(grid != -1).any(1)]                 # -1 everywhere is the baseline condition
    best = None
    for start in range(4):
        pick = np.array([rng.choice(len(grid), extra, replace=False) for _ in RESOURCES])
        rows = lambda p: [(*r, *[-1] * 7) for r in RESOURCES] + [(*r, *grid[j]) for r, q in zip(RESOURCES, p) for j in q]
        X = model_matrix(rows(pick))
        P = np.linalg.inv(X.T @ X + 1e-6 * np.eye(X.shape[1]))
        for _ in range(sweeps):
            changed = 0
            for a, r in enumerate(RESOURCES):
                cand = model_matrix([(*r, *g) for g in grid] + [(*q, *[-1] * 7) for q in RESOURCES])[:len(grid)]
                for b in range(extra):
                    x = cand[pick[a, b]]
                    d_x, d_c, d_xc = x @ P @ x, np.einsum("ij,jk,ik->i", cand, P, cand), cand @ P @ x
                    gain = (1 + d_c) * (1 - d_x) + d_xc ** 2      # det ratio after replacing x by each candidate
                    gain[pick[a]] = 0
                    j = int(gain.argmax())
                    if gain[j] > 1 + 1e-9:
                        for v, sg in ((cand[j], 1), (x, -1)):
                            u = P @ v
                            P -= sg * np.outer(u, u) / (1 + sg * v @ u)
                        pick[a, b] = j
                        changed += 1
            if not changed:
                break
        X = model_matrix(rows(pick))
        ld = np.linalg.slogdet(X.T @ X)[1]
        if best is None or ld > best[0]:
            best = ld, rows(pick)
    return best[1]


def expansion_cases():
    out = {}
    count = {}
    for n, K, M, *z in expansion_design():
        env = Env(n, K, M, **{f: LEVELS[f][int(v > 0)] for f, v in zip(FACTORS, z)})
        if all(v < 0 for v in z):
            name = f"n{n}_K{K}_M{M}_base"
        else:
            count[n, K, M] = count.get((n, K, M), 0) + 1
            name = f"n{n}_K{K}_M{M}_{count[n, K, M]}"
        out[name] = env
    return out


def final_policies():
    """Name -> policy for the current environment; tester shares become head counts."""
    spec = json.loads((ROOT / "selected_final.json").read_text())
    def build(env):
        return [Policy(**{k: (ceil(v * env.K) if k == "theta" and p["trigger"] == "testers" else v) for k, v in p.items() if k != "name"}) for p in spec]
    return [p["name"] for p in spec], build


def exp4(workers, reps=100):
    _, build = final_policies()
    cases = [(name, env, build(env), reps if env.n < 100 else reps // 2) for name, env in expansion_cases().items()]
    run("exp4", cases, 404, workers, chunk=5)


# ------------------------------------------------------------------ 5. fresh random numbers, contrasts fixed in advance
def exp5(workers, reps=300):
    plan = json.loads((ROOT / "confirm_plan.json").read_text())
    _, build = final_policies()
    names, _ = final_policies()
    cases = []
    allc = expansion_cases()
    for item in plan:
        env = allc[item["env"]]
        pols = dict(zip(names, build(env)))
        cases.append((item["env"], env, [pols[p] for p in item["policies"]], reps))
    run("exp5", cases, 505, workers)


# ------------------------------------------------------------------ recommendation counts (Option 2)
def expcase(workers, reps=300):
    """Counts file: one integer per line, recommendations out of 100 respondents. Not distributed."""
    counts = tuple(int(x) for x in (Path(__file__).resolve().parent / "private" / "counts.txt").read_text().split())
    names, build = final_policies()
    cases = []
    for M in (20, 25, 30, 35):
        env = Env(len(counts), 100, M, dist="recommend", counts=counts)
        cases.append((f"M{M}", env, [Policy(), Policy(trigger="exp", theta=10)] + build(env), reps))
    run("case", cases, 606, workers)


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
