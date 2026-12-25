"""§6.2. Separate simulator randomness and online decisions at the batch boundary."""
from collections import Counter
from dataclasses import dataclass
from math import log
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from .constraints import AllocationError, Tester, offline
from .model import FitError, Info, connected, firth
from .policy import FIT_TRIGGERS, Limits, Policy, decide


class GenerationError(ValueError):
    pass


@dataclass(frozen=True)
class Environment:
    n: int = 50
    testers: int = 100
    M: int = 30
    floor: bool = True
    ceil: bool = True
    mu: float = -1.5
    sigma: float = .5
    gamma: float = 0.
    distribution: str = "normal"
    span: float | None = log(19)
    recommendations: tuple | None = None

    def __post_init__(self):
        if min(self.n - 1, self.testers, self.M) < 1 or self.sigma < 0:
            raise ValueError("Invalid resources or log-normal spread")
        if self.distribution not in {"normal", "uniform", "recommendations"}:
            raise ValueError("Unknown truth generator")
        if self.span is not None and (not np.isfinite(self.span) or self.span <= 0):
            raise ValueError("A fixed span must be positive")
        if not np.isfinite([self.sigma, self.mu, self.gamma]).all():
            raise ValueError("Nonfinite inclusion parameter")
        if self.distribution == "recommendations":
            counts = np.asarray(self.recommendations)
            if (self.n != 50 or counts.shape != (50,) or not np.issubdtype(counts.dtype, np.integer)
                    or np.any((counts < 0) | (counts > 100))):
                raise ValueError("Provide 50 integer recommendation counts from 0 to 100")


def rec_logits(counts, errors):
    noisy = np.asarray(counts) + np.asarray(errors)
    p = noisy / 100.
    p = np.where((p > 0) & (p < 1), p, (noisy + 1) / 102.)
    if not np.all((p > 0) & (p < 1)):
        raise GenerationError("Recommendation probability still outside (0,1)")
    return logit(p)


def rescale(u, span):
    u = np.asarray(u, dtype=float)
    if not np.all(np.isfinite(u)):
        raise GenerationError("Non-finite truth")
    if span is None:
        return u - u.mean()
    if np.ptp(u) == 0:
        raise GenerationError("Cannot rescale a constant sample")
    return span * (u - u.mean()) / np.ptp(u)


def truth(env, rng):
    if env.distribution == "recommendations":
        u = rec_logits(env.recommendations, rng.normal(0, .2, env.n))
    elif env.distribution == "normal":
        u = rng.standard_normal(env.n)
    else:
        u = rng.uniform(-1., 1., env.n)
    return rescale(u, env.span)


def inclusion(log_T, beta, gamma):
    with np.errstate(over="ignore", under="ignore"):
        return -np.expm1(-np.exp(np.asarray(log_T)[..., None] + gamma * beta))


def calibrate_mu(env, target, draws=512, seed=1215):
    """Match E|E_k| using fixed pilot draws of beta and a standard normal."""
    if not 0 < target < env.n or draws < 1:
        raise ValueError("Mean set size must lie strictly between 0 and n")
    rng = np.random.default_rng(seed)
    beta = np.array([truth(env, rng) for _ in range(draws)])
    noise = env.sigma * rng.standard_normal(draws)
    return float(brentq(lambda mu: inclusion(mu + noise, beta, env.gamma)
                        .sum(axis=1).mean() - target, -100., 100.))


@dataclass(frozen=True)
class World:
    beta: np.ndarray
    sets: tuple
    uniforms: np.ndarray
    tie_seeds: np.ndarray

    def respond(self, k, B):
        return tuple(int(self.uniforms[k, i, j] < expit(self.beta[i] - self.beta[j]))
                     for i, j in B)


def generate(env, seed, r, phase=1):
    streams = np.random.SeedSequence([seed, phase, r]).spawn(5)
    beta_rng, T_rng, E_rng, X_rng, tie_rng = map(np.random.default_rng, streams)
    beta = truth(env, beta_rng)
    log_T = env.mu + env.sigma * T_rng.standard_normal(env.testers)
    Q = inclusion(log_T, beta, env.gamma)
    sets = tuple(tuple(map(int, np.flatnonzero(row))) for row in E_rng.random(Q.shape) < Q)
    # Only the upper triangle is ever queried. Keeping a rectangular stream
    # makes X[k,i,j] invariant to the policy, quota and eligibility set.
    u = X_rng.random((env.testers, env.n, env.n))
    seeds = tie_rng.integers(2**63-1, size=(env.testers, max(env.M, 1)))
    return World(beta, sets, u, seeds)


def record(W, B, responses):
    if len(B) != len(responses):
        raise ValueError("Incomplete batch")
    for (i, j), win in zip(B, responses):
        W[i, j] += win
        W[j, i] += 1 - win


def is_forced(t, H, selected):
    """A pair is forced if no other feasible pair can be added to H."""
    return not any(e != selected and t.can_finish(H + (e,)) for e in t.available(H))


def run(env: Environment, world: World, policy: Policy, limits=Limits(), trace=False):
    """One complete online survey. Counters refer to observed comparisons."""
    started = perf_counter()
    W = np.zeros((env.n, env.n), dtype=np.int64)
    row = dict(name=policy.name, status="ok", error=None, t=0, finished=0,
               connected_at=None, switched_at=None, switched_after_testers=None,
               stage2_pairs=0, fits=0, fit_retries=0, milp_retries=0, fit_seconds=0.,
               forced=0, exact=0, exchanges=0, proposals=0, mse=None, rmse=None,
               estimate=None, events=[], batches=[])
    previous_w = estimate = info = None
    pilot = policy.trigger == "never"
    fit_stage2 = policy.rule not in {"exp", "random"}
    fit_transition = policy.trigger in FIT_TRIGGERS or pilot
    stage2 = False
    t = None

    def fit():
        tic = perf_counter()
        row["fits"] += 1
        try:
            # Keep numerical noise below the tie threshold in T1/T2-sized cases.
            tol = min(limits.fit_tol, 1e-12) if env.n <= 4 else limits.fit_tol
            return firth(W, start=estimate, tol=tol, diagnostics=row)
        finally:
            row["fit_seconds"] += perf_counter() - tic

    def check(after_batch, last):
        nonlocal stage2, estimate, previous_w, info
        if last:
            row["finished"] += 1
        N = W + W.T
        if row["connected_at"] is None:
            if not after_batch or not connected(N):
                return
            row["connected_at"] = row["t"]
        metrics = dict(testers=row["finished"], exp=int(N.sum(axis=1).min()))
        if after_batch and ((not stage2 and fit_transition) or (stage2 and fit_stage2)):
            estimate = fit()
            info = Info.build(N, estimate)
            if not stage2:
                metrics.update(info.metrics(previous_w))
            previous_w = info.w
        if pilot or trace:
            row["events"].append(dict(t=row["t"], end=last, **metrics))
        if not stage2 and (after_batch or policy.trigger == "testers") and policy.ready(True, metrics):
            stage2 = True
            row["switched_at"] = row["t"]
            row["switched_after_testers"] = row["finished"]
            if fit_stage2 and not fit_transition:
                estimate = fit()
                info = Info.build(N, estimate)

    try:
        for k, items in enumerate(world.sets):
            t = Tester.make(items, env.M, env.floor, env.ceil, limits.milp_seconds)
            H = ()
            if t.q == 0:
                check(False, True)
            while len(H) < t.q:
                seed = int(world.tie_seeds[k, len(H)])
                action = decide(t, H, W + W.T, info, stage2, policy, limits, seed)
                B = action.batch
                if not B or not t.can_finish(H + B):
                    raise AllocationError("Unextendable batch")
                for search in action.searches:
                    row["exact" if search["method"] == "exact" else "exchanges"] += 1
                    row["proposals"] += search.get("attempts", 0)
                answers = world.respond(k, B)
                if trace:
                    row["batches"].append(dict(k=k, t=row["t"], stage=2 if stage2 else 1,
                                               pairs=B, responses=answers, plan=action.plan,
                                               searches=action.searches, tie_seed=seed))
                for e in B:
                    row["forced"] += int(is_forced(t, H, e))
                    H += (e,)
                record(W, B, answers)
                row["t"] += len(B)
                if stage2:
                    row["stage2_pairs"] += len(B)
                check(True, len(H) == t.q)
            if not t.valid(H):
                raise AllocationError("Final exposure or quota violation")
            row["milp_retries"] += t.retries
            t = None
        if row["connected_at"] is None:
            row["status"] = "disconnected"
        else:
            final = fit()
            row["estimate"] = final.tolist()
            row["mse"] = float(np.mean((final - world.beta)**2))
            row["rmse"] = float(np.sqrt(row["mse"]))
    except AllocationError as exc:
        row.update(status="allocation", error=str(exc))
    except (FitError, np.linalg.LinAlgError, FloatingPointError) as exc:
        row.update(status="numeric", error=str(exc))
    if t is not None:
        row["milp_retries"] += t.retries
    row["elapsed"] = perf_counter() - started
    row["exposures"] = (W + W.T).sum(axis=1).tolist()
    row["mean_exposure"] = 2 * row["t"] / env.n
    row["forced_fraction"] = row["forced"] / row["t"] if row["t"] else None
    row["delay"] = (None if row["switched_at"] is None else
                    row["switched_at"] - row["connected_at"])
    row["transition"] = ("switched" if stage2 else "unconnected"
                         if row["connected_at"] is None else "waiting")
    if trace:
        row["W"] = W.tolist()
    return row


def audit(env, world, rows, limits):
    """Post-survey data only. A completed connected allocation is a witness."""
    testers = [Tester.make(E, env.M, env.floor, env.ceil) for E in world.sets]
    opportunities = np.zeros(env.n, dtype=int)
    cap = np.zeros_like(opportunities)
    for t in testers:
        if t.q:
            opportunities[list(t.items)] += 1
            cap[list(t.items)] += t.upper
    possible = ("feasible" if any(row["status"] == "ok" for row in rows)
                else offline(env.n, testers, limits.offline_seconds))
    return dict(offline=possible, opportunities=opportunities.tolist(),
                exposure_cap=cap.tolist(), min_cap=int(min(cap)),
                size_histogram=dict(Counter(map(len, world.sets))),
                mean_size=float(np.mean(list(map(len, world.sets)))),
                target=sum(t.q for t in testers),
                same_lower=sum(2*t.q < len(t.items) or not t.q for t in testers),
                same_upper=sum(not t.q or (2*t.q + len(t.items)-1)//len(t.items)
                               == min(t.q, len(t.items)-1) for t in testers),
                all_pairs=sum(t.q == len(t.edges) and t.q > 0 for t in testers))


def replicate(env, policies, seed, r, phase=1, limits=Limits(), trace=False):
    tic = perf_counter()
    try:
        world = generate(env, seed, r, phase)
    except GenerationError as exc:
        return dict(r=r, rows=[dict(name=p.name, status="generation", mse=None, rmse=None,
                                    error=str(exc), elapsed=perf_counter()-tic) for p in policies])
    rows = [run(env, world, p, limits, trace) for p in policies]
    result = dict(r=r, truth=world.beta.tolist(), rows=rows,
                  audit=audit(env, world, rows, limits))
    if trace:
        result["sets"] = world.sets
    return result
