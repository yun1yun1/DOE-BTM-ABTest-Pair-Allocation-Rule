"""Python interface to engine.cpp: environments, policies and calibrated set sizes."""
import ctypes
import subprocess
from dataclasses import dataclass, replace
from functools import lru_cache
from math import log
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
STAGE1 = ("connect", "exposure", "random", "count", "join")
RULES = ("A", "D", "v", "w", "conn", "exp", "random")
TRIGGERS = ("connected", "exp", "testers", "A", "v", "D", "conn", "w", "never")
DIST = ("normal", "uniform", "recommend")
COLS = ("status mse slope mse_adj mae top10 t connected_at switched_at switched_testers stage2_pairs fits "
        "forced seconds min_exposure unresolved spread exchanges no_pair full_set target x1 x2 x3").split()
OK, DISCONNECTED, ALLOCATION, NUMERIC = range(4)


def library():
    so, src = HERE / "engine.so", HERE / "engine.cpp"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only",
                        "-std=c++17", "-shared", "-fPIC", "-o", str(so), str(src)], check=True)
    lib = ctypes.CDLL(str(so))
    assert lib.out_columns() == len(COLS)
    return lib


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = library()
    return _lib


def ptr(a, kind=ctypes.c_double):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(kind))


@dataclass(frozen=True)
class Env:
    """Set sizes are given as a target mean share of items; mu is solved for."""
    n: int = 50
    K: int = 100
    M: int = 30
    lower: int = True              # 0 none, 1 floor of the mean, 2 floor-1, 3 floor-2
    upper: int = True              # 0 none, 1 ceiling of the mean, 2 ceiling+1, 3 ceiling+2
    share: float = .4
    sigma: float = .5
    gamma: float = 0.
    dist: str = "normal"
    span: float = log(19)          # 0 leaves the drawn values unscaled
    counts: tuple = ()
    truth_rep: int = -1            # >=0 keeps one truth across replicates

    @property
    def mu(self):
        return calibrate(self.n, self.share, self.sigma, self.gamma, self.dist, self.span, self.counts)

    def vector(self):
        return np.array([self.n, self.K, self.M, self.lower, self.upper, self.mu, self.sigma, self.gamma,
                         DIST.index(self.dist), self.span, self.truth_rep], float)


@dataclass(frozen=True)
class Policy:
    stage1: str = "connect"
    trigger: str = "connected"
    theta: float = 0.
    rule: str = "A"
    scope: str = "all"             # "all": every remaining pair of this tester, "batch": this batch only
    batch: int = 1                 # 0: the tester's whole quota at once

    def vector(self):
        return [STAGE1.index(self.stage1), TRIGGERS.index(self.trigger), self.theta,
                RULES.index(self.rule), self.scope == "all", self.batch]

    @property
    def stage2(self):
        b = {0: "일괄"}.get(self.batch, str(self.batch))
        return f"{self.rule}{'·' + ('전체' if self.scope == 'all' else '배치') if self.rule in 'AD' and self.batch else ''}·b{b}"


@lru_cache(None)
def calibrate(n, share, sigma, gamma, dist, span, counts, draws=4000):
    """mu such that the mean eligible set has share*n items (fixed pilot draws)."""
    if share >= 1:
        return 50.                 # every tester knows every item
    rng = np.random.default_rng(20261226)
    if dist == "normal":
        u = rng.standard_normal((draws, n))
    elif dist == "uniform":
        u = rng.uniform(-1, 1, (draws, n))
    else:
        p = (np.array(counts) + rng.normal(0, .2, (draws, n))) / 100
        u = np.log(p / (1 - p))
    u = u - u.mean(1, keepdims=True)
    if span:
        u *= span / np.ptp(u, axis=1, keepdims=True)
    z = sigma * rng.standard_normal((draws, 1))
    return brentq(lambda m: -np.expm1(-np.exp(m + z + gamma * u)).sum(1).mean() - share * n, -50, 50, xtol=1e-10)


def simulate(env, policies, seed, rep, exchange=64, mode=0, estimates=False):
    out = np.empty((len(policies), len(COLS)))
    est = np.full((len(policies), env.n), np.nan) if estimates else None
    pol = np.array([p.vector() for p in policies], float)
    counts = np.array(env.counts, float) if env.counts else None
    bad = lib().simulate(ptr(env.vector()), ptr(counts), ptr(pol), len(policies), ctypes.c_uint64(seed),
                         ctypes.c_uint64(rep), exchange, mode, ptr(out), ptr(est))
    if bad:
        raise ValueError("truth generation failed")
    return (out, est) if estimates else out


def path(env, stage1, batch, seed, rep):
    buf = np.empty((env.K * env.M + env.K + 1, 8))
    counts = np.array(env.counts, float) if env.counts else None
    k = lib().stage1_path(ptr(env.vector()), ptr(counts), STAGE1.index(stage1), batch, ctypes.c_uint64(seed),
                          ctypes.c_uint64(rep), ptr(buf), len(buf))
    return buf[:k].copy()


def world(env, seed, rep, responses=False):
    beta = np.empty(env.n)
    sets = np.zeros((env.K, env.n), np.uint8)
    u = np.zeros((env.K, env.n, env.n)) if responses else None
    counts = np.array(env.counts, float) if env.counts else None
    lib().world(ptr(env.vector()), ptr(counts), ctypes.c_uint64(seed), ctypes.c_uint64(rep), ptr(beta),
                ptr(sets, ctypes.c_uint8), ptr(u))
    return beta, sets.astype(bool), u


def trace(env, policy, seed, rep, exchange=64, mode=0):
    cap = env.K * env.M * 5
    log_ = np.empty(cap, np.int32)
    out = np.empty(len(COLS))
    counts = np.array(env.counts, float) if env.counts else None
    k = lib().trace(ptr(env.vector()), ptr(counts), ptr(np.array(policy.vector(), float)), ctypes.c_uint64(seed),
                    ctypes.c_uint64(rep), exchange, mode, ptr(log_, ctypes.c_int32), cap, ptr(out))
    return log_[:5 * k].reshape(-1, 5), out
