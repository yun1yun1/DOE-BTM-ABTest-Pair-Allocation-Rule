"""Appendix B. Optional metrics and ordering, isolated from main experiments."""
from itertools import combinations

import numpy as np
from scipy.stats import rankdata


def ranks(truth, estimate, K):
    if len(truth) != len(estimate) or not 1 <= K <= len(truth):
        raise ValueError("Invalid K or item count")
    a, b = -np.asarray(truth), -np.asarray(estimate)
    diff = rankdata(b, method="average") - rankdata(a, method="average")
    top, inferred = (np.argsort(v, kind="stable")[:K] for v in (a, b))
    return dict(mae=float(abs(diff).mean()), rmse=float(np.sqrt(np.mean(diff**2))),
                overlap=len(set(top) & set(inferred))/K, top_mae=float(abs(diff[top]).mean()))


def cost(pairs):
    return tuple(sum(bool(set(x) & set(y)) for x, y in zip(pairs, pairs[lag:]))
                 for lag in (1, 2, 3))


def order(prefix, batch, seed):
    """Twelve starts, up to four best-improvement swaps of the suffix."""
    rng = np.random.default_rng(seed)
    prefix, batch = tuple(prefix), tuple(batch)
    if len(set(prefix + batch)) != len(prefix + batch):
        raise ValueError("Duplicate pair")
    starts = []
    for _ in range(12):
        S = list(batch)
        rng.shuffle(S)
        for _ in range(4):
            best = tuple(S)
            optimum = cost(prefix + best)
            for i, j in combinations(range(len(S)), 2):
                S[i], S[j] = S[j], S[i]
                value = cost(prefix + tuple(S))
                if value < optimum:
                    best, optimum = tuple(S), value
                S[i], S[j] = S[j], S[i]
            if tuple(S) == best:
                break
            S = list(best)
        starts.append(prefix + tuple(S))
    result = min(starts, key=cost)
    if result[:len(prefix)] != prefix or sorted(result) != sorted(prefix + batch):
        raise ArithmeticError("Ordering changed assigned pairs")
    return result
