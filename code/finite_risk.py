"""RQ3: enumerate the T1 and T2 experiments without sampling future responses.

Each node stores joint probability masses averaged over the finite prior.
Summing the child masses for a fixed action already integrates its outcomes.
The optimum minimizes failure first and joint squared error second.
"""
from collections import Counter
from functools import cache
from itertools import combinations, permutations, product
from math import log
from pathlib import Path
import csv
import numpy as np
from scipy.special import expit

from btplan.constraints import Tester
from btplan.model import Info, connected, firth, labels

RULES = ("optimum", "A_batch", "A_full", "D_batch", "D_full",
         "random", "exp", "conn", "w", "v")
EPS = 1e-11
OUTPUT = Path(__file__).resolve().parents[1] / "results"


def outcomes(batch):
    return product(*[(edge, edge[::-1]) for edge in batch])


def maxima(options, score):
    values = [score(x) for x in options]
    peak = max(values)
    return [x for x, y in zip(options, values) if peak - y <= EPS]


@cache
def plans(items, n_questions, strict):
    person = Tester.make(items, n_questions, strict, strict)
    return tuple(p for p in combinations(person.edges, n_questions) if person.valid(p))


@cache
def wins(history, n):
    w = np.zeros((n, n), dtype=int)
    for i, j in history:
        w[i, j] += 1
    return w


@cache
def canonical(history, n):
    # Only relabel interchangeable alternatives at respondent boundaries.
    return min(tuple(sorted((perm[i], perm[j]) for i, j in history))
               for perm in permutations(range(n)))


@cache
def fitted(history, n):
    w = wins(history, n)
    return firth(w, tol=1e-12) if connected(w + w.T) else None


@cache
def design(history, n):
    w = wins(history, n)
    beta = fitted(history, n)
    return None if beta is None else Info.build(w + w.T, beta)


def choices(rule, feasible, batches, counts, info):
    """Distribute probability across all maximizers, including nested ties."""
    k = len(batches[0])
    distribution = Counter()
    if info is not None and rule[0] in ("A", "D"):
        def score(edge_set):
            return info.gain(edge_set, rule[0])

        if rule.endswith("full") and len(feasible[0]) > k:
            best = maxima(feasible, score)
            for plan in best:
                now = maxima(list(combinations(plan, k)), score)
                for candidate in now:
                    distribution[candidate] += 1 / (len(best) * len(now))
        else:
            best = maxima(batches, score)
            distribution.update({b: 1 / len(best) for b in best})
        return distribution

    def extend(chosen, c, current, weight):
        if len(chosen) == k:
            distribution[tuple(sorted(chosen))] += weight
            return
        allowed = sorted({e for b in batches if set(chosen).issubset(b)
                          for e in b if e not in chosen})
        d = c.sum(axis=1)
        if current is None:
            group = labels(c)
            keys = [(group[i] == group[j], d[i] + d[j], c[i, j]) for i, j in allowed]
            top = [e for e, key in zip(allowed, keys) if key == min(keys)]
        elif rule == "random":
            top = allowed
        elif rule == "exp":
            top = maxima(allowed, lambda e: -d[e[0]] - d[e[1]])
        else:
            scores = current.scores(allowed, rule)
            top = [e for e, s in zip(allowed, scores) if s >= max(scores) - EPS]
        for i, j in top:
            updated = c.copy()
            updated[i, j] += 1
            updated[j, i] += 1
            nxt = current.add((i, j)) if current is not None else None
            extend(chosen + ((i, j),), updated, nxt, weight / len(top))

    extend((), counts, info, 1.)
    return distribution


def experiment(spacing=None, strict=False, batch=1, span=log(19)):
    if spacing is None:
        n, q = 4, 2
        a = span / 6
        levels = (-3*a, -a, a, 3*a)
        options = [tuple(range(n)), *combinations(range(n), 3)]
        stages = [options] * 3
    else:
        n, q = 3, 1
        levels = (-spacing, 0., spacing)
        stages = [[(0, 1)], [(1, 2)], [(0, 1, 2)]]
    prior = np.array(list(permutations(levels)))
    probability = expit(prior[:, :, None] - prior[:, None, :])

    def leaf(history):
        mass = np.ones(len(prior)) / len(prior)
        for i, j in history:
            mass *= probability[:, i, j]
        estimate = fitted(history, n)
        if estimate is None:
            return [mass.sum(), mass.sum(), 0., 0.]
        losses = ((prior - estimate) ** 2).mean(axis=1)
        return [mass.sum(), 0., mass @ losses, 0.]

    @cache
    def before(history):
        participant = len(history) // q
        if participant == len(stages):
            return np.tile(leaf(history), (len(RULES), 1))
        return np.mean([decide(history, group, ()) for group in stages[participant]], axis=0)

    @cache
    def decide(history, group, used):
        remaining = [tuple(e for e in plan if e not in used)
                     for plan in plans(group, q, strict) if set(used).issubset(plan)]
        actions = sorted({b for plan in remaining for b in combinations(plan, batch)})
        action_values = {}
        for b in actions:
            total = np.zeros((len(RULES), 4))
            for answer in outcomes(b):
                h = tuple(sorted(history + answer))
                if len(used) + batch == q:
                    total += before(canonical(h, n) if n == 4 else h)
                else:
                    total += decide(h, group, used + b)
            action_values[b] = total

        def risk(b):
            mass, fail, loss, _ = action_values[b][0]
            return fail / mass, loss / mass

        failure = min(risk(b)[0] for b in actions)
        viable = [b for b in actions if risk(b)[0] <= failure + EPS]
        best = maxima(viable, lambda b: -risk(b)[1])
        result = np.zeros((len(RULES), 4))
        winner = min(best, key=lambda b: risk(b)[1])
        result[0] = action_values[winner][0]
        w = wins(history, n)
        info = design(history, n)
        shared = None
        for i, rule in enumerate(RULES[1:], 1):
            if shared is None:
                dist = choices(rule, remaining, actions, w + w.T, info)
                if info is None:
                    shared = dist
            else:
                dist = shared
            assert abs(sum(dist.values()) - 1) < EPS
            for b, fraction in dist.items():
                v = action_values[b][i]
                result[i] += fraction * v
                if b not in best:
                    result[i, 3] += fraction * v[0]
        return result

    values = before(())
    assert np.allclose(values[:, 0], 1., rtol=0, atol=EPS)
    assert np.allclose(values[:, 1], 4/125 if n == 4 else 0, rtol=0, atol=EPS)
    risks = values[:, 2] / (1 - values[:, 1])
    assert min(risks) >= risks[0] - EPS
    if n == 3:
        # Independently evaluate every map from four histories to three pairs.
        table = []
        for past in outcomes(((0, 1), (1, 2))):
            table.append([sum(leaf(tuple(sorted(past + out)))[2] for out in outcomes((e,)))
                          for e in combinations(range(n), 2)])
        policies = [sum(losses) for losses in product(*table)]
        assert len(policies) == 81 and abs(min(policies) - risks[0]) < EPS
        count = sum(abs(x - min(policies)) <= EPS for x in policies)
    else:
        count = ""
    rows = []
    for i, rule in enumerate(RULES):
        rows.append(dict(study="T1" if n == 3 else "T2", spacing=spacing,
                         strict=int(strict), batch=batch, rule=rule,
                         failure=values[i, 1], conditional_mse=risks[i],
                         gap=risks[i] - risks[0], efficiency=risks[0] / risks[i],
                         nonoptimal_rate=values[i, 3] / (len(stages)*q//batch),
                         optimal_t1_policies=count))
    before.cache_clear()
    decide.cache_clear()
    return rows


if __name__ == "__main__":
    data = []
    for a in (0.5, log(19)/2, 2.):
        data.extend(experiment(spacing=a))
    for limit, k in product((False, True), (1, 2)):
        group = experiment(strict=limit, batch=k)
        data.extend(group)
        print("T2", int(limit), k, [round(float(r["conditional_mse"]), 6) for r in group], flush=True)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "finite_risk.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
