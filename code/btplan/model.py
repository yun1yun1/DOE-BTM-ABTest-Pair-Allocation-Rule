"""§§4.1, 5.2–5.5. W[i,j] counts wins of i against j. Items use 0-based IDs."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, least_squares
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

Edge = tuple[int, int]
Edges = tuple[Edge, ...]


class FitError(RuntimeError):
    """The graph is connected but a required numerical calculation failed."""


def labels(counts):
    return connected_components(counts, directed=False)[1]


def connected(counts):
    return not labels(counts).any()


def laplacian(adjacency):
    return np.diag(adjacency.sum(axis=1)) - adjacency


def differences(matrix):
    """All z_ij' matrix z_ij for a symmetric matrix."""
    d = matrix.diagonal()
    return d[:, None] + d - 2 * matrix


def penalty_score(W, ref=-1):
    """Return a function of the n-1 free coordinates, and their indices.

    The derivative of half the log determinant for aggregate edge e is
    (1/2-p_e) N_e w_e x_e' I^{-1} x_e times x_e.
    """
    W = np.asarray(W, dtype=float)
    if (W.ndim != 2 or W.shape[0] != W.shape[1] or len(W) < 2
            or not np.isfinite(W).all() or W.min() < 0 or W.diagonal().any()):
        raise ValueError("Invalid wins matrix")
    N = W + W.T
    if not connected(N):
        raise ValueError("Disconnected comparison graph")
    n = len(N)
    free = np.delete(np.arange(n), ref)
    i, j = np.triu_indices(n, 1)
    keep = N[i, j] > 0
    i, j = i[keep], j[keep]
    w1, w0 = W[i, j], W[j, i]
    total = w1 + w0

    def evaluate(x):
        beta = np.zeros(n)
        beta[free] = x
        diff = beta[i] - beta[j]
        p = expit(diff)
        mass = total * p * expit(-diff)
        adj = np.zeros_like(N)
        adj[i, j] = adj[j, i] = mass
        I = laplacian(adj)[np.ix_(free, free)]
        sign, ld = np.linalg.slogdet(I)
        if sign <= 0 or not np.isfinite(ld):
            raise np.linalg.LinAlgError("Singular reduced Fisher information")
        inv = np.zeros_like(N)
        inv[np.ix_(free, free)] = np.linalg.inv(I)
        leverage = mass * (inv[i, i] + inv[j, j] - 2 * inv[i, j])
        score = w1 - total * p + (0.5 - p) * leverage
        grad = np.bincount(i, score, n) - np.bincount(j, score, n)
        ll = -w1 @ np.logaddexp(0., -diff) - w0 @ np.logaddexp(0., diff)
        return float(ll + 0.5 * ld), grad[free], inv[np.ix_(free, free)]

    return evaluate, free


def firth(W, start=None, tol=1e-8, ref=-1, diagnostics=None):
    """Maximize the Jeffreys-penalized likelihood. Require a small score.

    Warm-start Fisher scoring with backtracking. Retry from zero by BFGS
    and, if necessary, refine its score root at the same objective level.
    """
    if tol <= 0:
        raise ValueError("tol must be positive")
    evaluate, free = penalty_score(W, ref)
    x = np.zeros(len(free)) if start is None else np.asarray(start)[free] - start[ref]

    def finish(z):
        b = np.zeros(len(W))
        b[free] = z
        return b - b.mean()

    try:
        value, grad, inv = evaluate(x)
        for _ in range(32):
            if np.max(np.abs(grad)) <= tol:
                return finish(x)
            step = inv @ grad
            slope = grad @ step
            step_size = 1.
            # For a single comparison the information can underestimate the
            # penalized curvature by a factor of two. Avoid a two-cycle.
            while step_size > 2.**-16:
                trial = x + step_size * step
                val2, g2, inv2 = evaluate(trial)
                if (val2 >= value + .05 * step_size * slope - 1e-13
                        and (val2 > value + 1e-13 or np.linalg.norm(g2) < np.linalg.norm(grad))):
                    x, value, grad, inv = trial, val2, g2, inv2
                    break
                step_size *= .5
            else:
                break
    except np.linalg.LinAlgError:
        pass

    if diagnostics is not None:
        diagnostics["fit_retries"] += 1

    def objective(z):
        val, g, _ = evaluate(z)
        return -val, -g

    try:
        res = minimize(objective, np.zeros_like(x), jac=True, method="BFGS",
                       options={"gtol": tol, "maxiter": 500})
        if np.max(np.abs(res.jac)) <= tol:
            return finish(res.x)
        sol = least_squares(lambda z: evaluate(z)[1], res.x, jac="3-point",
                            xtol=1e-14, ftol=1e-14, gtol=min(1e-13, tol * .01))
        val, g, _ = evaluate(sol.x)
        if np.max(np.abs(g)) <= tol and val >= -res.fun - 1e-10:
            return finish(sol.x)
    except np.linalg.LinAlgError as exc:
        raise FitError("Firth retry failed") from exc
    raise FitError("Firth score still exceeds tolerance after retry")


def logdet(L):
    sign, value = np.linalg.slogdet(L[:-1, :-1])
    if sign <= 0 or not np.isfinite(value):
        raise FitError("Invalid reduced information determinant")
    return float(value)


@dataclass(frozen=True)
class Info:
    L: np.ndarray
    sigma: np.ndarray
    w: np.ndarray

    @classmethod
    def build(cls, counts, estimate):
        if not connected(counts):
            raise ValueError("Design requires a connected graph")
        d = estimate[:, None] - estimate
        w = expit(d) * expit(-d)
        L = laplacian(counts * w)
        # Invert on 1-perp, remove the artificial eigenvalue along 1.
        J = np.full_like(L, 1 / len(L))
        sigma = np.linalg.inv(L + J) - J
        return cls(L, (sigma + sigma.T) / 2, w)

    @property
    def A(self):
        return float(np.trace(self.sigma) / len(self.L))

    def metrics(self, previous_w=None):
        return dict(A=self.A, v=float(differences(self.sigma).max()),
                    D=logdet(self.L) / (len(self.L) - 1),
                    conn=float(np.linalg.eigvalsh(self.L)[1]),
                    w=None if previous_w is None else float(abs(self.w - previous_w).max()))

    def add(self, edge):
        """One temporary comparison, with w fixed until the batch ends."""
        i, j = edge
        w = self.w[i, j]
        L = self.L.copy()
        L[i, i] += w
        L[j, j] += w
        L[i, j] -= w
        L[j, i] -= w
        u = self.sigma[:, i] - self.sigma[:, j]
        s = self.sigma - (w / (1 + w * (u[i] - u[j]))) * np.outer(u, u)
        return Info(L, s, self.w)

    def scores(self, edges, criterion):
        i, j = np.asarray(edges).T
        w = self.w[i, j]
        if criterion == "w":
            return w
        if criterion == "conn":
            before = np.linalg.eigvalsh(self.L)[1]
            return np.array([np.linalg.eigvalsh(self.add(e).L)[1] - before for e in edges])
        S = self.sigma
        v = S[i, i] + S[j, j] - 2 * S[i, j]
        if criterion == "v":
            return v
        if criterion == "D":
            return np.log1p(w * v)
        if criterion != "A":
            raise ValueError(criterion)
        u = S[:, i] - S[:, j]
        return w * np.einsum("ij,ij->j", u, u) / (len(S) * (1 + w * v))

    def gain(self, edges, criterion):
        """Joint gain via the determinant lemma / Woodbury on 1-perp."""
        if not edges:
            return 0.
        if len(edges) == 1:
            return float(self.scores(edges, criterion)[0])
        i, j = np.asarray(edges).T
        a = np.sqrt(self.w[i, j])
        U = (self.sigma[:, i] - self.sigma[:, j]) * a
        B = np.eye(len(i)) + (U[i] - U[j]) * a[:, None]
        if criterion == "D":
            return float(np.linalg.slogdet(B)[1])
        if criterion == "A":
            return float(np.trace(np.linalg.solve(B, U.T @ U)) / len(self.L))
        raise ValueError(criterion)
