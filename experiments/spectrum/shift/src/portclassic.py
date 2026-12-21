"""Classical baselines for facetpanel's zero-based N,E,O,A,C item order.

Each of 24 facets has 4 items, half queryable. Fit only on training
respondents. Affine readouts take columns in the supplied order A. Clipping
to [0,1] for Brier evaluation is left to the caller, as in formmodels.py.
"""
import itertools

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


G = 24


def _width(p):
    if p != 96:
        raise ValueError("expected 24 facets of 4 items")
    return p // G


def _panel(ids, m):
    ids = np.sort(np.asarray(ids, dtype=int).ravel())
    if (len(ids) != G * (m // 2) or np.any(np.diff(ids) == 0)
            or not np.array_equal(ids // m, np.repeat(np.arange(G), m // 2))):
        raise ValueError("expected distinct items, half of each facet")
    return ids.reshape(G, m // 2)


def information(a, v):
    return a * a / (v - a * a)


def select_star(a, v, C, T, limit, mode='trace'):
    """Take decreasing marginal gains, breaking ties by smaller item index.

    In each facet, equal standardized loadings give equal information.
    Collapse roundoff in this case before sorting, even when v differs.
    """
    m = _width(len(a))
    ids, tg = _panel(C, m), _panel(T, m)
    if not 0 <= limit <= ids.size:
        raise ValueError("invalid question budget")
    q = information(np.asarray(a, float), np.asarray(v, float))[ids]
    equal = np.isclose(q, q[:, :1], rtol=1e-13, atol=0).all(1)
    q[equal] = q[equal].mean(1, keepdims=True)
    order = np.lexsort((ids, -q), axis=1)
    ids = np.take_along_axis(ids, order, axis=1)
    s = np.take_along_axis(q, order, axis=1).cumsum(1)
    f = s / (1 + s)
    z = np.asarray(a)[tg]
    u = ((z * z).sum(1)[:, None] * f if mode == 'trace'
         else np.abs(z).sum(1)[:, None] * np.sqrt(f))
    delta = np.diff(u, axis=1, prepend=np.zeros((G, 1)))
    if np.max(np.diff(delta, axis=1)) > 1e-10:
        raise ArithmeticError("nonconcave facet gains")
    order = np.lexsort((ids.ravel(), -delta.ravel()))
    return ids.ravel()[order[:limit]]


def pooled(Y, key, A, T):
    """Fit each target on its facet's signed mean, using an intercept."""
    m = _width(Y.shape[1])
    A, T = np.asarray(A, int), np.asarray(T, int)
    mu = Y.mean(0)
    D = (A[:, None] // m == T // m) * np.asarray(key, float)[A, None]
    D /= np.maximum(1., np.abs(D).sum(0))
    H = (Y[:, A] - mu[A]) @ D
    gain = (H * (Y[:, T] - mu[T])).sum(0) / np.maximum((H * H).sum(0), 1e-10)
    B = D * gain
    return B, mu[T] - mu[A] @ B


def macro(Y, key, A, T):
    """Ridge on five keyed domain means and the unkeyed overall answer mean.

    Empty domains contribute a zero feature. Use the same standardization
    and penalty as formmodels.ridge, then fold the means into item weights.
    """
    m = _width(Y.shape[1])
    A, T = np.asarray(A, int), np.asarray(T, int)
    D = np.zeros((len(A), 7))
    D[np.arange(len(A)), A // (4 * m)] = np.asarray(key)[A]
    D[:, 6] = 1.
    D /= np.maximum(1., np.abs(D).sum(0))
    mu = Y.mean(0)
    X = (Y[:, A] - mu[A]) @ D
    sd = X.std(0).clip(.01)
    X /= sd
    reg = max(4., len(Y) * .1)
    W = np.linalg.solve(X.T @ X + reg * np.eye(7), X.T @ (Y[:, T] - mu[T]))
    B = D @ (W / sd[:, None])
    return B, mu[T] - mu[A] @ B


def irt(Y, key):
    """Fit independent signed 2PLs by penalized marginal likelihood."""
    m = _width(Y.shape[1])
    x, w = hermgauss(25)
    x *= np.sqrt(2)
    w /= np.sqrt(np.pi)
    lw = np.log(w)
    probs, status = [], []
    for start in range(0, Y.shape[1], m):
        end = start + m
        d = np.asarray(key)[start:end]
        data, num = np.unique(Y[:, start:end], axis=0, return_counts=True)
        mu = (Y[:, start:end].sum(0) + 1) / (len(Y) + 2)

        def f(t):
            V = x[:, None] * (d * t[:m]) + t[m:]
            L = data @ V.T - np.logaddexp(0., V).sum(1) + lw
            a = logsumexp(L, axis=1)
            W = np.exp(L - a[:, None]) * num[:, None]
            grad_v = expit(V) * W.sum(0)[:, None] - W.T @ data
            reg = np.r_[(t[:m] - 1) / .65, t[m:] / 2.5]
            grad = np.r_[d * (x @ grad_v) + (t[:m] - 1) / (.65 ** 2),
                         grad_v.sum(0) + t[m:] / 6.25]
            return -a @ num + .5 * (reg @ reg), grad

        init = np.r_[np.ones(m), np.log(mu / (1 - mu))]
        fit = minimize(f, init, jac=True, method='L-BFGS-B',
                       bounds=[(.05, 4.)] * m + [(None, None)] * m,
                       options={'maxiter': 300, 'ftol': 1.e-11, 'maxls': 60})
        if not fit.success:
            raise RuntimeError((start, fit.message))
        probs.append(expit(x[:, None] * (d * fit.x[:m]) + fit.x[m:]))
        status.append(fit.nit)
    return np.hstack(probs), w, max(status)


def irtpost(prob, w, A, T):
    """Enumerate a single facet's answer patterns and expected Brier gain."""
    A, T = np.asarray(A, int), np.asarray(T, int)
    states = (np.arange(2 ** len(A))[:, None] >> np.arange(len(A))) & 1
    P = prob[:, A].clip(1e-14, 1 - 1e-14)
    W = np.exp(states @ np.log(P).T + (1 - states) @ np.log1p(-P).T) * w
    mass = W.sum(1)
    pred = (W @ prob[:, T]) / mass[:, None]
    if abs(mass.sum() - 1.) >= 1.e-10:
        raise ArithmeticError("invalid answer-pattern mass")
    return pred, float(mass @ ((pred - w @ prob[:, T]) ** 2).sum(1))


def irtdesign(prob, w, C, T, limit):
    """Exact fixed forms by local enumeration and budget DP, one per budget."""
    m = _width(prob.shape[1])
    candidates, targets = _panel(C, m), _panel(T, m)
    if not 0 <= limit <= candidates.size:
        raise ValueError("invalid question budget")
    D = {0: (0., ())}
    for ids, tg in zip(candidates, targets):
        sub = [(0., ())]
        for k in range(1, min(len(ids), limit) + 1):
            options = ((irtpost(prob, w, S, tg)[1], S)
                       for S in itertools.combinations(ids, k))
            sub.append(max(options, key=lambda z: z[0]))
        new = {}
        for old, (val, A) in D.items():
            for k, (inc, S) in enumerate(sub):
                if old + k > limit:
                    break
                prev = new.get(old + k)
                if (prev is None or val + inc > prev[0]
                        or (val + inc == prev[0] and A + S < prev[1])):
                    new[old + k] = (val + inc, A + S)
        D = new
    return {k: np.asarray(v[1], dtype=int) for k, v in D.items()}


def lut(prob, w, A, T):
    """Encode responses in A order. Targets must be grouped by facet."""
    m = _width(prob.shape[1])
    h = m // 2
    A, T = np.asarray(A, int), np.asarray(T, int)
    if not np.array_equal(T // m, np.repeat(np.arange(G), h)):
        raise ValueError("expected targets grouped in facet order")
    table = np.zeros((G, 2 ** h, h))
    B = np.zeros((len(A), G))
    for g, tg in enumerate(T.reshape(G, h)):
        js = np.flatnonzero(A // m == g)
        B[js, g] = 2 ** np.arange(len(js))
        pp, _ = irtpost(prob, w, A[js], tg)
        table[g, :len(pp)] = pp
    return B, table


def infer(method, X, B, b):
    if method == 'irt':
        J = (X @ B).astype('i4')
        return b[np.arange(len(b)), J].reshape(len(X), -1)
    pred = X @ B + b
    return expit(pred) if method == 'logit' else pred
