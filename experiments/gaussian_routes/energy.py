"""Gaussian energy scores from a one-dimensional Laplace integral.

For a nonnegative Q, E sqrt(Q) = integral (1 - E exp(-tQ)) / (2 sqrt(pi)
t**1.5) dt on the positive half-line. With t = (x/(1-x))**2 the weight
becomes 1/(sqrt(pi) x**2) on (0,1). Each Gaussian norm is scaled separately
by homogeneity so a change of units does not move the quadrature nodes.
"""
from functools import lru_cache
from math import gamma, pi, sqrt
from operator import index

import numpy as np


@lru_cache(maxsize=8)
def _quadrature(nodes):
    if nodes < 1:
        raise ValueError("nodes must be a positive integer")
    x, w = np.polynomial.legendre.leggauss(nodes)
    x = (x + 1.) / 2.
    return tuple(zip((x / (1. - x))**2, w / (2. * sqrt(pi) * x**2)))


def energy(y, mu, V, nodes=32):
    """Return E||X-y|| - E||X-X'||/2 per row for iid X, X' ~ N(mu,V).

    y and mu have shape (n,d), V has shape (n,d,d). Singular covariance
    matrices are allowed. Only roundoff-sized negative eigenvalues are clipped.
    """
    y, mu, V = (np.asarray(x, dtype=np.float64) for x in (y, mu, V))
    if y.ndim != 2 or y.shape[1] < 1 or mu.shape != y.shape or V.shape != y.shape + (y.shape[1],):
        raise ValueError("expected y and mu of shape (n,d) and V of shape (n,d,d)")
    if not all(np.isfinite(a).all() for a in (y, mu, V)):
        raise ValueError("energy requires finite inputs")
    transpose = V.swapaxes(1, 2)
    tol = 1.e-10 * np.max(np.abs(V), axis=(1, 2))
    if np.any(np.max(np.abs(V - transpose), axis=(1, 2)) > tol):
        raise ValueError("asymmetric covariance")
    eigen, U = np.linalg.eigh(.5 * V + .5 * transpose)
    if np.any(eigen[:, 0] < -tol):
        raise ValueError("indefinite covariance")
    eigen = np.maximum(eigen, 0.)
    top = eigen[:, -1]
    sigma = np.sqrt(top)
    residual = y - mu
    scale = np.maximum(sigma, np.max(np.abs(residual), axis=1))
    scale = np.where(scale > 0., scale, 1.)
    delta2 = np.einsum('ni,nij->nj', residual / scale[:, None], U)**2
    centered = eigen / np.where(top > 0., top, 1.)[:, None]
    shifted = centered * (sigma / scale)[:, None]**2

    # Only one (n,d) batch at a time. The second norm has covariance 2V,
    # so half of its expectation equals 1/sqrt(2) times the centered norm.
    out = np.zeros(y.shape[0])
    for t, weight in _quadrature(index(nodes)):
        p = 2. * t * shifted
        log_first = -.5 * np.log1p(p).sum(axis=1) - t * (delta2 / (1. + p)).sum(axis=1)
        log_center = -.5 * np.log1p(2. * t * centered).sum(axis=1)
        out += weight * (-scale * np.expm1(log_first)
                         + sigma / sqrt(2.) * np.expm1(log_center))
    # Point masses have a deterministic norm, including when y == mu.
    return np.where(top > 0., out, np.linalg.norm(residual, axis=1))


def _estimate(x, expected):
    mean = float(x.mean())
    se = float(x.std(ddof=1) / sqrt(len(x)))
    if abs(mean - expected) > 6. * se + 1.e-12:
        raise ArithmeticError("Monte Carlo error exceeded six standard errors")
    return dict(mean=mean, se=se, expected=float(expected))


def validate():
    """Check isotropic closed forms, refinement and two independent simulations.

    For a uniform unit vector a and independent level q uniform on (0,1),
    twice the expected pinball loss of the true projected q-quantile is
    c_d times the energy score, where c_d = E|a_1|. This follows from the
    univariate CRPS identity and E|a.T @ z| = c_d ||z||.
    """
    from scipy.special import hyp1f1, ndtri

    nodes = [32, 64, 128]
    seed, draws = 572944, 65536
    streams = np.random.SeedSequence(seed).spawn(4)
    result = dict(nodes=nodes, seed=seed, draws=draws, isotropic=[],
                  quadrature=[], simulation=[])
    for d in (1, 2, 3, 4):
        # Noncentral chi mean. The second term is half a central chi mean
        # with component standard deviation sqrt(2) times the forecast scale.
        sigma = np.array([.01, 1., 10.])
        offset = np.array([0., .7, 1.8])
        y = np.zeros((len(sigma), d))
        y[:, 0] = sigma * offset
        V = sigma[:, None, None]**2 * np.eye(d)
        expected = sigma * (gamma((d + 1) / 2) / gamma(d / 2)) * (
            sqrt(2.) * hyp1f1(-.5, d / 2, -.5 * offset**2) - 1.)
        estimates = np.stack([energy(y, np.zeros_like(y), V, k) for k in nodes])
        if not np.allclose(estimates, expected, rtol=2.e-7, atol=1.e-12):
            raise ArithmeticError("isotropic chi mean check failed")
        result['isotropic'].append(dict(d=d, sigma=sigma.tolist(),
            offset_in_sd=offset.tolist(), expected=expected.tolist(),
            estimates=estimates.tolist()))

    for j, d in enumerate((3, 4)):
        # Unequal eigenvalues and a rotation of the coordinate axes.
        w = np.arange(1., d + 1.)
        U = np.eye(d) - 2. * np.outer(w, w) / (w @ w)
        L = U * np.geomspace(.25, 1.25, d)
        V = L @ L.T
        y = np.stack((np.linspace(-.5, .7, d), np.zeros(d), np.linspace(.7, -.3, d)))
        mu = np.broadcast_to(np.linspace(.15, -.25, d), y.shape)
        scores = np.stack([energy(y, mu, np.broadcast_to(V, (len(y), d, d)), k)
                           for k in nodes])
        errors = np.max(np.abs(scores[:-1] - scores[-1]), axis=1)
        if errors[0] > 2.e-7 or errors[1] > 2.e-10:
            raise ArithmeticError("Gaussian quadrature did not stabilize")
        result['quadrature'].append(dict(d=d, estimates=scores.tolist(),
            max_abs_32_64=float(np.abs(scores[0] - scores[1]).max()),
            max_abs_32_128=float(errors[0]), max_abs_64_128=float(errors[1])))

        reference = float(scores[-1, 0])
        rng = np.random.default_rng(streams[2*j])
        x, x2 = rng.normal(size=(2, draws, d)) @ L.T + mu[0]
        direct = np.linalg.norm(x - y[0], axis=1) - .5 * np.linalg.norm(x - x2, axis=1)
        rng = np.random.default_rng(streams[2*j+1])
        a = rng.normal(size=(draws, d))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        q = rng.uniform(size=draws)
        q = np.maximum(q, np.nextafter(0., 1.))
        quantile = a @ mu[0] + np.linalg.norm(a @ L, axis=1) * ndtri(q)
        residual = a @ y[0] - quantile
        pinball = (q - (residual < 0.)) * residual
        c_d = gamma(d / 2) / (sqrt(pi) * gamma((d + 1) / 2))
        result['simulation'].append(dict(d=d, projection_factor=c_d,
            energy=_estimate(direct, reference),
            pinball=_estimate(pinball, .5 * c_d * reference)))
    return result


if __name__ == '__main__':
    import json
    print(json.dumps(validate(), allow_nan=False, indent=2))
