"""Supplementary MGKT comparison with Gaussian Active Matrix Factorization."""
import csv

import numpy as np

import glasscore as core


K = 8
RANK = 8
GRID = (1.25, 1., .75, .5, .25)
COUNTS = np.stack((np.repeat([1., -1.], 5), np.ones(10)))
ROOT = np.sqrt(10.)
METHODS = (('amf', False, False), ('amft', False, True),
           ('amfc', True, False), ('amfct', True, True))


def spectrum(Y):
    """Complete training responses. The centered residual uses the +/-1 scale."""
    n = len(Y)
    X = Y.reshape(n, -1)
    center = X.mean(axis=0)
    residual = 2. * (X - center)
    _, s, vt = np.linalg.svd(residual, full_matrices=False)
    scale = np.sqrt(np.mean(residual**2)) * (np.sqrt(n) + np.sqrt(X.shape[1]))
    # Exactly constant columns have no right-singular-vector weight at positive s.
    V = vt[:RANK].T.copy()
    V[(center == 0.) | (center == 1.)] = 0.
    mu = (Y.sum(axis=0) + 1.) / (n + 2.)
    return mu, V, s[:RANK], max(float(scale), 1.e-6)


def factor(parts, ratio):
    """Balanced MAP factors for both isotropic ridge penalties equal to lambda."""
    mu, V, s, scale = parts
    lam = ratio * scale
    W = (V * np.sqrt((s - lam).clip(0.))).reshape(32, 10, RANK)
    return mu, W, lam


def observation(W, compressed):
    # Orthonormal rows preserve the iid observation-noise variance.
    return (COUNTS / ROOT) @ W if compressed else W


def select(model, C, T, compressed, targeted):
    """Greedy posterior trace using either latent or fixed-target weights."""
    _, W, lam = model
    G = observation(W[C], compressed)
    information = G.transpose(0, 2, 1) @ G
    V = W[T].reshape(-1, RANK)
    metric = V.T @ V if targeted else np.eye(RANK)
    precision = lam * np.eye(RANK)
    remaining = np.arange(len(C))
    chosen = []
    for _ in range(K):
        posterior = np.linalg.inv(precision[None, :, :] + information[remaining])
        risk = np.einsum('ij,bji->b', metric, posterior)
        j = int(risk.argmin())
        index = remaining[j]
        chosen.append(C[index])
        precision += information[index]
        remaining = np.delete(remaining, j)
    return np.array(chosen, dtype=int)


def prepare(model, A, T, compressed):
    """Cache factored affine coefficients on original choices or two raw counts."""
    mu, W, lam = model
    G = observation(W[A], compressed).reshape(-1, RANK)
    P = lam * np.eye(RANK) + G.T @ G
    L = np.linalg.solve(P, G.T).T.copy()
    if compressed:
        L /= ROOT
        center = (mu[A] @ COUNTS.T).ravel()
    else:
        center = mu[A].ravel()
    V = W[T].reshape(-1, RANK).T.copy()
    bias = mu[T].ravel() - (center @ L) @ V
    return L, V, bias


def inputs(Y, A, compressed):
    if compressed:
        return core.counts(Y, A)
    return np.ascontiguousarray(Y[:, A].reshape(len(Y), -1))


def predict(X, cache):
    L, V, bias = cache
    return ((X @ L) @ V + bias).clip(0., 1.)


def fit(Y, C, T, rep):
    """One shared penalty for both representations and both question rules."""
    rng = np.random.default_rng(654961 + rep)
    losses = np.zeros(len(GRID))
    for j in range(4):
        valid = np.arange(len(Y)) // 16 == j
        parts = spectrum(Y[~valid])
        Z = Y[valid]
        target = Z[:, T].reshape(len(Z), -1)
        # Two complementary panels, independent of answers and of the pair plan.
        for A in rng.permutation(C).reshape(2, K):
            for compressed in (False, True):
                X = inputs(Z, A, compressed)
                for i, ratio in enumerate(GRID):
                    cache = prepare(factor(parts, ratio), A, T, compressed)
                    losses[i] += np.mean((predict(X, cache) - target)**2)
    if not np.all(np.isfinite(losses)):
        raise ArithmeticError('nonfinite PMF validation loss')
    return factor(spectrum(Y), GRID[int(losses.argmin())])


def shared_form(rep):
    with (core.R / 'glass-plan.csv').open() as f:
        forms = [z['queries'] for z in csv.DictReader(f)
                 if int(z['rep']) == rep and z['method'] == z['policy'] == 'pair'
                 and int(z['k']) == K]
    if len(forms) != 1:
        raise ValueError('expected one frozen pair form per block')
    return np.array(forms[0].split(), dtype=int)


def verify(model, A, T, compressed, cache):
    """Direct covariance-space conditional mean, independent of latent solve."""
    mu, W, lam = model
    L, V, bias = cache
    G = observation(W[A], compressed).reshape(-1, RANK)
    cov = np.eye(len(G)) + G @ G.T / lam
    cross = G @ W[T].reshape(-1, RANK).T / lam
    coef = np.linalg.solve(cov, cross)
    if compressed:
        coef /= ROOT
        mean = core.counts(mu[None, :, :], A)[0]
    else:
        mean = mu[A].ravel()
    np.testing.assert_allclose(L @ V, coef, rtol=1.e-9, atol=1.e-10)
    np.testing.assert_allclose(bias, mu[T].ravel() - mean @ coef, rtol=1.e-9, atol=1.e-10)


def freeze(rep, Y, mask):
    if (Y.shape != (64, 32, 10) or mask.shape != (32,) or mask.dtype != np.bool_
            or mask.sum() != 16 or not np.all((Y == 0.) | (Y == 1.))):
        raise ValueError('invalid MGKT training block')
    C, T = np.flatnonzero(mask), np.flatnonzero(~mask)
    model, ft = core.measure(lambda: fit(Y, C, T, rep))
    shared = shared_form(rep)
    jobs = []
    for method, compressed, targeted in METHODS:
        own, dt = core.measure(lambda: select(model, C, T, compressed, targeted), 5)
        for policy, A in ((method, own), ('pair', shared)):
            if len(A) != K or len(set(A)) != K or not np.isin(A, C).all():
                raise ValueError('invalid or leaked MGKT question index')
            cache, pt = core.measure(lambda: prepare(model, A, T, compressed), 5)
            verify(model, A, T, compressed, cache)
            meta = dict(rep=rep, method=method, policy=policy, k=K, queries=core.strq(A),
                        fit_s=ft, design_s=dt if policy == method else 0., prep_s=pt,
                        bytes=sum(a.nbytes for a in cache))
            jobs.append((meta, A, compressed, cache))
    return T, jobs


def run(b, train, test):
    Y, mask, _ = train
    T, jobs = freeze(b, Y, mask)
    # No validation, fitting, or form selection below this line.
    Z, test_mask, seconds = test
    if (not np.array_equal(mask, test_mask) or Z.shape != (128, 32, 10)
            or seconds.shape != (128, 32) or not np.isfinite(seconds).all()
            or not np.all(seconds > 0.)):
        raise ValueError('invalid MGKT test block')
    target = Z[:, T].reshape(len(Z), -1)
    rows = []
    for meta, A, compressed, cache in jobs:
        X = inputs(Z, A, compressed)
        x = X[:1]
        predict(x, cache)
        predict(X, cache)
        one, ts = core.measure(lambda: predict(x, cache), 31)
        pred, tb = core.measure(lambda: predict(X, cache), 11)
        if not np.isfinite(pred).all() or np.max(abs(one - pred[:1])) >= 1.e-9:
            raise ArithmeticError('inconsistent PMF inference')
        elapsed = seconds[:, A]
        loss = np.mean((pred - target)**2)
        error = .5 * (1. - np.mean(np.sign(pred - .5) * (2. * target - 1.)))
        rows.append(dict(rep=b, method=meta['method'], policy=meta['policy'], k=K,
                         queries=meta['queries'], loss=loss, error=error,
                         fit_s=meta['fit_s'], design_s=meta['design_s'], prep_s=meta['prep_s'],
                         single_s=ts, batch_s=tb, bytes=meta['bytes'],
                         time_s=np.minimum(elapsed, 120.).sum(axis=1).mean(),
                         median_s=np.median(elapsed.sum(axis=1))))
    return rows


if __name__ == '__main__':
    core.launch(run, 'active')
