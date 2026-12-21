"""Two signed logistic random-effects baselines. No file I/O or stochastic fit.

Conditional logits are b_j + key_j*a_j*theta + c_j*u for independent N(0,1)
theta and u. Conditional independence is imposed even within a testlet.
Integrals use a deterministic scaled tensor Gauss-Hermite rule. See GLASSSDT.md.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, roots_hermitenorm, softmax

_CENTER = np.array([0.60, 0.40])
_SHARED_SD = 0.50
_ITEM_SD = 0.35
_INTERCEPT_SD = 2.5
_MIN, _MAX = 1.e-4, 4.


def _grid(order):
    # Concentrate nodes in the region occupied by the posterior for long tests.
    # Importance correction converts N(0,h^2) back to the standard normal.
    x, w = roots_hermitenorm(order)
    h = min(1., 6.5 / x[-1])
    lw = np.log(w / np.sqrt(2*np.pi)) + np.log(h) + .5*(1.-h*h)*x*x
    lw -= logsumexp(lw)
    z = h*np.column_stack((np.repeat(x, order), np.tile(x, order)))
    return z, np.add.outer(lw, lw).ravel()


def _unpack(v, key, free):
    p = key.size
    # Scale the two shared coordinates for better conditioning.
    slopes = v[p:].reshape(-1, 2) / (1. if free else np.sqrt(p))
    load = np.empty((p, 2))
    load[:, 0] = key*slopes[:, 0]
    load[:, 1] = slopes[:, 1]
    return v[:p], slopes, load


def _objective(v, Y, key, grid, center, free):
    """Penalized negative log marginal likelihood and its analytic derivative."""
    z, lw = grid
    b, slopes, load = _unpack(v, key, free)
    logits = z @ load.T + b
    score = Y @ logits.T + (lw - np.logaddexp(0., logits).sum(axis=1))
    logm = logsumexp(score, axis=1)
    post = np.exp(score - logm[:, None])
    # Sum posterior-weighted Bernoulli scores over people before multiplying by z.
    R = post.T @ Y - post.sum(axis=0)[:, None]*expit(logits)
    gb = b/_INTERCEPT_SD**2 - R.sum(axis=0)
    gs = -(R.T @ z)
    gs[:, 0] *= key
    if not free:
        gs = gs.sum(axis=0, keepdims=True)
    sd = _ITEM_SD if free else _SHARED_SD
    d = slopes - center
    val = -logm.sum() + .5*((b @ b)/_INTERCEPT_SD**2 + (d*d).sum()/sd**2)
    gs = (gs + d/sd**2) / (1. if free else np.sqrt(key.size))
    return float(val), np.concatenate((gb, gs.ravel()))


def _solve(Y, key, grid, b, center, free):
    p = key.size
    scale = 1. if free else np.sqrt(p)
    x0 = np.concatenate((b, np.tile(center*scale, p if free else 1)))
    bounds = [(None, None)]*p + [(_MIN*scale, _MAX*scale)]*(x0.size-p)
    res = minimize(_objective, x0, args=(Y, key, grid, center, free),
                   method='L-BFGS-B', jac=True, bounds=bounds,
                   options=dict(maxiter=180, maxls=40, ftol=1e-12, gtol=1e-6))
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all() or not np.isfinite(res.jac).all():
        raise FloatingPointError('nonfinite glasssdt optimizer result')
    proj = res.x - res.jac
    proj[p:] = proj[p:].clip(_MIN*scale, _MAX*scale)
    pg = float(np.max(np.abs(res.x - proj)))
    b, slopes, load = _unpack(res.x, key, free)
    return dict(b=b.copy(), load=load, converged=bool(res.success), nit=int(res.nit),
                pg=pg, status=int(res.status)), slopes[0].copy()


def fit(Y, key, free=False):
    """Fit the shared model first. Free slopes shrink to its fitted magnitudes."""
    Y = np.asarray(Y, dtype=float, order='C')
    key = np.asarray(key, dtype=float)
    if Y.ndim != 2 or min(Y.shape) < 1 or key.shape != (Y.shape[1],):
        raise ValueError('expected nonempty n x p binary Y and length-p key')
    if not np.all((Y == 0) | (Y == 1)) or not np.all(np.abs(key) == 1):
        raise ValueError('expected Y in {0,1} and key in {-1,+1}')
    n, p = Y.shape
    order = 33 if p <= 32 else 73
    grid = _grid(order)
    counts = Y.sum(axis=0)
    b0 = np.log((1.+counts)/(1.+n-counts))
    shared, center = _solve(Y, key, grid, b0, _CENTER, False)
    model = shared
    if free:
        model, _ = _solve(Y, key, grid, shared['b'], center, True)
        model['converged'] &= shared['converged']
        model['nit'] += shared['nit']
    model.update(order=order, free=bool(free), shared_pg=shared['pg'],
                 shared_status=shared['status'], center=center)
    return model


def moments(model):
    """Unconditional raw Bernoulli mean and covariance including response noise."""
    z, lw = _grid(model['order'])
    w = np.exp(lw)
    P = expit(z @ model['load'].T + model['b'])
    mu = w @ P
    U = (P - mu)*np.sqrt(w[:, None])
    K = U.T @ U
    np.fill_diagonal(K, mu*(1.-mu))
    return mu, K


def prepare(model, A, T):
    """Cache query projections, nodes, log base weights, target probabilities."""
    A = np.asarray(A, dtype=np.intp).ravel()
    T = np.asarray(T, dtype=np.intp).ravel()
    ids = np.concatenate((A, T))
    if (ids < 0).any() or (ids >= model['b'].size).any() or np.unique(ids).size != ids.size:
        raise ValueError('expected distinct in-range query and target indices')
    z, lw = _grid(model['order'])
    D = model['load'][A]
    offset = lw - np.logaddexp(0., z @ D.T + model['b'][A]).sum(axis=1)
    P = expit(z @ model['load'][T].T + model['b'][T])
    return D, z.T.copy(), offset, P


def predict(X, cache):
    """Use the nonlinear posterior. The term X @ b_A cancels in normalization."""
    D, zt, offset, P = cache
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != D.shape[0]:
        raise ValueError('expected batch x len(A) raw binary X')
    proba = softmax((X @ D) @ zt + offset, axis=1) @ P
    return np.clip(proba, 0., 1.)


def synthetic():
    """Tiny deterministic diagnostics. All reported errors should be near zero."""
    rng = np.random.default_rng(781134)
    Y = rng.integers(0, 2, size=(15, 16)).astype(float)
    Y[:, 0], Y[:, 1] = 0., 1.
    key = np.tile([1., -1.], 8)
    A, T = np.array([5, 2, 0, 7, 8, 1]), np.array([6, 3, 4, 10, 9])
    X = Y[:, A]
    errors = {}
    # Reference integration uses the original normal rule without rescaling.
    x, w = roots_hermitenorm(93)
    w = np.outer(w, w).ravel()/(2*np.pi)
    z = np.array(np.meshgrid(x, x)).reshape(2, -1).T
    for free, tag in ((False, 'fixed'), (True, 'free')):
        v = np.r_[rng.normal(size=16), np.tile([.5, .3], 16 if free else 1)]
        if not free:
            v[16:] *= 4.
        args = (Y, key, _grid(13), _CENTER, free)
        grad = _objective(v, *args)[1]
        eps = 1.e-5
        fd = np.array([(_objective(v+t, *args)[0] - _objective(v-t, *args)[0])/(2*eps)
                       for t in np.eye(v.size)*eps])
        m = fit(Y, key, free)
        mu, K = moments(m)
        P = expit(z @ m['load'].T + m['b'])
        ref_mu = w @ P
        ref_K = (P.T*w) @ P - np.outer(ref_mu, ref_mu)
        ref_K += np.diag(w @ (P*(1.-P)))
        L = np.array([np.where(row, P[:, A], 1.-P[:, A]).prod(axis=1) for row in X])*w
        ref = (L @ P[:, T])/L.sum(axis=1)[:, None]
        pred = predict(X, prepare(m, A, T))
        empty = predict(np.empty((1, 0)), prepare(m, [], T))
        errors[tag+'_grad'] = float(np.max(np.abs(grad - fd)))
        errors[tag+'_mean'] = float(np.max(np.abs(mu - ref_mu)))
        errors[tag+'_cov'] = float(np.max(np.abs(K - ref_K)))
        errors[tag+'_post'] = float(np.max(np.abs(pred - ref)))
        errors[tag+'_empty'] = float(np.max(np.abs(empty - mu[T])))
        errors[tag+'_nonconverged'] = int(not m['converged'])
        errors[tag+'_psd'] = float(max(0., -np.linalg.eigvalsh(K)[0]))
        if not free:
            # Swap two option identities of equal key but unequal intercepts.
            swap = predict(X[:, [3, 1, 2, 0, 4, 5]], prepare(m, A, T))
            errors['fixed_sufficiency'] = float(np.max(np.abs(pred - swap)))
    return errors
