"""One global and 16 facet-specific normal factors for raw binary responses.

A standalone variant of portbi, with a single shared factor across all facets.
No file I/O, MPI, global PORT dimensions or data-dependent tuning on import.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, roots_hermitenorm

WIDTH = 10
Q_SHARED, Q_LOCAL = 41, 17
SD = np.array([.5, .5, 2.5])[:, None, None]


def _rule(q, radius=None):
    x, w = roots_hermitenorm(q)
    h = 1. if radius is None else min(1., radius/x[-1])
    # Integrate against N(0,1) after moving the quadrature nodes to h*x.
    w *= h*np.exp(.5*(1.-h*h)*x*x)
    return h*x, w/w.sum()


def _normalize(logw):
    top = np.max(logw, axis=-1, keepdims=True)
    w = np.exp(logw-top)
    total = w.sum(axis=-1, keepdims=True)
    return (top+np.log(total))[..., 0], w/total


def _logits(theta, key, u, v, signed):
    a, b, d = theta.reshape(3, *key.shape)
    return (d[:, None, None, :]
            + (key*a if signed else a)[:, None, None, :]*u[None, :, None, None]
            + (key*b)[:, None, None, :]*v[None, None, :, None])


def _objective(theta, data, key, u, v, lu, lv, signed, center):
    """Penalized marginal likelihood and score. Data has axes facet, person, item."""
    f, n, m = data.shape
    h, q = len(u), len(v)
    V = _logits(theta, key, u, v, signed)
    logp = (data @ V.reshape(f, h*q, m).transpose(0, 2, 1)).reshape(f, n, h, q)
    logp += lv - np.logaddexp(0., V).sum(-1)[:, None, :, :]
    evidence, local = _normalize(logp)
    logm, shared = _normalize(lu + evidence.sum(axis=0))
    # p(shared, local_g | all observations) for each facet and person.
    local *= shared[None, :, :, None]
    joint = local.reshape(f, n, h*q)
    grad = expit(V)*local.sum(axis=1)[..., None]
    grad -= (joint.transpose(0, 2, 1) @ data).reshape(V.shape)
    da = np.einsum('guvi,u->gi', grad, u)
    if signed:
        da *= key
    db = key*np.einsum('guvi,v->gi', grad, v)
    dd = grad.sum(axis=(1, 2))
    dev = theta.reshape(3, f, m) - np.array([center, .7, 0.])[:, None, None]
    penalty = dev/SD**2
    return float(-logm.sum() + .5*(dev*penalty).sum()), (np.stack((da, db, dd))+penalty).ravel()


def fit(Y, key, signed=False, *, common_center=None):
    """Fit a marginal MAP. signed=True keys both factors, as in portbi."""
    Y = np.asarray(Y, dtype=float)
    key = np.asarray(key, dtype=float).ravel()
    if (Y.ndim != 2 or min(Y.shape) < 1 or Y.shape[1] != key.size
            or key.size % WIDTH or not np.all(np.abs(key) == 1.)
            or not np.all((Y == 0.) | (Y == 1.))):
        raise ValueError('expected binary people x items and one sign per item in ten-item facets')
    n, p = Y.shape
    center = (.7 if signed else .35) if common_center is None else float(common_center)
    if not .03 <= center <= 4.:
        raise ValueError('common prior center out of bounds')
    key = key.reshape(-1, WIDTH)
    data = Y.reshape(n, -1, WIDTH).transpose(1, 0, 2).copy()
    u, wu = _rule(Q_SHARED, 6.5)
    v, wv = _rule(Q_LOCAL)
    mu = (Y.sum(axis=0)+1.)/(n+2.)
    init = np.r_[np.full(p, center), np.full(p, .7), np.log(mu/(1.-mu))]
    res = minimize(_objective, init, args=(data, key, u, v, np.log(wu), np.log(wv), signed, center),
                   method='L-BFGS-B', jac=True,
                   bounds=[(.03, 4.)]*(2*p) + [(None, None)]*p,
                   options={'maxiter': 500, 'ftol': 1.e-11, 'maxls': 60})
    if (not res.success or not np.isfinite(res.fun) or not np.isfinite(res.x).all()
            or not np.isfinite(res.jac).all()):
        raise RuntimeError(('loomstyle fit', res.message, res.fun))
    projected = res.x - res.jac
    projected[:2*p] = np.clip(projected[:2*p], .03, 4.)
    return dict(V=_logits(res.x, key, u, v, signed), wu=wu, wv=wv, theta=res.x,
                signed=bool(signed), common_center=center, nit=int(res.nit),
                pg=float(np.max(np.abs(res.x-projected))), converged=bool(res.success))


def probabilities(M):
    """P[facet, shared_node, local_node, item], shared weights, local weights."""
    return expit(M['V']), M['wu'], M['wv']


def moments(M):
    """Raw binary moments including Bernoulli noise. All facets share U."""
    P, wu, wv = probabilities(M)
    f, h, q, m = P.shape
    cond = np.einsum('guvi,v->gui', P, wv)
    flat = cond.transpose(1, 0, 2).reshape(h, f*m)
    mu = wu @ flat
    D = flat-mu
    K = (D.T*wu) @ D
    residual = (P-cond[:, :, None, :]).reshape(f, h*q, m)
    within = (residual.transpose(0, 2, 1)*np.outer(wu, wv).ravel()) @ residual
    for g in range(f):
        sl = slice(g*m, (g+1)*m)
        K[sl, sl] += within[g]
    np.fill_diagonal(K, mu*(1.-mu))
    return mu, .5*(K+K.T)


def prepare(M, A, T):
    """Tabulate local evidence and target probabilities for all local bit patterns.

    A and T are disjoint flat item indices in the desired input/output order.
    All returned objects are arrays. Sum their nbytes for deployed cache size.
    """
    V, wu, wv = M['V'], M['wu'], M['wv']
    f, h, _, m = V.shape
    A, T = np.asarray(A, dtype=np.int64).ravel(), np.asarray(T, dtype=np.int64).ravel()
    ids = np.r_[A, T]
    if (ids < 0).any() or (ids >= f*m).any() or len(np.unique(ids)) != len(ids):
        raise ValueError('expected distinct, in-range query and target indices')
    nloc = np.bincount(T//m, minlength=f)
    width = int(nloc.max())
    count = 1 << np.bincount(A//m, minlength=f)
    offsets = np.cumsum(count, dtype=np.int64)-count
    encode = np.zeros((len(A), f))
    order = np.empty(len(T), dtype=np.int64)
    evidence = np.empty((int(count.sum()), h))
    means = np.zeros((len(evidence), h, width))
    for g in range(f):
        where = np.flatnonzero(A//m == g)
        tg = np.flatnonzero(T//m == g)
        order[tg] = g*width + np.arange(len(tg))
        bits = 1 << np.arange(len(where))
        encode[where, g] = bits
        states = ((np.arange(count[g])[:, None] & bits) != 0).astype(float)
        L = V[g][:, :, A[where] % m]
        ll = np.einsum('si,uvi->suv', states, L) - np.logaddexp(0., L).sum(-1)
        ev, post = _normalize(ll + np.log(wv))
        sl = slice(offsets[g], offsets[g]+count[g])
        evidence[sl] = ev
        P = expit(V[g][:, :, T[tg] % m])
        means[sl, :, :len(tg)] = np.einsum('suv,uvt->sut', post, P)
    return encode, offsets, evidence, means, np.log(wu), order


def predict(X, cache):
    """Use X[:,i] as the raw 0/1 answer to A[i], returning columns in T order."""
    encode, offsets, evidence, means, lu, order = cache
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(encode) or not np.all((X == 0.) | (X == 1.)):
        raise ValueError('expected batch x len(A) binary X')
    idx = (X @ encode).astype(np.int64)+offsets
    _, post = _normalize(evidence[idx].sum(axis=1)+lu)
    raw = np.einsum('nu,ngut->ngt', post, means[idx])
    out = raw.reshape(len(X), len(offsets)*means.shape[-1])[:, order]
    return np.clip(out, 0., 1.)


def synthetic():
    """Independent full-grid enumeration and finite differences on a tiny model."""
    rng = np.random.default_rng(906427)
    u, wu = _rule(9, 3.5)
    v, wv = _rule(7)
    key = np.array([[1., -1., 1., -1.], [-1., 1., 1., -1.]])
    data = rng.integers(2, size=(2, 9, 4)).astype(float)
    data[0, :, 0] = 0.
    theta = np.r_[rng.uniform(.1, 1.3, 16), rng.normal(size=8)]
    flat = data.transpose(1, 0, 2).reshape(9, 8)
    i, j, k = np.indices((len(u), len(v), len(v))).reshape(3, -1)
    w = wu[i]*wv[j]*wv[k]
    errors = {}
    for signed, center, tag in [(False, .35, 'style'), (True, .7, 'signed')]:
        args = (data, key, u, v, np.log(wu), np.log(wv), signed, center)
        val, grad = _objective(theta, *args)
        step = 1.e-5
        approx = [(_objective(theta+t, *args)[0]-_objective(theta-t, *args)[0])/(2*step)
                  for t in np.eye(theta.size)*step]
        errors[tag+'_grad'] = float(np.max(np.abs(grad-approx)))
        M = dict(V=_logits(theta, key, u, v, signed), wu=wu, wv=wv)
        a, b, d = theta.reshape(3, 8)
        common = key.ravel()*a if signed else a
        latent = np.repeat(np.column_stack((v[j], v[k])), 4, axis=1)
        prob = expit(d + u[i, None]*common + latent*(b*key.ravel()))

        def weighted(X, ids):
            p = prob[:, ids]
            return w*np.where(X[:, None, :] == 1., p, 1.-p).prod(-1)

        penalty = .5*(((a-center)/.5)**2 + ((b-.7)/.5)**2 + (d/2.5)**2).sum()
        exact = penalty - np.log(weighted(flat, np.arange(8)).sum(axis=1)).sum()
        errors[tag+'_objective'] = float(abs(val-exact))
        mu, K = moments(M)
        ref = w @ prob
        cov = (prob.T*w) @ prob - np.outer(ref, ref) + np.diag(w @ (prob*(1.-prob)))
        errors[tag+'_mean'] = float(np.max(np.abs(mu-ref)))
        errors[tag+'_cov'] = float(np.max(np.abs(K-cov)))
        worst = 0.
        for A in (np.array([4, 0, 2]), np.array([6]), np.array([], int)):
            T = np.array([7, 1, 3])
            X = ((np.arange(2**len(A))[:, None] >> np.arange(len(A))) & 1).astype(float)
            W = weighted(X, A)
            direct = (W @ prob[:, T])/W.sum(axis=1)[:, None]
            worst = max(worst, float(np.max(abs(direct-predict(X, prepare(M, A, T))))))
        errors[tag+'_posterior'] = worst
    return errors
