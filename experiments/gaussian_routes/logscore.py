"""Measured response experiment, fixed before evaluation in LOGSCORE.md.

All fits are on training rows. Each of seven tasks is a separate single-output
model. Quantization is simulated exactly by a convolution over source indices.
"""
import json
from math import ceil
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from real_data import load

N, BLOCK = 7, 840
BASE = .05
WIDTHS = range(4, 19)


def features(d):
    x = d.reshape(-1, N, 4)
    u = x[:, :, :3]
    t = np.tanh(u / 3.)
    z = np.concatenate([t, t*t, t*np.roll(t, 1, axis=2)], axis=2)
    c = 1. / (1.+u*u)
    v = np.concatenate([c, 1.-c], axis=2)
    return u, z, v, x[:, :, 3]


def matrix(z):
    return np.column_stack([np.ones(len(z)), z.reshape(len(z), -1)])


def score(y, m, j):
    return .5*(np.log(2.*np.pi)-np.log(j)+j*(y-m)**2)


def ridge(u, y, ut, yt):
    a, b = matrix(u), matrix(ut)
    weights = np.linalg.solve(a.T@a + np.eye(a.shape[1]), a.T@y)
    variance = np.mean((a@weights-y)**2, axis=0)
    pred = b@weights
    return np.stack([score(yt,pred,1./variance).mean(axis=0),
                     ((yt-pred)**2).mean(axis=0)], axis=1)


def fit(z, v, y):
    # Penalty is on the average loss. Both designs include an intercept.
    a, b = matrix(z), matrix(v)
    p, q = a.shape[1], b.shape[1]
    init = np.zeros(p+q)
    init[p] = 1.
    reg = 1.e-5

    def f(w):
        h = a@w[:p]
        j = BASE + b@w[p:]
        m = h/j
        loss = .5*np.mean(-np.log(j) + (y-m)**2*j)
        grad = np.concatenate([a.T@(m-y), .5*(b.T@(y*y-m*m-1./j))])
        return loss+.5*reg*(w@w), grad/len(y)+reg*w

    opt = minimize(f, init, jac=True, method='L-BFGS-B',
                   bounds=[(None,None)]*p + [(0.,None)]*q,
                   options=dict(ftol=1.e-11, gtol=1.e-7, maxiter=2400))
    assert opt.success, opt.message
    a, b = opt.x[:p], opt.x[p:]
    return (a[0], a[1:].reshape(N,-1), BASE+b[0], b[1:].reshape(N,-1),
            dict(iterations=int(opt.nit), objective=float(opt.fun)))


def inputs(fit0, z, v):
    h0, ah, j0, aj, info = fit0
    # Intercepts, model and per-site offsets are public.
    h = (z*ah).sum(axis=2)
    j = (v*aj).sum(axis=2)
    # Tighten box ranges for squares and nonnegative precision features.
    lower = -abs(ah).sum(axis=1) + np.maximum(0., ah[:,3:6]).sum(axis=1)
    upper = abs(ah).sum(axis=1) + np.minimum(0., ah[:,3:6]).sum(axis=1)
    jlow = np.minimum(aj[:,:3],aj[:,3:]).sum(axis=1)
    jhigh = np.maximum(aj[:,:3],aj[:,3:]).sum(axis=1)
    rh, rj = (upper-lower).max(), (jhigh-jlow).max()
    assert rh > 0 and rj > 0 and j0 >= BASE
    assert ((h>=lower-1.e-12)&(h<=upper+1.e-12)).all()
    assert ((j>=jlow-1.e-12)&(j<=jhigh+1.e-12)).all()
    info.update(rh=float(rh), rj=float(rj), min_prior=float(j0+jlow.sum()))
    return h0+lower.sum(), h-lower, rh, j0+jlow.sum(), j-jlow, rj


def convolution(f):
    v = np.ones((len(f),1))
    for x in f.T:
        a = v*x[:,None]
        v = np.pad(v-a, ((0,0),(0,1))) + np.pad(a, ((0,0),(1,0)))
    assert v.min() >= -1.e-13 and np.allclose(v.sum(axis=1),1.,atol=1.e-14,rtol=0.)
    return v


def prices(b):
    width = (6*((1<<b)-1)).bit_length()
    results = {}
    for nt in (1,7):
        size = 16+ceil(2*width*(BLOCK//nt)/8)
        results[str(nt)] = dict(total=8*size*12*nt/BLOCK,
                                peak=8*size*min(nt,2)/BLOCK)
    return results

def metrics(data,y,b):
    h0,h,rh,j0,j,rj = data
    H, J = h0+h.sum(axis=1), j0+j.sum(axis=1)
    M = H/J
    original = score(y,M,J)
    levels = (1<<b)-1
    dh, dj = rh/levels, rj/levels
    uh, uj = np.clip(h/dh,0,levels), np.clip(j/dj,0,levels)
    ih, ij = np.floor(uh), np.floor(uj)
    fh, fj = uh-ih, uj-ij
    vh = dh**2*(fh*(1.-fh)).sum(axis=1)
    jf = j0+dj*ij.sum(axis=1)
    weights = convolution(fj)
    joint = jf[:,None]+dj*np.arange(N+1)
    def avg(x):
        return (x*weights).sum(axis=1)
    assert np.max(abs(avg(joint)-J)) < 1.e-10
    # Conditional on aggregate precision, information variance is unchanged.
    a = joint/J[:,None]-1.
    dm = H[:,None]/joint-M[:,None]
    cov = vh[:,None]/joint**2
    kl = .5*avg(a-np.log1p(a)+joint*(dm**2+cov))
    actual = avg(score(y[:,None],H[:,None]/joint,joint)+.5*joint*cov)-original
    err = float(abs(actual-kl).max())
    assert err < 1.e-9, err
    assert kl.min() >= 0
    ms = avg((H[:,None]/joint-y[:,None])**2+cov)
    out = dict(random=[float(x.mean()) for x in (kl,actual,kl,ms)],
               max_identity_error=err, width=b, prices=prices(b))
    hnear = h0+dh*np.rint(uh).sum(axis=1)
    jnear = j0+dj*np.rint(uj).sum(axis=1)
    for name,m,p in [('near',hnear/jnear,jnear),
                     ('safe',hnear/(jf+.5*N*dj),jf-min(dj,.5*j0))]:
        a = p/J-1.
        k = .5*(a-np.log1p(a)+p*(m-M)**2)
        raw = score(y,m,p)-original
        bad = (p>J)|((p==J)&(m!=M))
        if name == 'safe':
            assert not bad.any() and p.min()>0 and np.all(p<J)
        worst = None
        if not bad.any():
            assert np.all(p<J)
            w = .5*(np.log(J/p)+J*p/(J-p)*(m-M)**2)
            assert np.all(w+1.e-10>=raw) and np.all(w+1.e-10>=k)
            worst = float(w.mean())
        out[name] = [float(k.mean()), float(raw.mean()), worst, float(((m-y)**2).mean())]
        if name=='near':
            out['infinite_rows'] = int(bad.sum())
    oracle_j = j0+dj*np.floor((J-j0)/dj)
    out['oracle'] = float(.5*np.log(J/oracle_j).mean())
    assert 0<=out['oracle']<=out['safe'][2]+1.e-10
    return out

def run(fold):
    train, _, test, _ = load('sarcos',os.environ['DATA_ROOT'],fold)
    u,z,v,y = features(train)
    ut,zt,vt,yt = features(test)
    linear = ridge(u,y,ut,yt)
    expanded = ridge(z,y,zt,yt)
    models = []
    for t in range(N):
        f = fit(z,v,y[:,t])
        data = inputs(f,zt,vt)
        h0,h,_,j0,j,_ = data
        J = j0+j.sum(axis=1)
        M = (h0+h.sum(axis=1))/J
        pred = yt[:,t]
        base = [float(score(pred,M,J).mean()),float(((pred-M)**2).mean())]
        table = [metrics(data,pred,b) for b in WIDTHS]
        models.append(dict(target=t,fit=f[-1],linear=linear[t].tolist(),
                           expanded=expanded[t].tolist(),base=base,rows=table))
        print(fold,t,base,linear[t],expanded[t],f[-1],flush=True)
    return dict(fold=fold,n=len(test),train=len(train),models=models)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit("Enable assertions")
    out = [run(f) for f in (0,1)]
    Path('logscore.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
