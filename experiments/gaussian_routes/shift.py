"""Robust prediction with the packet prices of LOGSCORE.md. See SHIFT.md."""
import json
import os
from pathlib import Path

import numpy as np

from logscore import N, WIDTHS, features, fit, inputs, load, score


def tilted(a,b,rho):
    # Standardize the log density ratio and absorb its scale into tilt t.
    s = np.maximum(abs(a),abs(b))
    nonzero = s>0.
    x = a/np.where(nonzero,s,1.)
    y = b/np.where(nonzero,s,1.)
    def shift(t):
        d = 1.-2.*x*t
        v = 1./d
        m = t*y*v
        return v,m,.5*(m*m+v-1.-np.log(v))
    lo = np.zeros_like(s)
    hi = np.minimum(100.,.49999999/np.maximum(x,1.e-9))
    assert (shift(hi)[2][nonzero]>=rho).all()
    for _ in range(53):
        t = .5*(lo+hi)
        grow = shift(t)[2]<rho
        lo,hi = np.where(grow,t,lo),np.where(grow,hi,t)
    v,m,d = shift(.5*(lo+hi))
    assert np.max(abs(d[nonzero]-rho)) < 1.e-10
    change = a*(v-1.+m*m)+b*m
    assert (change>=-1.e-12).all()
    return float(change.mean())


def envelope(y,M,J,hc,jc,prior,dh,dj):
    # Enlarge the posterior parameter set to a product rectangle.
    l = np.maximum(prior, jc-.5*N*dj)
    u = jc+.5*N*dj
    a,b = hc-.5*N*dh,hc+.5*N*dh
    left,right = np.minimum(a/l,a/u),np.maximum(b/l,b/u)
    assert ((J>=l-1.e-10)&(J<=u+1.e-10)).all()
    assert ((M>=left-1.e-10)&(M<=right+1.e-10)).all()
    cert = np.log1p((right-left)*np.sqrt(u/(2.*np.pi))+
                    np.log(u/l)/np.sqrt(2.*np.pi*np.e))
    # Best rectangular fit to the observed label.
    err = y-np.clip(y,left,right)
    py = np.clip(1./np.maximum(err**2,1.e-100),l,u)
    raw = cert+score(err,0.,py)-score(y,M,J)
    # Sup over the actual target-to-envelope ratio, not the enclosing bound.
    d = np.minimum(M-left,right-M)
    r = np.clip(2./(np.sqrt(d*d+4./J)+d),u**(-.5),l**(-.5))
    p = 1./(r*r)
    mid = .5*np.log(J/u)
    tail = .5*(np.log(J/p)-J*(r+d)**2+p*r*r)
    worst = cert+np.maximum(mid,tail)
    assert (worst>=-1.e-11).all() and (worst<=cert+1.e-10).all()
    assert (raw<=worst+1.e-10).all()
    return [float(x.mean()) for x in (worst,cert,raw)]


def evaluate(data,y,b):
    h0,h,rh,j0,j,rj = data
    H, J = h0+h.sum(axis=1), j0+j.sum(axis=1)
    M = H/J
    m = (1<<b)-1
    dh,dj = rh/m,rj/m
    hc = h0+dh*np.rint(np.clip(h/dh,0,m)).sum(axis=1)
    jc = j0+dj*np.rint(np.clip(j/dj,0,m)).sum(axis=1)
    mc = hc/jc
    a = .5*(jc/J-1.)
    w = jc*(M-mc)/np.sqrt(J)
    k = float(.5*np.mean(2.*a-np.log1p(2.*a)+jc*(M-mc)**2))
    radii = [2.**(-2*b),2.**(-b),.01,1.]
    levels = [k+tilted(a,w,r) for r in radii]
    nml = envelope(y,M,J,hc,jc,j0,dh,dj)
    return dict(width=b,nominal=k,radii=radii,robust=levels,nml=nml)


def run(fold):
    train,_,test,_ = load('sarcos',os.environ['DATA_ROOT'],fold)
    _,z,v,y = features(train)
    _,zt,vt,yt = features(test)
    models = []
    for t in range(N):
        f = fit(z,v,y[:,t])
        data = inputs(f,zt,vt)
        table = [evaluate(data,yt[:,t],b) for b in WIDTHS]
        models.append(dict(target=t,fit=f[-1],rows=table))
        print(fold,t,table[-1],flush=True)
    return dict(fold=fold,n=len(test),train=len(train),models=models)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit("Enable assertions")
    out = [run(f) for f in (0,1)]
    Path('shift.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
