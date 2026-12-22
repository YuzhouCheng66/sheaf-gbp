"""Per-receiver risk of two explicit one-bit algorithms. See EQUAL_RISK.md."""
import json
from math import ceil
import os
from pathlib import Path
import numpy as np
import logscore as fit
from check_coin_cycle import certificate

N = 7
WIDTHS = tuple(range(6,49,2))
BLOCKS = (0,1,120,840)


def prices(a):
    """Each directed packet jointly encodes the two scalar fields."""
    w = a//2
    slots = certificate(N)
    def card(k,b):
        return 1+k*((1<<b)-1)
    def bits(alphabet):
        return (alphabet**2-1).bit_length()
    def charge(z,b):
        return z if not b else (128+8*((b*z+7)//8))/b
    def one(block):
        ring = sum(charge(bits(card(k,w)),block)
                   for _,_,k in slots[0]+slots[1])
        tree = [charge(bits(card(k,w)*card(k,a)),block) for k in range(N)]
        edge = [0]+[tree[k]+tree[N-k] for k in range(1,N)]
        best = [0,0]
        for s in range(2,N+1):
            best.append(min(best[k]+best[s-k]+edge[k] for k in range(1,s)))
        return dict(cycle=ring,path=sum(edge),tree=best[-1])
    return {str(b):one(b) for b in BLOCKS}


def digits(x,r):
    """Long divide the *ratio* before discarding any source digits."""
    u,v = float(r).as_integer_ratio()
    def one(t):
        p,q = float(t).as_integer_ratio()
        z,rem = divmod((p*v)<<96,q*u)
        if z==1<<96 and rem==0:
            return (1<<48)-1,(1<<48)-1,1.
        assert 0<=z<1<<96
        return z>>48,z%2**48,rem/(q*u)
    return tuple(np.array(t).reshape(x.shape) for t in zip(*(one(b) for b in x.flat)))


def errors(parts,r,a,precision):
    h,l,tail = parts
    t = 1<<(a//2)
    X = h>>(48-a)
    shift = 48-2*a
    if shift>=0:
        Y = (h>>shift)%2**a
        frac = ((h%2**shift)+(l+tail)*2.**-48)*2.**(-shift)
    else:
        Y = (h%2**(48-a))*(1<<(-shift))+(l>>(48+shift))
        frac = (l%2**(48+shift)+tail)*2.**(-48-shift)
    assert (X<2**a).all() and (Y<2**a).all() and (frac<=1).all()
    remote = lambda value: value.sum(axis=1,keepdims=True)-value
    step = r*2.**(-2*a)
    bias = (-remote(frac)+(-1 if precision else (N-1)/2))*step
    # With own contribution removed the A role at j has no Y_j.
    # A_j has coefficient 1 on Y_0 (j>0) and -1 on preceding nonzero X.
    # B is the complement. Quantization errors are bias +/- amplitude.
    prefix = np.array([[int(0<k<j) for j in range(N)] for k in range(N)])
    source = np.arange(N)>0
    def first(x,y):
        return y[:,:1]*source-x@prefix
    out = {}
    hi,lo = Y//t,Y%t
    for name in ('tree','cycle'):
        if name=='tree':
            amp = t*remote(hi)-remote(lo)
            center = (t-1)*(N-1)
        else:
            amp = t*(2*first(X//t,hi)-remote(hi))-(2*first(X%t,lo)-remote(lo))
            center = (t-1)*(2*(source.astype(int)-prefix.sum(axis=0))-(N-1))
        offset = center*((t-1)/2)
        out[name]=amp*step
        out[name+'_center']=(amp-offset)*step
    return bias,out


def stable(t):
    small = abs(t)<.001
    value = t-np.log1p(t)
    u = t[small]
    value[small] = u*u*(.5+u*(-1/3+u*(.25+u*(-.2+u/6))))
    return value


def risk(H,J,y,bh,bj,dh,dj):
    if (J+bj-abs(dj)<=0).any():
        return None
    m = H/J
    def branch(sign):
        ej,eh = bj+sign*dj,bh+sign*dh
        return .5*(stable(ej/J)+(eh-m*ej)**2/(J+ej))
    kl = .5*(branch(1)+branch(-1))
    gap = -bj
    lin = m*bj-bh
    assert (gap>0).all()
    c = kl+.5*gap/J
    worst = c+.5*lin**2/gap
    observed = c+lin*(y-m)-.5*gap*(y-m)**2
    assert (worst>=kl).all() and (worst+1.e-30>=observed).all()
    return [float(z.mean()) for z in (kl,worst,observed)]


def metrics(d,y):
    h0,h,rh,j0,j,rj = d
    H,J = (h0+h.sum(axis=1))[:,None],(j0+j.sum(axis=1))[:,None]
    hp,jp = digits(h,rh),digits(j,rj)
    rows=[]
    for a in WIDTHS:
        bh,sh=errors(hp,rh,a,False)
        bj,sj=errors(jp,rj,a,True)
        rows.append(dict(a=a,scores={k:risk(H,J,y[:,None],bh,bj,sh[k],sj[k]) for k in sh}))
    return rows


def run(fold):
    train,_,test,_=fit.load('sarcos',os.environ['DATA_ROOT'],fold)
    _,z,v,y=fit.features(train)
    _,zt,vt,yt=fit.features(test)
    models=[]
    for target in range(N):
        f=fit.fit(z,v,y[:,target])
        d=fit.inputs(f,zt,vt)
        rows=metrics(d,yt[:,target])
        print(fold,target,rows[0],rows[-1],flush=True)
        models.append(dict(target=target,fit=f[-1],rows=rows))
    return dict(fold=fold,n=len(test),train=len(train),models=models)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit("Enable assertions")
    out=dict(prices={str(a):prices(a) for a in WIDTHS},runs=[run(i) for i in (0,1)])
    Path('equal.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
