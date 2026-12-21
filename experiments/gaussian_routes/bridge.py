"""Two coupled Gaussian regions. See BRIDGE.md for the predictions."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from bandwidth import schedule

SIZES=(7,6)
FRAMES=84*64
I=np.eye(3)
rng=np.random.default_rng(284786)
Q=[np.linalg.qr(rng.normal(size=(3,3)))[0] for n in SIZES]
ij=np.triu_indices(3)
raw=[rng.uniform(-1,1,(FRAMES,n,9))*np.array([.25]*3+[.03125]*6) for n in SIZES]


def quant(x,r,b):
    assert (abs(x)<=r).all() and 1<=b<=42
    count=1<<b
    code=np.minimum(np.floor((x/r+1)*(.5*count)),count-1).astype(np.int64)
    return ((2*code+1-count)/count)*r


def region(v,n):
    K=np.empty((FRAMES,3,3))
    K[:,ij[0],ij[1]]=K[:,ij[1],ij[0]]=v[:,3:]
    return v[:,:3,None],(1.4+.25*n)*I+K


def reduce(z,n,b,method):
    # b includes guards. Every partial sum can use b bits per coordinate.
    values=quant(z,np.array([.25]*3+[.03125]*6),b-3)
    plans=schedule(n)[method]
    assert FRAMES%len(plans)==0
    loads=Counter(e for t in plans for e in t)
    assert len(set(loads.values()))==1
    price=max(loads.values())*9*b/len(plans)
    totals=[]
    for t,x in zip(plans,np.split(values,len(plans))):
        order=[0]
        parent={}
        for a in order:
            for u,v in t:
                if a in (u,v) and u+v-a not in order:
                    parent[u+v-a]=a
                    order.append(u+v-a)
        y=x.copy()
        for a in reversed(order[1:]):
            y[:,parent[a]]+=y[:,a]
        totals.append(y[:,0])
    got=np.concatenate(totals)
    assert np.array_equal(got,values.sum(axis=1))
    return region(got,n),price


def send(pair,q,s,b=None):
    g,K=pair
    B=q[:,:s]
    M=np.linalg.inv(K)
    m=B.T@M@g
    a=B.T@M@B
    if b is not None:
        m=quant(m,2.,b)
        a=quant((a+a.swapaxes(1,2))*.5,.5,b)
    return m,a


def add(pair,msg,q,s,n,b=None):
    g,K=pair
    u,A=msg
    C=.8*q[:,:s]
    g=g+C@u[:,:s]
    K=K-C@A[:,:s,:s]@C.T
    if b is not None:
        # common regional posterior is broadcast down the very same trees
        g=quant(g,4.,b)
        base=(1.4+.25*n)*I
        K=base+quant((K+K.swapaxes(1,2))*.5-base,1.,b)
    M=np.linalg.inv(K)
    return M@g,M,K


def joint(pairs,s):
    off=-.8*Q[0][:,:s]@Q[1][:,:s].T
    K=np.zeros((FRAMES,6,6))
    K[:,:3,:3],K[:,3:,3:]=[p[1] for p in pairs]
    K[:,:3,3:],K[:,3:,:3]=off,off.T
    M=np.linalg.inv(K)
    mu=M@np.concatenate([p[0] for p in pairs],axis=1)
    return [(mu[:,i:i+3],M[:,i:i+3,i:i+3]) for i in [0,3]]


def score(pred,target):
    mu,M,K=pred
    ref,C=target
    L=np.linalg.cholesky(C)
    err=np.linalg.eigvalsh(L.swapaxes(1,2)@(K-np.linalg.inv(C))@L)
    assert err.min()>-1
    d=mu-ref
    kl=(err-np.log1p(err)).sum(axis=1)+(d.swapaxes(1,2)@K@d)[:,0,0]
    return np.mean(kl)/2


def run():
    exact=[region(z.sum(axis=1),n) for z,n in zip(raw,SIZES)]
    out=[]
    for s in (1,2,3):
        ref=joint(exact,s)
        bridge=[send(p,q,s) for p,q in zip(exact,Q)]
        direct=[add(p,m,q,s,n) for p,m,q,n in zip(exact,bridge[::-1],Q,SIZES)]
        delta=max(float(abs(y-x).max()) for a,b in zip(direct,ref) for y,x in zip(a,b))
        assert delta<1.e-12
        for method in ['path','radius2']:
            for mode in ['full','project']:
                rank=3 if mode=='full' else s
                d=rank*(rank+3)//2
                rows=[]
                for F in range(54,127,9):
                    # At most 42 bits are needed on the best bridge in this grid.
                    w=min(42,F//d)
                    bs=[F//9 if method=='path' else 2*n*F//(9*(n-1)) for n in SIZES]
                    inputs,peaks=zip(*(reduce(z,n,b,method) for z,n,b in zip(raw,SIZES,bs)))
                    assert max(*peaks,w*d)<=F
                    msgs=[send(p,q,rank,w) for p,q in zip(inputs,Q)]
                    pred=[add(p,m,q,s,n,b) for p,m,q,n,b in zip(inputs,msgs[::-1],Q,SIZES,bs)]
                    kl=[score(y,x) for y,x in zip(pred,ref)]
                    bits=sum(18*(n-1)*b for n,b in zip(SIZES,bs))+2*d*w
                    rows.append(dict(F=F,widths=bs+[w],peaks=list(peaks)+[w*d],bits=bits,
                                     KL=kl,avg=float(np.average(kl,weights=SIZES))))
                out.append(dict(s=s,method=method,mode=mode,direct=delta,rows=rows))
                print(s,method,mode,rows[-1]['avg'],flush=True)
    return dict(frames=FRAMES,cases=out)


if __name__=='__main__':
    Path('bridge.json').write_text(json.dumps(run(),allow_nan=False,indent=2)+'\n')
