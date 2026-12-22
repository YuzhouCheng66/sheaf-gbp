"""Paired energy decomposition on a fixed evaluation panel."""
import json
from collections import Counter
from pathlib import Path
import numpy as np

import continuous as c

NODES=32
DRAWS=256


def distance(P,Q):
    m,V=P
    n,W=Q
    # E[ES(N(0,2V),0)] = (sqrt(2)-1) E||N(0,V)||.
    def zero(A):
        return c.energy(np.zeros_like(m),np.zeros_like(m),A,NODES)/(1-2**(-.5))
    return c.energy(n,m,V+W,NODES)+2**(-.5)*(zero(V+W)-zero(V)-zero(W))


def compare(A,B,Q,labels):
    G=[];D=[];U=[];T=[]
    for st,n,a,b,q in zip((0,3),c.SIZES,A,B,Q):
        y=labels[:,st:st+n]
        G.append(distance(b,q)-distance(a,q))
        D.append(distance(a,b))
        dm=a[0]-b[0]
        dL=np.linalg.cholesky(a[1])-np.linalg.cholesky(b[1])
        U.append(np.sqrt((dm**2).sum(axis=1)+(dL**2).sum(axis=(1,2))))
        T.append(c.energy(y,*b)-c.energy(y,*a))
    g,d,u,t=[np.average(x,weights=c.SIZES,axis=0) for x in (G,D,U,T)]
    r=t-g
    assert d.min()>-1.e-10 and np.all(abs(r)<=2*u+1.e-9)
    assert np.all(abs(r[u==0])<1.e-10)
    importance=0.
    if u.sum():
        w=u/u.sum()
        z=w>0
        contribution=r[z]/(len(w)*w[z])
        assert abs(np.dot(w[z],contribution)-r.mean())<1.e-10
        importance=np.sqrt(np.dot(w[z],(contribution-r.mean())**2)/DRAWS)
    multiplier=2*np.sqrt(2*np.log(40)/DRAWS)
    return dict(g=g.mean(),d=max(0.,float(d.mean())),u=u.mean(),maximum=u.max(),
                actual=t.mean(),residual=r.mean(),largest_excess=max(0.,float((abs(r)-2*u).max())),
                importance_radius=multiplier*u.mean(),uniform_radius=multiplier*u.max(),
                importance_sd=importance,correction_sd=r.std()/np.sqrt(DRAWS),
                raw_sd=t.std()/np.sqrt(DRAWS))


def torque(pairs,models):
    return [(mu@m['torque'].T,m['torque']@V@m['torque'].T+m['noise']*np.eye(n))
            for (mu,V),m,n in zip(pairs,models,c.SIZES)]


def run(fold):
    train,valid,test,_=c.load('sarcos',c.os.environ['DATA_ROOT'],fold)
    models,rho=c.fit(train)
    va=c.obs(valid,782200+fold)
    te=c.obs(test,781200+fold)
    V=c.pair(va,models)
    X=c.pair(te,models)
    results=[]
    for rank in (1,2,3):
        D,L=c.maps(rho,rank)
        av,pv=c.exact(V,D,L)
        _,pt=c.exact(X,D,L)
        Q=torque([c.unpack(x) for x in pt],models)
        forecasts=[]
        for rot,project in ((False,False),(True,False),(True,True)):
            r=rank if project else 3
            b,_,_=c.rates(90,rot,r)
            counts=Counter()
            joint=[c.prior(c.reduce(x,n,rot,k,c.scales(v[:,1:]),counts),D,counts)
                   for x,n,k,v in zip(X,c.SIZES,b,V)]
            msg=[c.quant(c.cavity(p,r),c.scales(c.cavity(q,r)),b[-1],counts)
                 for p,q in zip(joint,av)]
            pred=[]
            for p,m,k,s in zip(joint,msg[::-1],b,pv):
                mu,A=c.unpack(c.quant(c.output(p,m,r,L,counts),c.scales(s),k,counts))
                pred.append((mu,c.spectral(A,1.e-8,counts)))
            forecasts.append(torque(pred,models))
        for start,end in ((0,1),(1,2),(0,2)):
            out=compare(forecasts[end],forecasts[start],Q,te[2])
            print(fold,rank,start,end,out['g'],out['actual'],out['residual'],flush=True)
            results.append(dict(fold=fold,rank=rank,start=start,end=end,**out))
    return results


if __name__=='__main__':
    Path('transfer.json').write_text(json.dumps(run(0)+run(1),indent=2,allow_nan=False)+'\n')
