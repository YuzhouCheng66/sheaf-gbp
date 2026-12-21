"""Independent likelihood check on held-out SARCOS coordinates for coded routing."""
from itertools import combinations
import os
import json
import numpy as np
from real_data import load
from batch_replay import wire,SEED,unpack

def verify(f):
    train,_,test,_=load('sarcos',os.environ['DATA_ROOT'],f)
    eigen,V=np.linalg.eigh(train.T@train/len(train))
    U=V[:,-3:]*np.sqrt(.9*eigen[-3:])
    H=1.-np.sum(U**2,axis=1)
    G=U@U.T+np.diag(H)
    prior=np.linalg.inv(G)
    bases=U.reshape(7,4,3)
    rng=np.random.default_rng(SEED+2*f+1)
    x=test.reshape(-1,7,4)
    h=x+rng.normal(size=x.shape)
    L=rng.normal(size=(*x.shape,4))
    P=.25*np.eye(4)+L@L.swapaxes(-1,-2)/4
    hx=np.einsum('nsij,nsj->nsi',P,x)+np.einsum('nsij,nsj->nsi',
              np.linalg.cholesky(P),rng.normal(size=x.shape))
    stats=[]
    for fn in combinations(range(7),4):
        layout=list(fn)+sorted(set(range(7))-set(fn))
        sl=slice(32)
        info=h[sl].copy()
        info[:,fn]+=hx[sl][:,fn]
        J=np.broadcast_to(prior+np.eye(28),(32,28,28)).copy()
        sensors=np.broadcast_to(np.eye(4),(32,7,4,4)).copy()
        for i in fn:
            block=slice(4*i,4*i+4)
            J[:,block,block]+=P[sl,i]
            sensors[:,i]+=P[sl,i]
        cov=np.linalg.inv(J)
        ref=cov@info.reshape(32,28,1)
        # Model the original likelihood as a direct Gaussian observation
        # with covariance V and observed offset y, not a precision update.
        Z=np.diag(H).reshape(7,4,7,4)
        D=np.stack([Z[i,:,i,:] for i in range(7)])
        noise=np.linalg.inv(sensors)
        y=noise@info[...,None]
        R=np.linalg.inv(D+noise)
        A=bases.swapaxes(1,2)@R
        b=(A@y)[...,0]
        K=A@bases
        cache=bases.swapaxes(1,2)@np.linalg.inv(D+np.eye(4))@bases
        v=K-cache
        ind=np.triu_indices(3)
        W=v[:,:,ind[0],ind[1]]
        base=np.eye(3)+cache.sum(axis=0)
        for bits,coded in [(64,True),(64,False),(32,False)]:
            out,num=wire(b,W,layout,bits,coded)
            err=0.
            for i,Q in out.items():
                M=np.linalg.inv(base+unpack(Q[:,3:]))
                m=M@Q[:,:3,None]
                T=(np.eye(4)-D[i]@R[:,i])@bases[i]
                mean=D[i]@R[:,i]@y[:,i]+T@m
                C=D[i]-D[i]@R[:,i]@D[i]+T@M@T.swapaxes(-1,-2)
                a=slice(i*4,i*4+4)
                err=max(err,float(np.max(abs(C-cov[:,a,a]))),float(np.max(abs(mean-ref[:,a]))))
            assert err<(1.e-9 if bits==64 else 1.e-4)
            stats.append(dict(candidates=fn,bits=bits,coded=coded,bytes=num,max_abs=err))
    return dict(fold=f,items=32,runs=stats,minimum_loading_singular=float(np.min(np.linalg.svd(bases,compute_uv=False))))

if __name__=='__main__':
    print(json.dumps([verify(f) for f in [0,1]],allow_nan=False,indent=2))
