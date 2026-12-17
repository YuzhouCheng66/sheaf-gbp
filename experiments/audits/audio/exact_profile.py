"""Integer profile selection in O(q^2) operations, with no fitted inverse matrices.

The decoder only sees Y and a query function. The audit separately sees true
delays and full pre-fault lag arrays. No acoustic estimator module is imported.
"""
import os
for env in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[env]="1"
import argparse
from collections import Counter,defaultdict
import csv
from fractions import Fraction
from pathlib import Path
import numpy as np

def decode(Y,ask,fixed=False):
    """Return scores modulo translation, query, winning mask and exact losses.

    Inputs are row packets followed by column packets. The coordinator
    receives no latent scores. All branch comparisons are exact integers or
    rationals. Float conversion occurs only on the final returned scores.
    """
    q=Y.shape[1]
    assert q>=3 and Y.shape==(2*q,q) and np.issubdtype(Y.dtype,np.signedinteger)
    limit=max(abs(int(Y.min())),abs(int(Y.max())),1)
    if 128*q**7*limit**2>=2**62:
        raise OverflowError("Scores outside conservative int64 precondition")
    A=Y[:q].astype(np.int64)
    B=Y[q:].T.astype(np.int64)
    d=A-B
    row=d.sum(1)[:,None]
    col=d.sum(0)[None,:]
    S=q*q*d-q*row-q*col+d.sum()
    U=q*q*(A+B)-q*row+q*col-A.sum()-B.sum()
    if not np.any(S):
        return U.ravel()/(2*q*q),(),None,(),()

    # H stores 2q(q-1) times each deletion loss. The preliminary
    # score of just one deletion is needed at a time.
    scale=2*q*(q-1)
    pointwise=S**2
    losses=(q-1)*pointwise.sum()-q*np.r_[pointwise.sum(1),pointwise.sum(0)]
    assert (losses%q**3==0).all()
    H=losses//q**3
    def score(k):
        # q * scale times fitted scores before gauge fixing.
        if k<q:
            x=(q-1)*U-S[k,:]
            x[k,:]-=q*S[k,:]
        else:
            x=(q-1)*U+S[:,k-q,None]
            x[:,k-q]+=q*S[:,k-q]
        x=x-x[0,0]
        assert (x%q==0).all()
        return x//q
    if fixed:
        i,j=0,q+1
    else:
        i0,j0=sorted(range(2*q),key=lambda k:H[k])[:2]
        gap=score(i0)-score(j0)
        i,j=int(gap.argmin()),int(gap.argmax())
        if i==j:
            i,j=0,q+1
    lag=int(ask(i,j))
    b=np.zeros((q,q),dtype=np.int64)
    b.flat[i]=-1
    b.flat[j]=1
    r,c=b.sum(1)[:,None],b.sum(0)[None,:]
    V=q*b+r+c  # 2q times the full covariance applied to b
    T=V-2*r
    F=V-2*c
    G=2*scale+(q-1)*int(V.flat[j]-V.flat[i])+np.r_[(T*T).sum(1),(F*F).sum(0)]

    def at(idx):
        a,d=divmod(idx,q)
        value=(q-1)*U[a,d]
        rvec=value-S[:,d]
        rvec[a]-=q*S[a,d]
        cvec=value+S[a,:]
        cvec[d]+=q*S[a,d]
        return np.r_[rvec,cvec]
    num=at(j)-at(i)
    assert (num%q==0).all()
    R=[scale*lag-int(z) for z in num//q]
    post=tuple(Fraction(int(h)*int(g)+r*r,scale*int(g)) for h,g,r in zip(H,G,R))
    k=min(range(2*q),key=post.__getitem__)
    if k<q:
        weighted=(q-1)*V+T[k,:]
        weighted[k,:]+=q*T[k,:]
    else:
        weighted=(q-1)*V+F[:,k-q,None]
        weighted[:,k-q]+=q*F[:,k-q]
    assert int(weighted.flat[j]-weighted.flat[i])==int(G[k])-2*scale
    z=(score(k)+weighted*(R[k]/int(G[k])))/scale
    return z.ravel(),(i,j),k,tuple(Fraction(int(v),scale) for v in H),post

def direct(Y,pair,lag,k):
    """Direct comparison used only for the synthetic small cases."""
    q=Y.shape[1]
    line=np.arange(q*q).reshape(q,q)
    indices=np.vstack([line,line.T])
    A=np.eye(q*q)[indices]
    A-=A.mean(axis=1,keepdims=True)
    d=Y-Y.mean(axis=1,keepdims=True)
    lhs=np.delete(A,k,axis=0).reshape(-1,q*q)
    rhs=np.delete(d,k,axis=0).ravel()
    if pair:
        b=np.eye(q*q)[pair[1]]-np.eye(q*q)[pair[0]]
        lhs=np.vstack([lhs,b/np.sqrt(2.)])
        rhs=np.r_[rhs,lag/np.sqrt(2.)]
    x=np.linalg.lstsq(lhs,rhs,rcond=None)[0]
    return x,np.sum((lhs@x-rhs)**2)

def examples():
    trials=0
    generator=np.random.default_rng(19534)
    for q in (3,4,5,6,7,8,9,10):
        for _ in range(5):
            Y=generator.integers(-25,26,size=(2*q,q),dtype=np.int64)
            lag=int(generator.integers(-27,28))
            z,pair,k,prior,post=decode(Y,lambda i,j:lag)
            for mask in range(2*q):
                _,initial=direct(Y,(),0,mask)
                fitted,updated=direct(Y,pair,lag,mask)
                assert abs(initial-float(prior[mask]))<1e-7
                assert abs(updated-float(post[mask]))<1e-7
                if mask==k:
                    assert np.ptp(fitted-z)<1e-7
                trials+=1
            # Packet-origin invariance and exact recovery of a whole faulty line.
            test=Y+generator.integers(-11,12,size=(2*q,1))
            z2,*other=decode(test,lambda i,j:lag)
            assert other==[pair,k,prior,post] and np.ptp(z-z2)<1e-8
            truth=generator.integers(-25,26,size=(q,q))
            angular=np.vstack([truth,truth.T])+generator.integers(-11,12,size=(2*q,1))
            for a in range(2*q):
                altered=angular.copy()
                altered[a]+=Y[a]
                recovered=decode(altered,lambda i,j:truth.flat[j]-truth.flat[i])[0]
                assert np.ptp(recovered-truth.ravel())<1e-8
    print("Synthetic full before/after fit checks",trials,"plus gauge and whole-packet cases",flush=True)

def audit(folder):
    with np.load(folder/"audit.npz",allow_pickle=False) as data:
        truth,lag,targets,z,sign=[data[k] for k in ("truth","lag","target","uq","sign")]
    rows=defaultdict(dict)
    with (folder/"perclip.csv").open() as f:
        for r in csv.DictReader(f):
            if r["policy"] in ("profile","random_pair"):
                key=int(r["i"]),r["env"],r["fault"]
                assert r["policy"] not in rows[key]
                rows[key][r["policy"]]=r
    assert len(rows)==4500 and all(len(v)==2 for v in rows.values())
    line=np.arange(25).reshape(5,5)
    ids=np.vstack([line,line.T])
    counts=defaultdict(Counter)
    distinct_min=None
    for key,records in rows.items():
        i,env,fault=key
        m=3*i+("integer","fractional","stress").index(env)
        D=np.zeros((25,25),dtype=np.int64)
        D[np.triu_indices(25,1)]=-lag[m].astype(np.int64)
        D=D-D.T
        Y=D[ids,ids[:,:1]]
        r,c=divmod(int(targets[m]),5)
        a,b=(r,c) if z[m]<.5 else (5+c,r)
        if fault=="joint":
            shift=[12,-12,0,0,0]
        elif fault=="ramp":
            shift=[-8,-4,0,4,8]
        else:
            shift=[int(fault),0,0,0,0]
        # Deliberately do not recenter the injected line at its first point.
        Y[a]+=np.roll(shift,b)*int(sign[m])
        for name,trace in records.items():
            zhat,pair,k,prior,post=decode(Y,lambda i,j:D[j,i],name=="random_pair")
            assert trace["probe"]=="-".join(map(str,pair)),(key,name,pair,trace["probe"])
            err=float(np.ptp(zhat-truth[m]))
            assert abs(float(trace["osc"])-err)<1e-7,(key,name,float(trace["osc"]),err)
            assert int(err<2+1e-7)==int(trace["pass"])
            cnt=counts[name]
            cnt["n"]+=1
            if pair:
                cnt["probed"]+=1
                cnt["posterior_min_tie"]+=int(post.count(post[k])>1)
                unique=sorted(set(post))
                for lo,hi in zip(unique,unique[1:]):
                    gap=hi-lo
                    if distinct_min is None or gap<distinct_min:
                        distinct_min=gap
                assert all(p.denominator<=40*360 for p in post)
    assert distinct_min>=Fraction(1,40*360**2)
    print("Smallest positive within-item posterior gap",distinct_min,float(distinct_min))
    print("Exact integer ranking verified against observed probes, oscillation and success",dict(counts))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parent/"third")
    args=parser.parse_args()
    examples()
    audit(args.data)
