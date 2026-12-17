"""Deterministic partial score protocols. All exact routines take integer representatives.
No part of an estimator sees labels or clean scores except through a charged oracle."""
from functools import lru_cache
from itertools import combinations
from collections import Counter
import numpy as np

def plane(q,d):
    # d parallel classes over an odd prime field, vertical then slopes 0..d-2
    assert q>=3 and all(q%a for a in range(2,q)) and d<=q+1
    return np.array([[i*q+j for j in range(q)] for i in range(q)]+[
        [q*i+(a*i+b)%q for i in range(q)] for a in range(d-1) for b in range(q)],int)

def star():
    edges=list(combinations(range(5),2))
    return np.array([[j for j,e in enumerate(edges) if i in e] for i in range(5)])

def layout(k,t,static=False):
    if k==10:
        assert t==1
        if static:
            # Repeat a different triple cover in the fallback anchor design instead.
            raise ValueError('No static affine design for 10')
        return star()
    return plane(int(k**.5),2*t+1 if static else t+1)

def relative(y):
    return y-y[...,:1]

def exact_list(S,y,t):
    """Affine-net decoder, or leave-one-out propagation for the ten-item star."""
    if S.shape==(5,4):return star_list(S,y)
    m,q=S.shape
    candidates=[]
    for c in range(m//q):
        block=S[c*q:(c+1)*q]; B=y[c*q:(c+1)*q]
        others=np.r_[:c*q,(c+1)*q:m]
        # each foreign class visits each line once
        line,transverse=alignment(q,m,c)
        shifts=y[others[:,None],transverse]-B[np.arange(q),line]
        offsets=shifts-shifts[:,[0]]
        shifts=np.partition(offsets,len(others)//2,axis=0)[len(others)//2]
        v=np.empty(q*q,dtype=y.dtype);v[block]=B+shifts[:,None]
        v=relative(v)
        if (np.ptp(y-v[S],axis=1)!=0).sum()<=t and not any(np.array_equal(v,z) for z in candidates):
            candidates.append(v)
    return candidates

@lru_cache(None)
def alignment(q,m,c):
    S=plane(q,m//q)
    C=S[c*q:(c+1)*q]
    O=np.delete(S,np.s_[c*q:(c+1)*q],axis=0)
    f=O[:,None,None,:]==C[None,:,:,None]
    assert (f.sum((2,3))==1).all()
    return f.any(3).argmax(2),f.any(2).argmax(2)

def star_list(S,y):
    out=[]
    for bad in range(len(S)):
        ref=int(bad==0)
        v=np.zeros(10,dtype=y.dtype)
        v[S[ref]]=y[ref]
        for k in range(5):
            if k in (ref,bad):continue
            common=next(z for z in S[k] if z in S[ref])
            v[S[k]]=y[k]+v[common]-y[k,list(S[k]).index(common)]
        v=relative(v)
        if (np.ptp(y-v[S],axis=1)!=0).sum()<=1 and not any(np.array_equal(v,z) for z in out):
            out.append(v)
    return out

def audited(S,y,t,oracle,head=None,solver=None):
    C=exact_list(S,y,t) if solver is None else solver(S,y,t)
    if not C:raise ArithmeticError('Inconsistent with fault budget')
    if len(C)==1 or (head and len({head(x) for x in C})==1):return C[0]
    diff=C[-1]-C[0]
    u=int(np.flatnonzero(diff!=np.median(diff))[0])
    a=int(u==0)
    U=np.array([[u,a]]*t)
    fresh=oracle(U)
    def feasible(x):
        return (np.ptp(y-x[S],axis=1)!=0).sum()+(np.ptp(fresh-x[U],axis=1)!=0).sum()<=t
    winners=[x for x in C if feasible(x)]
    assert len(winners)==1
    return winners[0]

def anchor_sets(k,r):
    return [np.r_[0,i:min(k,i+r-1)] for i in range(1,k,r-1)]

def replicate(groups,t,oracle,absolute=False):
    # Global t budget. One possible ambiguous block. A binary audit compares
    # two surviving vectors in a single disputed component.
    packets=[s for s in groups for _ in range(t+1)]
    raw=oracle(packets)
    hist=[Counter(tuple(row.tolist()) for row in raw[i:i+t+1]) for i in range(0,len(raw),t+1)]
    D=sum(t+1-max(cnt.values()) for cnt in hist)
    assert D<=t
    x=np.zeros(1+max(int(max(s)) for s in groups),dtype=np.int64)
    for s,cnt in zip(groups,hist):
        other=D-(t+1-max(cnt.values()))
        weights={y:n-other for y,n in cnt.items() if n>other}
        while len(weights)>1:
            a,b=list(weights)[:2];j=next(j for j,(u,v) in enumerate(zip(a,b)) if u!=v)
            val=oracle([np.array([s[j]]) if absolute else np.array([s[0],s[j]])])[0][-1]
            weights={z:w-int(z[j]!=val) for z,w in weights.items() if w>int(z[j]!=val)}
        x[s]=next(iter(weights))
    return relative(x)

def fit(S,y,w=None):
    k=int(S.max())+1
    if w is None:return design(tuple(map(tuple,S)),k)[0]@y.flatten()
    R=np.eye(k)[S]; R-=R.mean(1,keepdims=True)
    RT=(R*w[:,None,None]).reshape(-1,k).T
    return np.linalg.solve(RT@R.reshape(-1,k)+1./k, RT@y.flatten())

@lru_cache(128)
def design(idx,k):
    S=np.array(idx)
    R=np.eye(k)[S];R-=R.mean(1,keepdims=True)
    A=R.reshape(-1,k);W=np.linalg.solve(A.T@A+1./k,A.T)
    assert np.allclose(W@A,np.eye(k)-1./k,atol=1.e-8)
    return W,A

def robust(S,y):
    # Huber IRLS on block RMS. One code unit is a 1/128 logit.
    x=fit(S,y)
    for _ in range(10):
        e=y-x[S];e-=e.mean(1,keepdims=True)
        w=1./np.maximum(1.,np.sqrt(np.mean(e*e,axis=1)))
        x=fit(S,y,w)
    return x

@lru_cache(24)
def modes(idx,t):
    S=np.array(idx);k=int(S.max())+1
    rows=[];trans=[];valid=[]
    for drop in combinations(range(len(S)),t):
        keep=np.delete(np.arange(len(S)),drop)
        T=S[keep]
        W,A=design(tuple(map(tuple,T)),k)
        rows.append(keep)
        trans.append(W)
        valid.append(A)
    return np.array(rows),np.asarray(trans),np.asarray(valid)

def gaussian_candidates(S,y,t,trim=False):
    # Re-solve the ordinary Gaussian model with every possible t-packet removal.
    rows,W,A=modes(tuple(map(tuple,S)),t)
    z=y[rows].astype(float);z-=z.mean(axis=2,keepdims=True)
    z=z.reshape(len(rows),-1,1)
    x=W@z
    err=np.sum((A@x-z)**2,axis=(1,2))
    if trim:return x[err.argmin(),:,0]
    v=np.rint(relative(x[err<1e-8,:,0])).astype(np.int64)
    return list(np.unique(v,axis=0))

def decode(name,k,t,oracle):
    S=layout(k,t);r=S.shape[1]
    if name=='anchor':
        return replicate(anchor_sets(k,r),t,oracle)
    if name=='absolute':
        return replicate([np.arange(i,min(k,i+r)) for i in range(0,k,r)],t,oracle,True)
    if name=='direct':
        return np.concatenate(oracle([np.arange(i,min(k,i+r)) for i in range(0,k,r)]))
    if name=='static':
        if k==10:
            sets=anchor_sets(k,r)
            y=oracle([s for s in sets for _ in range(2*t+1)])
            x=np.zeros(k,np.int64)
            for j,s in enumerate(sets):
                x[s]=np.median(y[(2*t+1)*j:(2*t+1)*(j+1)],axis=0)
            return x
        S=layout(k,t,True)
    y=np.asarray(oracle(S))
    if name=='gbp':return fit(S,y)
    if name=='huber':return robust(S,y)
    if name=='trim':return gaussian_candidates(S,y,t,True)
    if name=='static':return exact_list(S,y,t)[0]
    if name=='matched':return audited(S,y,t,oracle,solver=gaussian_candidates)
    if name=='audit':return audited(S,y,t,oracle)
    if name=='top':
        def head(x):
            v=np.argsort(-x,kind='stable')
            return tuple(sorted(v[:2])) if k==10 else tuple(v[:10])
        return audited(S,y,t,oracle,head=head)
    raise ValueError(name)
