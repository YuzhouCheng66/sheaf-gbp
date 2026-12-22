"""Continuous private precision on real SARCOS inputs. See CONTINUOUS.md."""
import os,json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from field_bridge import fit,SIZES,load
from energy import energy

FRAMES=120
I=np.eye(3)
UP=np.triu_indices(3)


def obs(X,seed):
    X=X.reshape(-1,7,4)
    rng=np.random.default_rng(seed)
    G=rng.standard_normal((len(X),7,3,3))
    R=.01*I+.025*(G@G.swapaxes(-2,-1))
    eps=(np.linalg.cholesky(R)@rng.standard_normal((len(X),7,3,1)))[...,0]
    return X[:,:,:3]+eps,R,X[:,:,3]


def pair(data,models):
    x,R,_=data
    reg=[]
    for a,n,m in zip((0,3),SIZES,models):
        W=m['kin']
        A=W.swapaxes(1,2)@np.linalg.inv(m['noise']*I+R[:,a:a+n])
        h=(A@x[:,a:a+n,:,None])[...,0]
        J=A@W
        reg.append(pack(h,J))
    return reg


def pack(m,C):
    k=np.triu_indices(m.shape[-1])
    return np.concatenate((m,C[...,k[0],k[1]]),axis=-1)


def unpack(a,r=3):
    C=np.empty(a.shape[:-1]+(r,r))
    i,j=np.triu_indices(r)
    C[...,i,j]=C[...,j,i]=a[...,r:]
    return a[...,:r],C


def spectral(M,floor,counts):
    M=.5*(M+M.swapaxes(-2,-1))
    val,V=np.linalg.eigh(M)
    clip=val[...,0]<floor
    counts['repair']+=int(clip.sum())
    if clip.any():
        U=V[clip]
        M[clip]=(U*np.maximum(val[clip],floor)[:,None,:])@U.swapaxes(-2,-1)
    return M


def scales(a):
    return np.maximum(1.e-11,2*np.max(abs(a.reshape(-1,a.shape[-1])),axis=0))


def quant(a,s,b,counts):
    L=1<<b
    counts['clip']+=int((abs(a)>s).sum())
    c=np.clip(np.floor((a/s+1)*(.5*L)),0,L-1).astype(np.int64)
    return ((2*c+1-L)/L)*s


def reduce(x,n,rotate,b,s,counts):
    # Root is site 0 in each region. A rotating hub forwards one guarded sum.
    v=quant(x[:,1:],s,b-2,counts)
    if not rotate:return x[:,0]+v.sum(axis=1)
    # Centered integer numerators have common denominator 2**(b-2).
    integer=np.rint(v/s*(1<<(b-2))).astype(np.int64)
    totals=np.empty_like(x[:,0])
    for hub in range(n):
        pos=(np.arange(len(x))%FRAMES)//(FRAMES//n)==hub
        z=integer[pos].sum(axis=1)
        assert abs(z).max()<(1<<b)
        # The receiver knows the subtree size and parity. Encode the offset
        # of the sum divided by two, which fits the charged signed range.
        offset=z+(n-1)*((1<<(b-2))-1)
        assert not (offset%2).any() and (offset>=0).all() and (offset//2<(1<<b)).all()
        totals[pos]=x[pos,0]+(z/(1<<(b-2)))*s
    assert np.allclose(totals,x[:,0]+v.sum(axis=1),rtol=0,atol=1.e-11)
    return totals


def prices(n,rot,b):
    nt=n if rot else 1
    by=16+(9*b*(FRAMES//nt)+7)//8
    return (2 if rot else 1)*by/15,2*(n-1)*nt*by/15


def rates(F,rotate,r):
    d=r*(r+3)//2
    b=[max(v for v in range(3,43) if prices(n,rotate,v)[0]<=F) for n in SIZES]
    p,t=zip(*(prices(n,rotate,v) for n,v in zip(SIZES,b)))
    bridge=lambda w:(16+(d*w*FRAMES+7)//8)/15
    w=max(v for v in range(1,43) if bridge(v)<=F)
    return b+[w],list(p)+[bridge(w)],sum(t)+2*bridge(w)


def maps(corr,rank):
    c=np.minimum(.95,corr)*(np.arange(3)<rank)
    return np.diag(1/(1-c*c)),np.diag(c/(1-c*c))


def prior(a,D,counts):
    h,J=unpack(a)
    return h,spectral(J+D,1.,counts)


def cavity(p,r):
    h,K=p
    V=np.linalg.inv(K)
    return pack((V@h[...,None])[:,:r,0],V[:,:r,:r])


def output(p,msg,r,L,counts):
    h,K=p
    m,C=unpack(msg,r)
    C=spectral(C,1.e-8,counts)
    W=L[:,:r]
    cov=np.linalg.inv(spectral(K-W@C@W.T,1.,counts))
    return pack((cov@(h+m@W.T)[...,None])[...,0],cov)


def exact(X,D,L):
    pairs=[prior(x.sum(axis=1),D,Counter()) for x in X]
    N=len(X[0])
    A=np.zeros((N,6,6))
    A[:,:3,:3]=pairs[0][1]
    A[:,3:,3:]=pairs[1][1]
    A[:,:3,3:]=A[:,3:,:3]=-L
    V=np.linalg.inv(A)
    h=np.column_stack([p[0] for p in pairs])
    m=(V@h[...,None])[...,0]
    return pairs,[pack(m[:,i:i+3],V[:,i:i+3,i:i+3]) for i in (0,3)]

def risks(views,models,labels):
    losses=[]
    for st,n,x,m in zip((0,3),SIZES,views,models):
        mu,V=x
        W=m['torque']
        pred=mu@W.T
        cov=W@V@W.T+m['noise']*np.eye(n)
        y=labels[:,st:st+n]
        losses.append([energy(y,pred,cov).mean(),np.mean((pred-y)**2)])
    return np.average(losses,weights=SIZES,axis=0).tolist()


def ridge(train,test):
    X,_,Y=train
    H=X.reshape(len(X),21)
    beta=np.linalg.solve(H.T@H+np.eye(21),H.T@Y)
    E=Y-H@beta
    q,_,y=test
    prediction=q.reshape(len(q),21)@beta
    weighted=[]
    for st,n in zip((0,3),SIZES):
        sl=slice(st,st+n)
        V=E[:,sl].T@E[:,sl]/len(E)
        weighted.append(energy(y[:,sl],prediction[:,sl],np.broadcast_to(V,(len(y),n,n))).mean())
    return [float(np.average(weighted,weights=SIZES)),float(np.mean((prediction-y)**2))]


def KL(target,preds):
    out=[]
    for ref,(mu,V) in zip(target,preds):
        x,C=unpack(ref)
        L=np.linalg.cholesky(C)
        H=np.linalg.inv(V)
        eig=np.linalg.eigvalsh(L.swapaxes(1,2)@(H-np.linalg.inv(C))@L)
        assert eig.min()>-1
        out.append(.5*((eig-np.log1p(eig)).sum(axis=1)+np.einsum('ni,nij,nj->n',x-mu,H,x-mu)).mean())
    return float(np.average(out,weights=SIZES))


def run(fold):
    train,valid,test,_=load('sarcos',os.environ['DATA_ROOT'],fold)
    models,rho=fit(train)
    va=obs(valid,782200+fold)
    te=obs(test,781200+fold)
    base=ridge(obs(train,783200+fold),te)
    V=pair(va,models)
    X=pair(te,models)
    sv=np.vstack([np.linalg.svd(m['kin'],compute_uv=False) for m in models])
    report=dict(fold=fold,n=len(test),sv=sv.tolist(),rho=rho.tolist(),ridge=base,cases=[])
    for rank in (1,2,3):
        D,L=maps(rho,rank)
        exactval,postval=exact(V,D,L)
        exacttest,posttest=exact(X,D,L)
        source_ranges=[scales(x[:,1:]) for x in V]
        return_ranges=[scales(a) for a in postval]
        truth=risks([unpack(a) for a in posttest],models,te[2])
        records=[]
        err=0.
        for rotate,project in product((False,True),repeat=2):
            r=rank if project else 3
            bridge_ranges=[scales(cavity(p,r)) for p in exactval]
            for p,x,a in zip(exacttest,exacttest[::-1],posttest):
                chk=output(p,cavity(x,r),r,L,Counter())
                err=max(err,float(abs(chk-a).max()))
                assert err<1.e-9
            rows=[]
            for F in range(54,136,9):
                widths,peaks,total=rates(F,rotate,r)
                counts=Counter()
                pair0=[prior(reduce(x,n,rotate,b,s,counts),D,counts)
                       for x,n,b,s in zip(X,SIZES,widths,source_ranges)]
                msgs=[quant(cavity(p,r),s,widths[-1],counts) for p,s in zip(pair0,bridge_ranges)]
                pred=[]
                for p,msg,b,s,n in zip(pair0,msgs[::-1],widths,return_ranges,SIZES):
                    ans=output(p,msg,r,L,counts)
                    # All sites use the same reconstructed posterior, including gateways.
                    mu,C=unpack(quant(ans,s,b,counts))
                    pred.append((mu,spectral(C,1.e-8,counts)))
                e,mse=risks(pred,models,te[2])
                rows.append(dict(F=F,widths=widths,peaks=peaks,total=total,kl=KL(posttest,pred),
                                 energy=e,mse=mse,clip=counts['clip'],repair=counts['repair']))
            slope=float(-np.polyfit([a['F'] for a in rows[-6:]],np.log2([a['kl'] for a in rows[-6:]]),1)[0])
            records.append(dict(rotate=rotate,project=project,rows=rows,slope=slope))
            print(fold,rank,rotate,project,round(slope,5),rows[4]['kl'],max(a['clip'] for a in rows),flush=True)
        report['cases'].append(dict(rank=rank,err=err,exact=truth,records=records))
    return report


if __name__=='__main__':
    Path('continuous.json').write_text(json.dumps([run(f) for f in (0,1)],indent=2,allow_nan=False)+'\n')
