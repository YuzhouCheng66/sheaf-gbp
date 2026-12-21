"""Gaussian conditional views and post-communication queries on withheld torques."""
from pathlib import Path
import os,json
from itertools import product,combinations
from functools import lru_cache
from collections import Counter

import numpy as np
from scipy.special import ndtr
from field_bridge import load, measured, packet, quant, raw_base, FRAMES, SEED, CAPS
from check_field_bridge import cuts,REGIONS

WIDTHS=(0,2,3,4,5,6,8,10,12,16)
METHODS=['local','raw','ridge','full',1,2,3,4]


@lru_cache(None)
def price(method,rotate,b,w,u):
    loads=Counter()
    for r in REGIONS:
        n=len(r)
        f=FRAMES//n if rotate else FRAMES
        for v,p,k in cuts(r,rotate):
            loads[v,p]+=packet(raw_base(b)**k,f)
            masks=0 if method=='ridge' else 2*((n if method=='local' else 7)-k)
            loads[p,v]+=packet(1<<(masks+n*u),f)
        if method=='local':
            continue
        if method=='raw':
            size=packet(raw_base(b)**n,FRAMES)
        elif method=='ridge':
            size=packet(1<<((7-n)*w),FRAMES)
        else:
            rank=7-n if method=='full' else min(7-n,method)
            size=packet(4**n,FRAMES)+packet(1<<(rank*w),FRAMES)
        loads[r[0],3-r[0]]+=size
    return max(loads.values())/FRAMES,sum(loads.values())/FRAMES


def mat(A,x):
    return (A@x[...,None])[...,0]


def T(x):
    return x.swapaxes(-2,-1)


def scales(x):
    return np.maximum(1.e-12,abs(x).max(axis=0))


def ridge(train,va):
    def X(o):
        return np.column_stack((o['x'].reshape(-1,21),o['keep'].reshape(-1,21),np.ones(len(o['y']))))
    a=X(train); b=X(va)
    P=np.eye(a.shape[1]); P[-1,-1]=0.
    fits=[]
    for l in (1.e-6,1.e-4,.01,.1,1.):
        z=np.linalg.solve(a.T@a/len(a)+l*P,a.T@train['y']/len(a))
        fits.append((float(np.mean((b@z-va['y'])**2)),l,z))
    _,l,z=min(fits,key=lambda r:r[0])
    d=train['y']-a@z
    return z,d.T@d/len(d),l


def distribution(train):
    x=train.reshape(-1,7,4)
    z=np.column_stack((x[:,:,:3].reshape(-1,21),x[:,:,3]))
    return .99*z.T@z/len(z)+.01*np.eye(28)


def model(C,reg,obs):
    mask=obs['keep'].reshape(-1,21).astype(float)
    m=len(mask)
    # Append independent unit variables at missing positions. Their cross
    # covariances and the corresponding observed coordinates are zero.
    XX=C[:21,:21]*(mask[:,:,None]*mask[:,None,:])+np.eye(21)*(1-mask[:,:,None])
    YX=C[21:,:21]*mask[:,None,:]
    XY=T(YX)
    coef=YX@np.linalg.inv(XX)
    direct=C[21:,21:]-coef@XY
    z,R,_=reg
    results=[]
    for q,r in enumerate(REGIONS):
        y=list(r)
        left=[3*i+j for i in r for j in range(3)]
        right=[i for i in range(21) if i not in left]
        local=np.linalg.inv(XX[:,left][:,:,left])
        A=YX[:,y][:,:,left]@local
        G=XX[:,right][:,:,left]@local
        D=XX[:,right][:,:,right]-G@XX[:,left][:,:,right]
        B=coef[:,y][:,:,right]
        V=direct[:,y][:,:,y]
        L=np.linalg.cholesky(V)
        # Left eigenvectors are in descending singular value order.
        F=np.linalg.inv(L)@B
        S=F@D@T(F)
        assert np.max(abs(S-T(S)))<1.e-8
        eig,U=np.linalg.eigh(S)
        U=U[:,:,::-1]
        eig=np.maximum(0,eig[:,::-1])
        assert np.max(abs(A-B@G-coef[:,y][:,:,left]))<1.e-8
        rs=z[:21,y].T
        offset=mask@z[21:42,y]+z[-1,y]
        # Ridge mask terms on the sender side must be conveyed as part
        # of the remote partial prediction, not inferred by the receiver.
        foreign=mask[:,right]@z[np.array(right)+21][:,y]
        results.append(dict(left=left,right=right,n=len(y),target=obs['y'][:,y],
           A=A,G=G,B=B,V=V,U=U,F=F,L=L,D=D,eig=eig,R=R[np.ix_(y,y)],
           ra=rs[:,left],rb=rs[:,right],r0=offset-foreign,r1=foreign,
           locvar=C[21:,21:][np.ix_(y,y)]-A@XY[:,left][:,:,y]))
    return dict(models=results,X=obs['x'].reshape(-1,21),mask=mask)


def contexts(m,method):
    out=[]
    for y in m['models']:
        n=y['n']
        if method=='ridge':
            left=y['ra']; right=y['rb']; transform=None
            V=y['R'][None]; lo=y['r0']; hi=y['r1']
        else:
            lo=hi=0.
            rank=0 if method=='local' else n if method in ('full','raw') else min(n,method)
            if rank==n and method in ('raw','full'):
                transform=None; right=y['B']; Bp=right
            else:
                U=y['U'][:,:,:rank]
                transform=y['L']@U
                right=T(U)@y['F']
                Bp=transform@right
            left=y['A']-Bp@y['G']
            missing=y['B']-Bp
            V=y['V']+missing@y['D']@T(missing)
            if rank==0:assert np.max(abs(V-y['locvar']))<1.e-8
            if rank==n:assert np.max(abs(Bp-y['B']))<1.e-8
            logdet=np.linalg.slogdet(V)[1]-np.linalg.slogdet(y['V'])[1]
            analytic=np.log1p(y['eig'][:,rank:]).sum(axis=1)
            assert np.max(abs(logdet-analytic))<1.e-7
        H=np.eye(n)
        dirs=np.stack(list(H)+[(H[i]+H[j])/np.sqrt(2) for i,j in combinations(range(n),2)])
        dirs=np.repeat(dirs,2,axis=0)
        th=np.tile([-.5,.5],len(dirs)//2)
        sd=np.sqrt(np.einsum('di,mij,dj->md',dirs,V,dirs))
        target=y['target']
        event=(target@dirs.T>th).astype(float)
        out.append(dict(left=left,right=right,Q=transform,lo=lo,hi=hi,V=V,target=target,n=n,
              dirs=dirs,th=th,sd=sd,event=event,i=y['left'],j=y['right']))
    return out


def pre(m,context,method):
    # Ranges are shared model parameters. No test sample sets them.
    z=m['X']
    out=[]
    for y in context:
        r=mat(y['right'],z[:,y['j']])+y['hi']
        mu=mat(y['left'],z[:,y['i']])+y['lo']+(mat(y['Q'],r) if y['Q'] is not None else r)
        out.append((scales(r),scales(mu)))
    return scales(z),out


def parts(m,context,ranges,method,b):
    z=m['X']
    if b is None:
        x=raw=z
    else:
        raw=quant(z,ranges[0],b)*m['mask']
        x=raw.copy()
        x[:,[0,1,2,9,10,11]]=z[:,[0,1,2,9,10,11]]
    return [(mat(y['left'],x[:,y['i']])+y['lo'],
             mat(y['right'],(raw if method=='raw' else x)[:,y['j']])+y['hi']) for y in context]


def combine(context,ranges,method,terms,w):
    result=[]
    for y,(left,r),(a,d) in zip(context,terms,ranges[1]):
        if method not in ('local','raw') and w is not None:
            r=quant(r,a,w)
        result.append(left+(mat(y['Q'],r) if y['Q'] is not None else r))
    return result


def score(context,ranges,means,u):
    brier=mse=prevalence=0.
    for y,mu,(_,d) in zip(context,means,ranges[1]):
        # Gateway sees its exact computed mean. Others use its broadcast.
        for z,count in ((mu,1),(mu if u is None else quant(mu,d,u),y['n']-1)):
            p=ndtr((z@y['dirs'].T-y['th'])/y['sd'])
            brier+=count*np.mean((p-y['event'])**2)
            mse+=count*np.mean((z-y['target'])**2)
            prevalence+=count*y['event'].mean()
    return [float(brier/7),float((prevalence-brier)/14),float(mse/7)]


def evaluate(method,va,te):
    v=contexts(va,method)
    t=contexts(te,method)
    rr=pre(va,v,method)
    def oracle(m,c):
        return score(c,rr,combine(c,rr,method,parts(m,c,rr,method,None),None),None)
    grid=[]
    for b in WIDTHS:
        terms=parts(va,v,rr,method,b)
        for w in ([0] if method in ('local','raw') else WIDTHS):
            mean=combine(v,rr,method,terms,w)
            for u in WIDTHS:
                grid.append([b,w,u]+score(v,rr,mean,u))
    rows=[]
    for rotate in [False,True]:
        prices=[price(method,rotate,*c[:3]) for c in grid]
        for axis,cap in CAPS:
            idx=min((j for j,p in enumerate(prices) if p[int(axis=='total')]<=cap),
                    key=lambda j:(grid[j][3],prices[j][1],prices[j][0],grid[j][:3]))
            b,w,u=grid[idx][:3]
            mu=combine(t,rr,method,parts(te,t,rr,method,b),w)
            rows.append(dict(rotate=rotate,axis=axis,cap=cap,idx=idx,price=prices[idx],
                             test=score(t,rr,mu,u)))
    print(method,rows[9],flush=True)
    return dict(method=method,grid=grid,rows=rows,oracle_val=oracle(va,v),oracle_test=oracle(te,t))


def run(fold):
    tr,v,t,meta=load('sarcos',os.environ['DATA_ROOT'],fold)
    train,val,test=[measured(x,SEED+10*fold+i) for i,x in enumerate((tr,v,t))]
    reg=ridge(train,val)
    C=distribution(tr)
    va,te=[model(C,reg,o) for o in (val,test)]
    records=[evaluate(method,va,te) for method in METHODS]
    for i in range(3):
        assert np.allclose(records[1]['oracle_test'][i],records[-1]['oracle_test'][i],atol=1.e-10)
    return dict(fold=fold,metadata=meta,penalty=reg[-1],records=records)


if __name__=='__main__':
    Path('decisions.json').write_text(json.dumps([run(0),run(1)],allow_nan=False)+'\n')
