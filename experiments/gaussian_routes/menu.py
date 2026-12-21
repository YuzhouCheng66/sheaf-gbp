"""Audit of query-weighted linear restriction policies under fixed widths."""
from pathlib import Path
import os,time,json
import numpy as np
from decisions import (REGIONS,SEED,load,measured,ridge,distribution,model,contexts,T,
                      pre,parts,combine,quant,score,ndtr)
from copy import copy

points,weights=np.polynomial.legendre.leggauss(32)
BOOT=np.random.default_rng(287112)


def integral(t,left,right):
    out=np.zeros_like(right)
    diff=right-left
    for p,w in zip(points,weights):
        s=left+(p+1)*.5*diff
        out+=w*np.exp(-t*t/(1+s))/np.sqrt(1-s*s)
    return .25*diff*out/(2*np.pi)


def projection(o,y,rank,Q):
    R=np.linalg.cholesky(Q)
    M=T(R)@o['B']
    lam,U=np.linalg.eigh(M@o['D']@T(M))
    U=U[:,:,::-1][:,:,:rank]
    F=T(U)@M
    A=np.linalg.inv(T(R))@U
    B=A@F
    # Normalization or signs within a subspace do not affect exact risk.
    res=o['B']-B
    V=o['V']+res@o['D']@T(res)
    return dict(y,left=o['A']-B@o['G'],right=F,Q=A,V=V,
                sd=np.sqrt(np.einsum('di,mij,dj->md',y['dirs'],V,y['dirs'])))


def policy(m,C,rank,which,record):
    base=contexts(m,rank)
    if which=='cca' and record is None:return base
    out=[]
    for r,o,y in zip(REGIONS,m['models'],base):
        n=len(r)
        j=min(rank,n)
        d=y['dirs']
        cov=C[np.ix_([21+i for i in r],[21+i for i in r])]
        tau2=np.einsum('di,ij,dj->d',d,cov,d)
        t=y['th']/np.sqrt(tau2)
        upper=1-np.einsum('di,mij,dj->md',d,o['V'],d)/tau2
        def rho(z):
            return 1-z['sd']**2/tau2
        def update(s):
            slopes=np.exp(-t*t/(1+s))/np.sqrt(1-s*s)/tau2
            Q=np.einsum('md,di,dj->mij',slopes,d,d)
            return projection(o,y,j,Q)
        if which=='trace':
            z=projection(o,y,j,np.eye(n)[None])
        elif which in ('tangent','iter'):
            z=update(upper)
        else:
            z=y
        risks=[]
        worst=0.
        for k in range(6 if which in ('iter','mm') else 1):
            if k:z=update(rho(z))
            if record is not None:
                s=rho(z)
                assert s.min()>-1.e-8 and (s-upper).max()<1.e-8
                losses=integral(t,s,upper).mean(axis=1)
                if k:worst=max(worst,float((losses-last).max()))
                last=losses
                assert worst<1.e-9
                risks.append(float(losses.mean()))
        if record is not None:
            record.append(dict(rank=rank,n=n,which=which,history=risks,worst=worst))
        out.append(z)
    return out


def per_row(ctx,ranges,mu,u):
    risk=0.
    for y,m,(_,d) in zip(ctx,mu,ranges[1]):
        for z,count in [(m,1),(quant(m,d,u),y['n']-1)]:
            p=ndtr((z@y['dirs'].T-y['th'])/y['sd'])
            risk=risk+count*np.mean((p-y['event'])**2,axis=1)/7
    return risk


def compare(base,alternative):
    d=alternative-base
    starts=np.arange(0,len(d),64)
    sums=np.add.reduceat(d,starts)
    counts=np.diff(np.r_[starts,len(d)])
    idx=BOOT.integers(len(starts),size=(4000,len(starts)))
    avg=sums[idx].sum(axis=1)/counts[idx].sum(axis=1)
    return [float(d.mean()),*np.quantile(avg,[.025,.975]).tolist()]


def simulation():
    seed=np.random.default_rng(65688)
    rows=[]
    for s,r in [(.05,.9),(.15,.6),(.62,.88),(.8,.81)]:
        x,z=seed.normal(size=(2,500000))
        low=ndtr((np.sqrt(s)*x-.5)/np.sqrt(1-s))
        high=ndtr((np.sqrt(s)*x+np.sqrt(r-s)*z-.5)/np.sqrt(1-r))
        loss=.5*(high-low)**2
        truth=float(integral(np.array(.5),np.array(s),np.array(r)))
        rows.append([s,r,truth,float(loss.mean()),float(loss.std()/np.sqrt(len(x)))])
    return rows


def run(doc):
    fold=doc['fold']
    tr,v,t,_=load('sarcos',os.environ['DATA_ROOT'],fold)
    train,val,test=[measured(x,SEED+10*fold+i) for i,x in enumerate((tr,v,t))]
    C=distribution(tr)
    reg=ridge(train,val)
    va,te=[model(C,reg,o) for o in (val,test)]
    records={x['method']:x for x in doc['records']}
    def key(m,i):
        rec=records[m]
        row=rec['rows'][i]
        b,w,u,l,*_=rec['grid'][row['idx']]
        p,s=row['price']
        return l,s,p,m,b,w,u
    rank=min(range(1,5),key=lambda m:key(m,9))
    ridx=min([1,9],key=lambda i:key('ridge',i))
    curves=[];audit=[];primary={};times=[]
    for m in [1,2,3,4,'local','full','raw','ridge']:
        rec=records[m]
        for which in (['cca','mm','trace','tangent','iter'] if type(m)==int else ['baseline']):
            if which=='baseline':
                a=contexts(va,m);b=contexts(te,m)
            else:
                start=time.perf_counter()
                a=policy(va,C,m,which,None)
                times.append([m,which,time.perf_counter()-start])
                b=policy(te,C,m,which,audit)
            rr=pre(va,a,m)
            exact=score(b,rr,combine(b,rr,m,parts(te,b,rr,m,None),None),None)
            rows=[]
            for i,row in enumerate(rec['rows']):
                source,w,u=rec['grid'][row['idx']][:3]
                y=combine(b,rr,m,parts(te,b,rr,m,source),w)
                v=per_row(b,rr,y,u)
                rows.append(float(v.mean()))
                if which in ('cca','baseline'):
                    assert abs(v.mean()-row['test'][0])<1.e-10
                if (m==rank and i==9) or (m=='ridge' and i==ridx) or (m in ('raw','full','local') and i==9) or (m in (rank,'full') and i==1 and which in ('cca','baseline')) or (m==4 and i==9 and which=='cca'):
                    primary[str(m)+'-'+str(i)+'-'+which]=v
            curves.append(dict(method=m,which=which,exact=exact,rows=rows))
    base=primary[str(rank)+'-9-cca']
    intervals={k:compare(base,v) for k,v in primary.items()}
    print('primary',fold,rank,intervals,flush=True)
    return dict(fold=fold,rank=rank,intervals=intervals,audit=audit,curves=curves,
                seconds=times,validation_rows=len(va['mask']),test_rows=len(te['mask']),
                unique=len(np.unique(va['mask'],axis=0)))


if __name__=='__main__':
    refs=json.loads(Path('decisions.json').read_text())
    data=dict(simulation=simulation(),runs=[run(d) for d in refs])
    Path('menu.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
