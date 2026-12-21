"""Matched routing and Gaussian posterior experiments. One output file per study."""
import json
import os
import time
from pathlib import Path
import numpy as np
import protocol
import risk
import optree
from real_data import load

def dump(name, obj):
    Path(name+'.json').write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def tau(n):
    return n*(n+1)//2

def size(packets):
    return sum(len(v) for v in packets.values())

def tri(k):
    # Sites s, c, l carry disjoint ports for the three edges of the statistical graph.
    dims = [2*k+1, 2*k+2, 2*k+1]
    J = np.eye(sum(dims))
    a,b,c = np.cumsum([0]+dims)[:3]
    for i,j,d in [(a,b,k+1),(a+k+1,c,k),(b+k+1,c+k,k+1)]:
        J[i:i+d,j:j+d]=J[j:j+d,i:i+d]=-.5*np.eye(d)
    return J,dims

def rng_update(p, rng):
    z=rng.standard_normal((p,p))
    return .1*np.eye(p)+z@z.T/p

def local_cov(C, dims, request):
    start=0
    ans={}
    for i,d in enumerate(dims):
        B=C[start:start+d,start:start+d]
        ans[i]={'diag':B.diagonal(),'block':B[np.triu_indices(d)],
                'trace':np.array([B.trace()]),'first':B[0,0:1]}[request]
        start+=d
    return ans

def test_tri():
    out=[]
    rng=np.random.default_rng(931)
    for k in (1,2,3,5,8):
        J,dims=tri(k)
        p=dims[0]
        h=rng.standard_normal(len(J))
        D=rng_update(p,rng)
        updated=J.copy()
        updated[:p,:p]+=D
        cov=np.linalg.inv(updated)
        oracle=cov@h
        for center in (1,0,2):
            edges=[(center,j) for j in range(3) if j!=center]
            plan=protocol.prepare(J,dims,edges,0)
            costs={}
            err=0.
            for mode in ('feedback','compressed','full'):
                y,pack=plan.solve(h,D,mode)
                err=max(err,float(abs(y-oracle).max()))
                costs[mode]=size(pack)
            for req in ['first','trace','diag','block']:
                z,pack=risk.prepare(J,dims,edges,0,request=req).solve(D)
                ref=local_cov(cov,dims,req)
                err=max(err,max(float(abs(z[i]-ref[i]).max()) for i in ref))
                costs[req]=costs['feedback']+size(pack)
            y,pack=plan.solve(h)
            err=max(err,float(abs(y-np.linalg.solve(J,h)).max()))
            assert size(pack)==costs['feedback']
            assert err<1e-8
            costs['send_update']=costs['feedback']+2*tau(p)
            out.append(dict(k=k,center='scl'[center],cost=costs,max_error=err))
    dump('triangle',out)
    print('k=3',out[6:9])

def cost_table(J,dims,s):
    # Independent cut implementation using full covariance and matrix outer products.
    n=len(dims)
    nodes=np.repeat(np.arange(n),dims)
    C=np.linalg.inv(J)
    D=C[:,nodes==s]
    d=dims[s]
    rows=np.stack([np.outer(v,v).ravel() for v in D])
    tab={m:{} for m in ('mean','diag','cavity','full','raw','central')}
    for B in range(1,1<<n):
        if B & (1<<s): continue
        ix=((1<<nodes)&B)!=0
        r=int(np.linalg.matrix_rank(J[ix][:,~ix]))
        t=int(np.linalg.matrix_rank(D[ix]))
        q=int(np.linalg.matrix_rank(rows[ix]))
        for mode,c in [('mean',2*r),('diag',2*r+q),('cavity',2*r+tau(t)),
                       ('full',2*r+2*tau(r)),('raw',2*r+tau(d)),
                       ('central',3*int(ix.sum()))]:
            tab[mode][B]=c
    return tab

def design(tab,n,s,degree):
    picked={}
    for key in ('mean','diag','cavity','full','central'):
        start=time.perf_counter()
        c,edges=optree.optimize(n,s,tab[key],degree=degree)
        vals={k:optree.tree_cost(n,s,w,edges,degree=degree) for k,w in tab.items()}
        assert vals[key]==c
        picked[key]=dict(edges=edges,cost=vals,search_ms=1e3*(time.perf_counter()-start))
    return picked

def validate_routes(tab,n,s,degree,picked):
    costs={k:[] for k in picked}
    for edges in optree.prufer_trees(n,s,degree=degree):
        for k in picked:
            costs[k].append(optree.tree_cost(n,s,tab[k],edges,degree))
    for k,vals in costs.items():
        assert min(vals)==picked[k]['cost'][k]
    m=min(costs['mean'])
    return {'trees':len(costs['mean']),
            'argmin_count':{k:v.count(min(v)) for k,v in costs.items()},
            'best_diag_at_mean':min(z for z,a in zip(costs['diag'],costs['mean']) if a==m),
            'worst_diag_at_mean':max(z for z,a in zip(costs['diag'],costs['mean']) if a==m),
            'median_cost':{k:float(np.median(v)) for k,v in costs.items()}}

def original(J,h,dims,limit=40):
    """Synchronous undamped block GaBP on the ORIGINAL precision graph.
    Return actual logical scalar count through convergence or numerical exit.
    Small successive change is only a stopping test. Report oracle disagreement.
    """
    n=len(dims)
    blocks=np.split(np.arange(len(h)),np.cumsum(dims)[:-1])
    pair={(i,j):J[np.ix_(blocks[i],blocks[j])] for i in range(n) for j in range(n)}
    neighbors=[[j for j in range(n) if i!=j and np.any(pair[i,j])] for i in range(n)]
    terms={(i,j):(np.zeros_like(pair[j,j]),np.zeros(dims[j])) for i in range(n) for j in neighbors[i]}
    cost=0
    old=None
    for step in range(limit+1):
        mean=[]; total=[]
        for i in range(n):
            K=pair[i,i]+sum(terms[j,i][0] for j in neighbors[i])
            f=h[blocks[i]]+sum(terms[j,i][1] for j in neighbors[i])
            total.append((K,f))
            if np.linalg.eigvalsh(K)[0]<=1e-11:
                return 'nonpositive',cost,step,None
            mean.append(np.linalg.solve(K,f))
        y=np.concatenate(mean)
        if old is not None and np.max(abs(y-old))<1e-10:
            return 'stable',cost,step,y
        if step==limit:
            return 'limit',cost,step,y
        old=y
        new={}
        for i,j in terms:
            K,f=total[i]
            K=K-terms[j,i][0]
            f=f-terms[j,i][1]
            if np.linalg.eigvalsh(K)[0]<=1e-11:
                return 'nonpositive_cavity',cost,step,None
            M=-pair[j,i]@np.linalg.inv(K)
            new[i,j]=M@pair[i,j],M@f
            cost+=dims[j]+tau(dims[j])
        terms=new

def clock(fn):
    t=time.perf_counter_ns()
    z=fn()
    return z,(time.perf_counter_ns()-t)/1000

def run_panel(X,T,dims,s,variant,seed,enumerate_all):
    # Prior approximations fit only once per training split, with no label feedback.
    n,p=len(dims),sum(dims)
    sample=X.T@X/len(X)
    if variant=='dense':
        cov=.9*sample+.1*np.eye(p)
    else:
        w,U=np.linalg.eigh(sample)
        low=(U[:,-2:]*w[-2:])@U[:,-2:].T
        cov=.9*low+np.diag(1.-.9*np.diag(low))
    J=np.linalg.inv(cov)+np.eye(p)
    sl=slice(sum(dims[:s]),sum(dims[:s+1]))
    rng=np.random.default_rng(seed)
    tab=cost_table(J,dims,s)
    choices={}
    for degree in [n-1,3]:
        picked=design(tab,n,s,degree)
        choices[degree]={'plans':picked}
        if enumerate_all:
            choices[degree]['oracle']=validate_routes(tab,n,s,degree,picked)
    pick=choices[3]['plans']['diag']
    edges=pick['edges']
    plan,init=clock(lambda:protocol.prepare(J,dims,edges,s))
    var,initv=clock(lambda:risk.prepare(J,dims,edges,s,request='diag'))
    metrics={key:[] for key in ['full','feedback','compressed','risk','direct','cached_direct','original']}
    maxerr=0.
    mse=[];orig=[];traffic={};tmp={}
    C=np.linalg.inv(J)
    cache=C[:,sl]
    def cached(h,D):
        W=np.linalg.inv(np.linalg.inv(D)+C[sl,sl])
        L=cache@W
        return C@h-L@(cache.T@h),np.diag(C)-(L*cache).sum(axis=1)
    # Uniformly sampled test items; identical random draws across the fitted priors.
    tests=rng.choice(len(T),size=min(64,len(T)),replace=False)
    for ix,row in enumerate(tests):
        x=T[row]
        D=rng_update(dims[s],rng)
        P=np.eye(p)
        P[sl,sl]+=D
        h=P@x+np.linalg.cholesky(P)@rng.standard_normal(p)
        K=J.copy()
        K[sl,sl]+=D
        def dense():
            full=np.linalg.inv(K)
            return full@h,full.diagonal()
        (y,v),dt=clock(dense)
        metrics['direct'].append(dt)
        (m0,v0),dt=clock(lambda:cached(h,D))
        metrics['cached_direct'].append(dt)
        maxerr=max(maxerr,float(abs(y-m0).max()),float(abs(v-v0).max()))
        for name,key in [('feedback','mean'),('full','full'),('compressed','cavity')]:
            (m,pack),dt=clock(lambda:plan.solve(h,D,name))
            metrics[name].append(dt)
            maxerr=max(maxerr,float(abs(y-m).max()))
            traffic[key]=size(pack)
            assert traffic[key]==pick['cost'][key]
            if name=='feedback':
                tmp={k:len(v) for k,v in pack.items()}
        (ans,pack),dt=clock(lambda:var.solve(D))
        metrics['risk'].append(dt)
        maxerr=max(maxerr,float(abs(np.concatenate([ans[i] for i in range(n)])-v).max()))
        for key,val in pack.items():
            tmp[key]+=len(val)
        traffic['diag']=sum(tmp.values())
        assert traffic['diag']==pick['cost']['diag']
        naive=np.linalg.solve(P,h)
        stale=C@h
        mse.append([np.mean((z-x)**2) for z in (y,stale,naive)]+[np.mean((stale-y)**2)])
        if ix<2:
            (status,cost,steps,mp),dt=clock(lambda:original(K,h,dims))
            metrics['original'].append(dt)
            orig.append(dict(status=status,scalars=cost,rounds=steps,
                   mean_error=None if mp is None else float(abs(y-mp).max())))
    assert maxerr<1.e-8
    stats=dict(zip(('posterior','stale','observation','stale_vs_oracle'),np.mean(mse,axis=0).tolist()))
    return dict(s=s,prior=variant,choices=choices,traffic=traffic,
                logical_max=max(tmp.values()),line_hops=sum(abs(i-j)*v for (i,j),v in tmp.items()),
                setup_us=init+initv,times_us={key:float(np.median(v)) for key,v in metrics.items()},
                max_error=maxerr,mse=stats,items=len(mse),native=orig)

def real():
    for name,folds in [('mfeat',6),('sarcos',2)]:
        for fold in range(folds):
            X,V,T,meta=load(name,os.environ['DATA_ROOT'],fold)
            print(name,fold,X.shape,T.shape,flush=True)
            results=[]
            for s in range(len(meta['dims'])):
                for kind in ('dense','two_factor'):
                    results.append(run_panel(X,T,meta['dims'],s,kind,6651+100*fold+s,
                                             fold==0 and s==0))
            dump(name+str(fold),{'data':meta,'runs':results})

if __name__=='__main__':
    test_tri()
    real()
