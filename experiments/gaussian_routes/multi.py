"""Simulated local observation streams on held-out signals. No training on test."""
from itertools import combinations
from pathlib import Path
import os
import json
import time
import numpy as np
from real_data import load
import latent

def hosts(n):
    edges={tuple(sorted((i,(i+1)%n))) for i in range(n)}
    edges.update((i,i+n//2) for i in range(n//2))
    return sorted(edges)

def cuts(n, tree):
    """Child-side components rooted at 0. Empty for disconnected input."""
    neighbors=[[] for _ in range(n)]
    for i,j in tree:
        neighbors[i].append(j)
        neighbors[j].append(i)
    order=[0]
    parent={0:None}
    for i in order:
        for j in neighbors[i]:
            if j not in parent:
                order.append(j)
                parent[j]=i
    if len(order)!=n:
        return []
    parts=[{i} for i in range(n)]
    for i in order[:0:-1]:
        parts[parent[i]].update(parts[i])
    return parts[1:]

def design(n):
    candidates=[(t,cuts(n,t)) for t in combinations(hosts(n),n-1)]
    cand=[(t,P) for t,P in candidates if P]
    groups=[set(x) for size in [2,3,n] for x in combinations(range(n),size)]
    def traffic(P,S):
        return 7*(n-1)+3*sum(bool(S&A) and bool(S-A) for A in P)
    table=np.array([[traffic(P,S) for t,P in cand] for S in groups])
    fixed=int(table[:-1].sum(axis=0).argmin())
    assert np.all(table[-1]==10*(n-1))
    return cand,groups,table,fixed

def measure(fn):
    start=time.perf_counter_ns()
    val=fn()
    return val,(time.perf_counter_ns()-start)/1000

def run(name,fold):
    X,_,T,meta=load(name,os.environ['DATA_ROOT'],fold)
    dims=meta['dims']
    n=len(dims)
    (cand,groups,table,fixed),setup=measure(lambda:design(n))
    eigen,vec=np.linalg.eigh(X.T@X/len(X))
    U=vec[:,-2:]*np.sqrt(.9*eigen[-2:])
    H=1.-np.sum(U**2,axis=1)
    assert np.min(H)>.09
    J0=np.linalg.inv(U@U.T+np.diag(H))+np.eye(len(H))
    d=dims[0]
    assert all(k==d for k in dims)
    U=np.split(U,n)
    H=np.split(H,n)
    I=[np.eye(d) for i in range(n)]
    assert min(np.linalg.matrix_rank(A) for A in U)==2
    out=[]
    rng=np.random.default_rng(78000+fold)
    for i,S in enumerate(groups):
        best=int(table[i].argmin())
        plan,comp=measure(lambda:latent.prepare(U,H,I,cand[best][0],S))
        fixedplan=latent.prepare(U,H,I,cand[fixed][0],S)
        metrics={}
        for j in rng.choice(len(T),size=12,replace=False):
            x=T[j]
            D={};h=[];K=J0.copy()
            for node,b in enumerate(np.split(x,n)):
                A=I[node]
                if node in S:
                    L=rng.standard_normal((d,d))
                    D[node]=.1*np.eye(d)+L@L.T/d
                    A=A+D[node]
                    z=slice(node*d,(node+1)*d)
                    K[z,z]+=D[node]
                h.append(A@b+np.linalg.cholesky(A)@rng.standard_normal(d))
            def direct():
                C=np.linalg.inv(K)
                return C@np.concatenate(h),[C[z*d:(z+1)*d,z*d:(z+1)*d] for z in range(n)]
            (mean,cov),dt=measure(direct)
            metrics.setdefault('direct_us',[]).append(dt)
            for tag,obj,mode,bits in [('opt',plan,'compressed',None),
                    ('fixed',fixedplan,'compressed',None),('full',plan,'full',None),
                    ('stale',plan,'stale',None)]+[(str(b),plan,'compressed',b) for b in (8,12,16,24)]:
                (mu,V,msg),dt=measure(lambda:obj.solve(h,D,mode,bits=bits,bound=32))
                length=sum(len(m) for m in msg.values())
                cost={'full':10*(n-1),'fixed':int(table[i,fixed]),'stale':4*(n-1)}.get(tag,int(table[i,best]))
                assert length==cost
                y=np.concatenate(mu)
                diff=float(max(np.max(abs(y-mean)),np.max(abs(np.array(V)-cov))))
                if tag in ('opt','fixed','full'):
                    assert diff<1e-8
                metrics.setdefault(tag,[]).append((float(np.mean((y-x)**2)),diff,dt,
                              sum(int(np.sum(abs(v)>=32)) for v in msg.values())))
        row={'sites':sorted(S),'tree':cand[best][0],'traffic':int(table[i,best]),
             'fixed':int(table[i,fixed]),'median':float(np.median(table[i])),
             'compile_us':comp, 'direct_us':float(np.median(metrics.pop('direct_us')))}
        for tag,v in metrics.items():
            M=np.array(v)
            row[tag if tag!='fixed' else 'fixed_run']=dict(mse=float(M[:,0].mean()),
                 error_max=float(M[:,1].max()),median_us=float(np.median(M[:,2])),
                 saturated=int(M[:,3].sum()))
        out.append(row)
    return dict(data=name,fold=fold,n=n,hosts=hosts(n),tree_count=len(cand),
                search_us=setup,fixed_tree=cand[fixed][0],runs=out)

if __name__=='__main__':
    for name,k in [('mfeat',6),('sarcos',2)]:
        for fold in range(k):
            x=run(name,fold)
            print(name,fold,len(x['runs']),x['tree_count'],flush=True)
            Path('multi_'+name+str(fold)+'.json').write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
