"""Exact cost certificates for a fixed collection of unit-cost physical graphs."""
from fractions import Fraction as F
from itertools import combinations
import json
import random

def connected(nodes, edges):
    reached={min(nodes)}
    while True:
        extend={a for a,b in edges if b in reached}|{b for a,b in edges if a in reached}
        new=reached|(extend&nodes)
        if new==reached:
            return reached==nodes
        reached=new

def steiner(n,edges,T):
    for count in range(n-len(T)+1):
        for add in combinations(sorted(set(range(n))-T),count):
            if connected(T|set(add),edges):
                return len(T)+count-1
    raise ValueError('disconnected')

def instances():
    rng=random.Random(162025)
    for m in (3,4,5):
        n=2*m+1
        E=[(i,m+j) for i in range(m+1) for j in range(1,m+1) if i!=j]
        yield 'missing_one',n,E,set(range(m+1))
        yield 'all_active',n,E,set(range(n))
        yield 'universal_relay',n,sorted(E+[(1,m+1)]),set(range(m+1))
    for n in (7,9,11):
        for i in range(24):
            order=list(range(n))
            rng.shuffle(order)
            E={tuple(sorted((order[k],rng.choice(order[:k])))) for k in range(1,n)}
            for e in combinations(range(n),2):
                if e not in E and rng.random()<.25:
                    E.add(e)
            T=set(rng.sample(range(n),(n+1)//2))
            yield 'random_connected',n,sorted(E),T
    for a,b in ((2,4),(3,3),(3,4)):
        n=a*b
        E=[(i,i+1) for i in range(n) if (i+1)%b]
        E+=[(i,i+b) for i in range(n-b)]
        for T in rng.sample(list(combinations(range(n),4)),12):
            yield 'grid',n,sorted(E),set(T)

def cuts(n,E,T):
    arcs=E+[(v,u) for u,v in E]
    tmask=sum(1<<i for i in T)
    root=1<<min(T)
    return [(m,[i for i,(u,v) in enumerate(arcs) if m>>v&1 and not m>>u&1])
            for m in range(1,1<<n) if not root&m and tmask&m]

def verify(row):
    n,E,T=row['n'],row['edges'],set(row['active'])
    assert steiner(n,E,T)==row['steiner']
    x={int(k):F(v) for k,v in row['x'].items()}
    y={int(k):F(v) for k,v in row['y'].items()}
    assert min([*x.values(),*y.values()])>0
    assert set(x)<=set(range(2*len(E)))
    load=[F(0)]*(2*len(E))
    valid=set()
    for m,idx in cuts(n,E,T):
        assert sum(x[i] for i in idx if i in x)>=1
        if m in y:
            valid.add(m)
            for i in idx:
                load[i]+=y[m]
    assert valid==set(y) and max(load)<=1
    assert sum(x.values())==sum(y.values())==F(row['lp'])<=row['steiner']
    if row['case']=='missing_one':
        m=(n-1)//2
        assert row['steiner']==m+2 and F(row['lp'])==m+F(m,m-1)
    if row['case'] in ('all_active','universal_relay'):
        assert F(row['lp'])==row['steiner']

def calculate(case,n,E,T):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    C=cuts(n,E,T)
    ii=[k for k,(_,I) in enumerate(C) for _ in I]
    jj=[i for _,I in C for i in I]
    M=csr_matrix((-np.ones(len(ii)),(ii,jj)),shape=(len(C),2*len(E)))
    opt=linprog(np.ones(M.shape[1]),A_ub=M,b_ub=-np.ones(M.shape[0]),method='highs')
    assert opt.success
    rat=lambda v:str(F(float(v)).limit_denominator(100000))
    x={i:rat(z) for i,z in enumerate(opt.x) if z>1.e-8}
    y={C[k][0]:rat(-z) for k,z in enumerate(opt.ineqlin.marginals) if z < -1.e-8}
    row=dict(case=case,n=n,edges=E,active=sorted(T),steiner=steiner(n,E,T),lp=rat(opt.fun),x=x,y=y)
    verify(row)
    return row

if __name__=='__main__':
    print(json.dumps([calculate(*a) for a in instances()],indent=2))
