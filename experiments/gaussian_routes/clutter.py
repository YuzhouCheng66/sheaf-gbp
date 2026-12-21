"""Finite structural audit for the digital converse on quasi-bipartite graphs."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations,permutations
from collections import Counter
from pathlib import Path
import json


def families(n):
    full=(1<<n)-1
    def visit(H,pool):
        r=1
        for _ in range(n):
            for x in H:
                if x&r:
                    r|=x
        if r==full:
            yield H
        for i,h in enumerate(pool):
            yield from visit(H+(h,),[v for v in pool[i+1:] if v&h!=h])
    yield from visit((),[v for v in range(1,1<<n) if v.bit_count()>1])


def orbits(n):
    relabel=[[sum(1<<perm[i] for i in range(n) if z>>i&1)
              for z in range(1<<n)] for perm in permutations(range(n))]
    lookup={}
    counts=Counter()
    for H in families(n):
        if H not in lookup:
            for lab in relabel:
                lookup[tuple(sorted(lab[z] for z in H))]=H
        counts[lookup[H]]+=1
    assert sum(counts.values())==len(lookup)
    return counts


@lru_cache(None)
def partitions(n):
    if n==1:
        return [(1,)]
    out=[]
    last=1<<(n-1)
    for P in partitions(n-1):
        out.append(P+(last,))
        for k in range(len(P)):
            out.append(P[:k]+(P[k]|last,)+P[k+1:])
    return out


def constraints(n,H):
    return [([sum(bool(z&g) for g in P)-1 for z in H],len(P)-1)
            for P in partitions(n) if len(P)>1]


def neighbors(n,H):
    return [[int(z>>i&1) for z in H] for i in range(n)]


def optimum(n,H):
    import numpy as np
    from scipy.optimize import linprog
    extra=constraints(n,H)
    A=neighbors(n,H)
    candidates=sorted(range(len(extra)),key=lambda i:extra[i][1],reverse=True)
    best=None
    raw=[(x,1) for x in A]+extra
    for row in [-1]+candidates:
        active=list(range(n))
        active+=([n+i for i in candidates] if row<0 else [n+row])
        M,b=zip(*(raw[i] for i in active))
        lp=linprog(np.ones(len(H)),A_ub=-np.array(M),b_ub=-np.array(b),method='highs')
        assert lp.success
        def f(z):
            return str(F(float(z)).limit_denominator(100000))
        d={i:f(-v) for i,v in zip(active,lp.ineqlin.marginals) if v < -1.e-8}
        if row<0:
            cap=f(lp.fun)
            x=list(map(f,lp.x))
            witness=d
            if sum(i>=n for i in d)<=1:
                return dict(value=cap,x=x,lower=cap,dual=d)
        else:
            if best is None or F(f(lp.fun))>F(best['lower']):
                best=dict(value=cap,x=x,lower=f(lp.fun),dual=d)
            if f(lp.fun)==cap:
                return best
    best['unrestricted_dual']=witness
    return best


def verify(n,H,z):
    rows=constraints(n,H)
    x=list(map(F,z['x']))
    value=F(z['value'])
    assert len(x)==len(H) and min(x)>=0 and sum(x)==value
    for row,rhs in rows:
        assert sum(a*b for a,b in zip(x,row))>=rhs
    raw=[(a,1) for a in neighbors(n,H)]+rows
    for field in ['dual','unrestricted_dual']:
        if field not in z:continue
        d={int(k):F(v) for k,v in z[field].items()}
        assert min(d.values())>0 and 0<=min(d) and max(d)<len(raw)
        if field=='dual':
            assert sum(i>=n for i in d)<=1
        assert sum(raw[i][1]*v for i,v in d.items())==F(z['lower'] if field=='dual' else z['value'])
        for j in range(len(H)):
            assert sum(raw[i][0][j]*v for i,v in d.items())<=1


def integral(n,H):
    for k in range(1,len(H)+1):
        for subset in combinations(H,k):
            S=1
            for _ in range(n):
                for z in subset:
                    if S&z:S|=z
            if S==(1<<n)-1:
                return k


if __name__=='__main__':
    db=[]
    for n in range(2,6):
        counts=orbits(n)
        print(n,sum(counts.values()),len(counts),flush=True)
        for H,mult in counts.items():
            z=optimum(n,H)
            verify(n,H,z)
            row=dict(n=n,H=H,count=mult,integer=integral(n,H),**z)
            db.append(row)
            if z['value']!=z['lower']:
                print('gap',n,H,z['value'],z['lower'],flush=True)
    print('end',len(db),sum(d['value']!=d['lower'] for d in db))
    Path('clutter.json').write_text(json.dumps(db,indent=2)+'\n')
