"""Homogeneous price cone and exact entropy inequality witnesses."""
from collections import Counter
from fractions import Fraction as F
from itertools import permutations,combinations
from math import gcd
from pathlib import Path
import json
import entropy

GROUPS=((0,1,2),(0,1,3),(0,2,3))
EDGES=tuple((i,4+j) for j,g in enumerate(GROUPS) for i in g)
GRAPH=dict(n=7,edges=EDGES,active=list(range(4)))
FULL=511


def chains():
    result=set()
    for order in permutations(range(4)):
        for cuts in permutations((1,2,3)):
            L=[]
            for r in range(1,4):
                b=sorted((0,4)+cuts[:r])
                L.append(tuple(sorted(sum(1<<i for i in order[x:y]) for x,y in zip(b,b[1:]))))
            result.add(tuple(L))
    assert len(result)==18
    return sorted(result)


def planes(chain):
    for j,g in enumerate(GROUPS):
        for d in (2,3):
            for group in combinations(g,d):
                bits=sum(1<<i for i in group)
                incidence=tuple(int(i in group and v==j+4) for i,v in EDGES)
                rank=tuple(1-sum(bool(bits&block) for block in p) for p in chain)
                yield (1,)+incidence+rank


def dot(a,b):
    return sum(i*j for i,j in zip(a,b))


def primitive(a):
    d=gcd(*a)
    assert d>0
    return tuple(v//d for v in a)


def rays(chain):
    # Each active mask records equality in every processed halfspace.
    basis=[tuple(int(i==j) for i in range(13)) for j in range(13)]
    R={b:8191^(1<<j) for j,b in enumerate(basis)}
    for idx,w in enumerate(planes(chain),13):
        values={r:dot(w,r) for r in R}
        keep={r:f | (1<<idx if values[r]==0 else 0)
              for r,f in R.items() if values[r]>=0}
        for a,fa in R.items():
            if values[a]<=0:continue
            for b,fb in R.items():
                if values[b]>=0:continue
                shared=fa&fb
                if any(fc&shared==shared for c,fc in R.items() if c!=a and c!=b):
                    continue
                r=primitive(tuple(values[a]*y-values[b]*x for x,y in zip(a,b)))
                keep[r]=shared|(1<<idx)
        R=keep
    return sorted(R)


def project(r):
    return r[:10]+(r[10]+2*r[11]+3*r[12],)


def symmetry():
    for p in permutations((1,2,3)):
        pi=(0,)+p
        idx=[]
        for i,v in EDGES:
            g=tuple(sorted(pi[t] for t in GROUPS[v-4]))
            idx.append(1+EDGES.index((pi[i],4+GROUPS.index(g))))
        yield [0]+idx+[10]


def canonical(q):
    return min(tuple(q[i] for i in p) for p in symmetry())


def objective(q):
    obj=Counter()
    for i in range(7):
        obj[sum(1<<e for e,uv in enumerate(EDGES) if i in uv)]+=q[0]
    for t,x in enumerate(q[1:10]):
        obj[1<<t]+=x
    return obj


def verify(q,cert):
    obj=objective(q)
    val=3*obj[FULL]-6*q[0]
    a=Counter()
    for t,m in cert.items():
        i=int(t)
        assert 0<=i<len(SYSTEM) and F(m)>0
        c,b=SYSTEM[i]
        val+=F(m)*(b-3*c.get(FULL,0))
        for j,x in c.items():
            if 0<j<FULL:a[j]+=F(m)*x
    assert all(a[i]==obj[i] for i in range(1,FULL))
    return val


SYSTEM=list(entropy.constraints(GRAPH))


def matrix():
    import numpy as np
    from scipy.sparse import csr_matrix
    ii=[];jj=[];vv=[];b=[]
    for t,(a,d) in enumerate(SYSTEM):
        for i,x in a.items():
            if 0<i<FULL:ii.append(t);jj.append(i-1);vv.append(-x)
        b.append(3*a.get(FULL,0)-d)
    return csr_matrix((vv,(ii,jj)),shape=(len(b),FULL-1)),np.array(b)

def solve(q,W,b):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix,vstack
    obj=objective(q)
    c=np.array([obj[i] for i in range(1,FULL)])
    lp=linprog(c,A_ub=W,b_ub=b,bounds=(None,None),method='highs')
    assert lp.success
    target=q[-1]+6*q[0]
    def pack(x):
        return {int(i):str(F(float(x[i])).limit_denominator(1000000)) for i in np.flatnonzero(x>1.e-8)}
    def witness(d):
        val=verify(q,d)
        return dict(q=q,certificate=d,lower=str(val))
    try:
        return witness(pack(-lp.ineqlin.marginals))
    except AssertionError:
        pass
    C=vstack((W.T,csr_matrix([b]))).tocsr()
    for seed in range(12):
        weights=np.ones(len(b)) if seed==0 else 1+np.random.default_rng(seed).random(len(b))
        t=linprog(weights,A_eq=C,b_eq=np.r_[-c,-min(target,lp.fun)],method='highs')
        if not t.success:continue
        try:
            return witness(pack(t.x))
        except AssertionError:
            continue
    return dict(q=q,uncertified=float(lp.fun-6*q[0]))


if __name__=='__main__':
    archive=[(chain,rays(chain)) for chain in chains()]
    projected={project(r) for _,R in archive for r in R}
    queries=sorted({canonical(q) for q in projected if q[-1]})
    print('rays',sum(len(R) for _,R in archive),'projected',len(projected),
          'checks',len(queries),flush=True)
    W,b=matrix()
    checks=[]
    for i,q in enumerate(queries):
        row=solve(q,W,b)
        checks.append(row)
        if 'lower' not in row or F(row['lower'])<q[-1]:
            print('miss',i,q,row.get('lower'),row.get('uncertified'),flush=True)
        if (i+1)%20==0:print('completed',i+1,flush=True)
    Path('cone.json').write_text(json.dumps(dict(rays=archive,checks=checks),separators=(',',':'))+'\n')
