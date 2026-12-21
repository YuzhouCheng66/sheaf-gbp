"""Polymatroid relaxation for edge transcripts conditioned on a total."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path
import json
import cut_audit as ca


def cases():
    for n,k in [(5,3),(6,3),(6,4)]:
        possible=[(i,j) for i,j in combinations(range(n),2) if j>=k]
        labs=[a+b for a,b in product(permutations(range(k)),permutations(range(k,n)))]
        seen=set()
        for m in range(n-1,9):
            for E in combinations(possible,m):
                if E in seen or not any(i>=k for i,j in E):
                    continue
                if any(sum(v in e for e in E)<2 for v in range(k,n)):
                    continue
                if not ca.connected(set(range(n)),E):
                    continue
                for p in labs:
                    seen.add(tuple(sorted(tuple(sorted((p[i],p[j]))) for i,j in E)))
                yield 'adjacent',n,list(E),set(range(k))
    _,n,E,A=next(ca.instances())
    yield 'extra',n,E+[(4,5)],A


def rhs(E,A,n,M):
    lab=list(range(n))
    for i,(u,v) in enumerate(E):
        if M>>i&1:continue
        x,y=lab[u],lab[v]
        if x!=y:
            lab=[x if t==y else t for t in lab]
    return len(set(lab[i] for i in A))-1


def constraints(row):
    E=row['edges']; A=row['active']; n=row['n']
    m=len(E); full=(1<<m)-1
    for i in range(m):
        a=1<<i
        yield {full:1,full^a:-1},0
        for j in range(i):
            b=1<<j
            for z in range(full+1):
                if z&(a|b)==0:
                    yield {z|a:1,z|b:1,z:-1,z|a|b:-1},0
    for z in range(1,full):
        r=rhs(E,A,n,z)
        if r:yield {z:1},r


def target(row):
    E=row['edges']
    return Counter(sum(1<<i for i,e in enumerate(E) if v in e) for v in range(row['n']))


def verify(row):
    ca.verify(row)
    a=len(row['active'])-1
    full=(1<<len(row['edges']))-1
    obj=target(row)
    y={int(i):F(w) for i,w in row['certificate'].items()}
    assert all(w>0 for w in y.values())
    tally=Counter()
    value=a*obj[full]
    for t,(c,r) in enumerate(constraints(row)):
        if t in y:
            weight=y.pop(t)
            value+=weight*(r-c.get(full,0)*a)
            for j,w in c.items():
                if 0<j<full:tally[j]+=weight*w
    assert not y and all(tally[i]==obj[i] for i in range(1,full))
    assert value-a==F(row['lower'])<=F(row['lp'])


def solve(row):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    full=(1<<len(row['edges']))-1
    a=len(row['active'])-1
    obj=target(row)
    jj=[];ii=[];vv=[];b=[]
    for t,(c,r) in enumerate(constraints(row)):
        for j,w in c.items():
            if 0<j<full:
                ii.append(t);jj.append(j-1);vv.append(-w)
        b.append(c.get(full,0)*a-r)
    W=csr_matrix((vv,(ii,jj)),shape=(len(b),full-1))
    lp=linprog([obj[i] for i in range(1,full)],A_ub=W,b_ub=b,bounds=(None,None),method='highs')
    assert lp.success
    rat=lambda x:str(F(float(x)).limit_denominator(1000000))
    row['lower']=rat(lp.fun+a*obj[full]-a)
    row['certificate']={i:rat(-v) for i,v in enumerate(lp.ineqlin.marginals) if v< -1.e-8}
    try:
        verify(row)
        return
    except AssertionError:
        print("reconstruct a sparse nonnegative dual",row["lower"],row["lp"],flush=True)
    # If a degenerate numerical basis has large rational denominators, seek
    # a different optimal certificate with less cancellation.
    from scipy.sparse import vstack
    C=vstack((W.T,csr_matrix([b]))).tocsr()
    d=[-obj[i] for i in range(1,full)]+[-float(F(row['lower']))-a+a*obj[full]]
    for seed in range(8):
        weights=np.ones(len(b)) if seed==0 else 1+np.random.default_rng(seed).random(len(b))
        t=linprog(weights,A_eq=C,b_eq=d,method='highs')
        if not t.success:continue
        row['certificate']={i:rat(v) for i,v in enumerate(t.x) if v>1.e-8}
        try:
            verify(row)
            return
        except AssertionError:
            continue
    raise ValueError("no rational certificate")


if __name__=='__main__':
    rows=[]
    for e in cases():
        row=ca.calculate(*e)
        solve(row)
        print(len(rows),e[1],len(e[2]),row['lower'],row['lp'],row['steiner'],flush=True)
        rows.append(row)
    Path('entropy.json').write_text(json.dumps(rows,indent=1)+'\n')
