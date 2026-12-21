"""Unequal distances in two-port substitutions. See STRETCH.md."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path
import json
import random
import numpy as np
from scipy.optimize import linprog


def cases():
    r=random.Random(492186)
    trip=list(combinations(range(4),3))
    def build(sets,lengths):
        vals=iter(lengths)
        return [[next(vals) if i in g else 0 for i in range(4)] for g in sets]
    for b in product((1,2),repeat=9):
        yield 'binary',build(trip[:3],b)
    for _ in range(128):
        yield 'rooted',build(trip[:3],(2 if i==0 else r.randint(2,12) for g in trip[:3] for i in g))
    for remote in product((2,3,8),repeat=3):
        vals=(2,)+remote
        yield 'structured',build(trip[:3],(vals[i] for g in trip[:3] for i in g))
    for _ in range(128):
        yield 'triples',build(trip,(r.randint(1,6) for _ in range(12)))


def hierarchies():
    for order in permutations(range(4)):
        for sequence in permutations(range(1,4)):
            cuts={0,4}
            chain=[]
            for split in sequence:
                cuts.add(split)
                points=sorted(cuts)
                p=tuple(sorted(sum(1<<i for i in order[u:v]) for u,v in zip(points,points[1:])))
                chain.append(p)
            yield order,chain


PARTS=sorted({p for _,chain in hierarchies() for p in chain})
assert len(PARTS)==14
RHS=np.array([len(p)-1 for p in PARTS])
RANK=np.array([[sum(bool(c&b) for b in p)-1 for p in PARTS] for c in range(16)])


def rat(x):
    q=F(float(x)).limit_denominator(100000)
    assert abs(float(q)-x)<1.e-7
    return q


def mst(stars,absolute):
    best={1:0}
    for m in range(1,16):
        if m not in best:continue
        for (_,c),a in zip(stars,absolute):
            if m&c and (m|c)!=m:
                best[m|c]=min(best.get(m|c,10**6),best[m]+a)
    return best[15]


def solve(family,columns):
    s=min(x for g in columns for x in g if x)
    stars=[]
    absolute=[]
    for j,g in enumerate(columns):
        for c in range(1,16):
            vals=[x for i,x in enumerate(g) if c>>i&1]
            if len(vals)>=2 and min(vals)>0:
                stars.append((j,c))
                absolute.append(sum(vals))
    cost=np.array([v-(c.bit_count()-1)*s for (_,c),v in zip(stars,absolute)])
    A=RANK[[c for j,c in stars]]
    result=linprog(cost,A_ub=-A.T,b_ub=-RHS,method='highs')
    assert result.success
    target=rat(result.fun)
    x=[[j,c,str(rat(u))] for (j,c),u in zip(stars,result.x) if u>1.e-7]
    y=[[list(p),str(rat(u)/s)] for p,u in zip(PARTS,-result.ineqlin.marginals) if u>1.e-7]
    best=F(-1)
    seen=set()
    for order,chain in hierarchies():
        anchors=tuple(next(i for i in order if g[i]) for g in columns)
        key=(anchors,tuple(chain))
        if key in seen:continue
        seen.add(key)
        # Absolute units, divided by s only when saving the dual.
        rhs=cost-np.array([(columns[j][anchors[j]]-s) if c>>anchors[j]&1 else 0 for j,c in stars])
        cols=[PARTS.index(p) for p in chain]
        d=linprog(-RHS[cols],A_ub=A[:,cols],b_ub=rhs,method='highs')
        assert d.success
        score=rat(-d.fun)
        assert score<=target
        if score>best:
            best=score
            strongest=[[list(p),str(rat(u)/s)] for p,u in zip(chain,d.x) if u>1.e-7]
            layout=order
        if best==target:break
    return {'family':family,'columns':columns,'k':4,'x':x,'y':y,'z':strongest,
            'order':layout,'beta':str(3*s+target),'bound':str(3*s+best),
            'tree':str(mst(stars,absolute))}


if __name__=='__main__':
    rows=[]
    for family,cols in cases():
        row=solve(family,cols)
        rows.append(row)
        if len(rows)%50==0:print(len(rows),family,row['beta'],row['bound'],row['tree'],flush=True)
    for name in ('binary','rooted','structured','triples'):
        group=[r for r in rows if r['family']==name]
        print(name,len(group),sum(v['beta']==v['bound'] for v in group),sum(v['beta']!=v['tree'] for v in group))
    Path('stretch.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
