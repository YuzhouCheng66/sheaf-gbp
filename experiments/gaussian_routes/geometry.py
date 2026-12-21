"""Conditional geometry ensembles. Integer distances and rational certificates."""
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import random
from cut_audit import calculate, connected, verify

SEED = 3840213


def draws():
    rng = random.Random(SEED)
    for p in (6,10,14,0):
        for radius in ((30,45,60) if p else (35,50,65)):
            accepted = 0
            attempts = 0
            while accepted < (300 if p else 100):
                attempts += 1
                points = [(rng.randrange(1000001),rng.randrange(1000001)) for _ in range(10+p)]
                def dist(i,j):
                    return sum((a-b)**2 for a,b in zip(points[i],points[j]))
                bound = (radius*10000)**2
                if p:
                    sets = [tuple(j for j in range(10) if dist(i,j)<=bound)
                            for i in range(10,p+10)]
                    if not all(sets):
                        continue
                    near = [min(row,key=lambda j:dist(i,j)) for i,row in enumerate(sets,10)]
                    yield p,radius,accepted,attempts,sets,near
                else:
                    E = [(i,j) for i,j in combinations(range(10),2) if dist(i,j)<=bound]
                    if not connected(set(range(10)),E):
                        continue
                    yield p,radius,accepted,attempts,E,None
                accepted += 1


def cover(sets):
    sets = list(map(set,sets))
    for k in range(1,11):
        for subset in combinations(range(10),k):
            if all(row.intersection(subset) for row in sets):
                return k


def greedy(sets):
    left = list(sets)
    n = 0
    while left:
        j = max(range(10),key=lambda i:sum(i in row for row in left))
        left = [row for row in left if j not in row]
        n += 1
    return n


def bfs(edges):
    parent = {0:None}
    order = [0]
    for u in order:
        for v in range(10):
            if v not in parent and tuple(sorted((u,v))) in edges:
                order.append(v)
                parent[v] = u
    assert len(order)==10
    used = set()
    for z in range(5):
        while z:
            used.add(z)
            z = parent[z]
    return len(used)


def solve(sets):
    import numpy as np
    from scipy.optimize import linprog
    M = np.array([[int(i in row) for i in range(10)] for row in sets])
    opt = linprog(np.ones(10), A_ub=-M,b_ub=-np.ones(len(sets)),method='highs')
    assert opt.success
    def rat(values):
        return [str(F(float(v)).limit_denominator(1000000)) for v in values]
    return dict(integer=cover(sets), x=rat(opt.x), y=rat(-opt.ineqlin.marginals))


def verify_one(key,record):
    p,radius,i,attempts,edges,near = key
    assert record['draw']==[p,radius,i,attempts]
    item = record['certificate']
    if p:
        x = list(map(F,item['x']))
        y = list(map(F,item['y']))
        assert len(x)==10 and len(y)==p
        assert min(x+y)>=0 and sum(x)==sum(y)
        assert all(sum(x[j] for j in row)>=1 for row in edges)
        assert all(sum(v for row,v in zip(edges,y) if j in row)<=1 for j in range(10))
        opt = cover(edges)
        assert opt==item['integer'] and sum(x)<=opt<=min(greedy(edges),len(set(near)))
        sizes = [10+p,p+len(set(near)),p+greedy(edges),p+opt,p+sum(x)]
    else:
        assert item['active']==list(range(5)) and item['n']==10
        assert list(map(tuple,item['edges']))==edges and item['case']=='unit_disk'
        verify(item)
        sizes = [9,bfs(edges),None,item['steiner'],F(item['lp'])]
        assert sizes[1]>=sizes[3]
    return [42*sizes[0]+28*value if value is not None else None for value in sizes]


if __name__=='__main__':
    out = []
    for key in draws():
        p,r,i,attempts,edges,_ = key
        value = solve(edges) if p else calculate('unit_disk',10,edges,set(range(5)))
        row = dict(draw=[p,r,i,attempts],certificate=value)
        verify_one(key,row)
        out.append(row)
        if (i+1)%100==0:
            print(p,r,i+1,attempts,flush=True)
    Path('geometry.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
