"""Offline replication of packet lengths, costs, held-out curves and dual checks."""
from itertools import combinations, product
from statistics import mean
from functools import lru_cache
from math import isclose, log2
from check_followups import check


@lru_cache(None)
def bytes_sent(vector_count, nprecision, span, b, p):
    vectors = (1+vector_count*((1<<b)-1))**7
    precisions = (1+span*((1<<p)-1))**nprecision
    combinations = vectors * precisions
    if combinations == 1:
        return 0
    # Bound the 128th power from above and below by repeated squaring
    # with outward rounding. Fall back to exact powers when necessary.
    lo = hi = combinations
    scale = 0
    for _ in range(7):
        drop = max(0, hi.bit_length()-96)
        lo = (lo >> drop)**2
        hi = ((hi+(1 << drop)-1) >> drop)**2
        scale = 2*(scale+drop)
    # ceil(log2(n * 2**scale)) = ceil(log2(n)) + scale for integer n.
    size = ((lo-1).bit_length()+scale+7)//8
    if size != ((hi-1).bit_length()+scale+7)//8:
        size = ((combinations**128-1).bit_length()+7)//8
    return size+16


def run():
    d = check('score')['score']
    assert d['checked']==128*31
    C = {int(j):v for j,v in d['columns'].items()}
    assert set(C)==set(range(8,15))
    wires = {(i,j):vec for i,j,vec in d['factors']}
    a = {i:[j for j in C if ((j-7)&i).bit_count()%2] for i in range(1,8)}
    assert set(wires)=={(i,j) for i in a for j in a[i]}
    assert all(len(v)==4 and max(map(abs,v))==1 for v in wires.values())
    assert min(len(z) for k in range(1,8) for z in combinations(C,k)
               if all(set(z).intersection(y) for y in a.values()))==3
    for i in a:
        assert len(a[i])==4
        for r,s in product(range(4),repeat=2):
            assert sum(C[j][r]*wires[i,j][s] for j in a[i])==int(r==s)
    chosen = {i:min(set(a[i]).intersection([8,9,11])) for i in a}
    routes = {'code':[], 'tree':[], 'star':[]}
    for i in a:
        routes['tree'].extend([(1,28,1),(14,28,7)])
        routes['code'].append((14,28,7))
        for j in a[i]:
            routes['code'].append((int(j==chosen[i]),7,sum(map(abs,wires[i,j]))))
    for j in C:
        k = list(chosen.values()).count(j)
        weight = sum(sum(map(abs,wires[i,j])) for i in a if j in a[i])
        routes['code'].extend([(k+1,7,weight),(14-k,28,8)])
        routes['tree'].extend([(k+1,28,k),(14-k,28,8-k)])
    routes['star'] = [(1,28,1),(14,28,7),(1,28,0),(14,28,8)]*7
    widths=list(product(range(31),repeat=2))
    assert all(len(x)==961 for x in d['costs'].values())
    for ix,(b,p) in enumerate(widths):
        for k,route in routes.items():
            price = sum(bytes_sent(*spec,b,p) for spec in route)/16
            assert price==d['costs'][k][ix]
        for k,h in [('ideal_tree',10), ('ideal_star',7)]:
            cost=98*(b+log2(14*(2**b-1)+1))+28*(h*(p+log2(7*(2**p-1)+1))+
                                                (14-h)*log2(8*(2**p-1)+1))
            assert isclose(cost,d['costs'][k][ix],abs_tol=1.e-10)
    val=d['validation']
    test=d['test']
    assert val['n']==4096 and len(test)==10 and all(r['n']==512 for r in test)
    assert len({r['seed'] for r in [val]+test})==11

    def risk(row):
        assert len(row['components'])==31 and max(row['errors'])<3.e-14
        return [0.5*(c+v+(w-v)*2**(-2*b)) for b,p in widths for c,v,w in [row['components'][p]]]
    trials = [risk(row) for row in test]
    average = list(map(mean,zip(*trials)))
    for mode,plans in d['plans'].items():
        assert [r['F'] for r in plans]==list(range(10000,20001,2000))
        x = d['costs'][mode]
        y = average if mode.startswith('ideal') else risk(val)
        for item in plans:
            (u,alpha),(v,beta) = item['mix']
            assert min(alpha,beta)>=0 and isclose(alpha+beta,1)
            assert isclose(x[u]*alpha+x[v]*beta,item['F'])
            # The line through the two selected points must be a supporting
            # hyperplane below all 961 choices. This certifies optimality.
            slope = (y[v]-y[u])/(x[v]-x[u])
            assert slope<0
            for xx,yy in zip(x,y):
                assert yy >= y[u]+slope*(xx-x[u])-1.e-9*y[u]
            assert len(item['tests'])==10
            for trial,total in zip(trials,item['tests']):
                assert isclose(alpha*trial[u]+beta*trial[v],total,rel_tol=1e-10)
            assert isclose(item['risk'],mean(item['tests']),rel_tol=1e-10)
        print(mode,'log2 decrease per kbit',-log2(plans[-1]['risk']/plans[0]['risk'])/10)
    for i,v in enumerate(d['plans']['code']):
        ref=d['plans']['ideal_tree'][i]
        gains=[1-x/y for x,y in zip(v['tests'],ref['tests'])]
        print(v['F'], 'relative to optimistic tree',1-v['risk']/ref['risk'], (min(gains),max(gains)))
        assert (min(gains)>0 if i>=2 else max(gains)<0)
    print('Verified integer basis, packet lengths, budgets and held-out risks.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
