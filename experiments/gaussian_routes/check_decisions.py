"""Independently check packet prices, validation decisions and score identities."""
from collections import Counter
from math import isclose,isfinite
from functools import lru_cache
from itertools import product
from check_field_bridge import REGIONS,CAPS,size,raw_symbols,B
from check_followups import check

W=(0,2,3,4,5,6,8,10,12,16)


@lru_cache(None)
def internal(rotate,b,u,mask):
    loads=Counter()
    for g in REGIONS:
        n=len(g); root=g[0]
        block=B//n if rotate else B
        for center in g if rotate else g[:1]:
            for x in g[1:]:
                k=n-1 if x==center else 1
                nxt=root if x==center else center
                down=0 if mask==-1 else 2*((mask or n)-k)
                loads[x,nxt]+=size(raw_symbols(b)**k,block)
                loads[nxt,x]+=size(2**(down+n*u),block)
    return max(loads.values()),sum(loads.values())


@lru_cache(None)
def price(method,rotate,b,w,u):
    high,total=internal(rotate,b,u,0 if method=='local' else -1 if method=='ridge' else 7)
    for i in [3,4]:
        n=7-i
        if method=='local':v=0
        elif method=='raw':v=size(raw_symbols(b)**i,B)
        elif method=='ridge':v=size(2**(w*n),B)
        else:
            k=n if method=='full' else min(n,method)
            v=size(2**(2*i),B)+size(2**(w*k),B)
        total+=v
        high=max(high,v)
    return high/B,total/B


def key(doc,row):
    b,w,u,loss,*_=doc['grid'][row['idx']]
    p,t=row['price']
    return loss,t,p,doc['method'],b,w,u


def run():
    data=check('decisions')['decisions']
    assert [d['fold'] for d in data]==[0,1]
    results=[]
    for d in data:
        docs={v['method']:v for v in d['records']}
        assert len(d['records'])==len(docs)==8
        assert set(docs)==set(['local','raw','full','ridge',1,2,3,4])
        expected=docs['raw']['oracle_test']
        for m in ['full',4]:
            assert all(isclose(i,j,abs_tol=1.e-10) for i,j in zip(expected,docs[m]['oracle_test']))
        def scores(z,y):
            assert len(z)==3 and all(isfinite(v) for v in z)
            assert 0<=z[0]<=1 and z[-1]>=0
            assert isclose(z[0]+2*z[1],y[0]+2*y[1],abs_tol=1.e-10)
        for m,a in docs.items():
            grid=a['grid']
            assert [tuple(r[:3]) for r in grid]==list(product(W,[0] if m in ['local','raw'] else W,W))
            for r in grid:scores(r[3:],docs['raw']['oracle_val'])
            assert len(a['rows'])==len(CAPS)*2
            for ((rot,(axis,cap)),r) in zip(product([False,True],CAPS),a['rows']):
                assert (r['rotate'],r['axis'],r['cap'])==(rot,axis,cap)
                ix=int(axis=='total')
                def rowkey(i):
                    p,t=price(m,rot,*grid[i][:3])
                    return grid[i][3],t,p,i
                best=min((i for i,t in enumerate(grid) if price(m,rot,*t[:3])[ix]<=cap),key=rowkey)
                assert best==r['idx'] and list(price(m,rot,*grid[best][:3]))==r['price']
                scores(r['test'],expected)
        print('split',d['fold'],'unquantized Gaussian/ridge',expected,docs['ridge']['oracle_test'])
        for j,(axis,cap) in enumerate(CAPS):
            allplans={}
            for rot in [False,True]:
                i=j+int(rot)*len(CAPS)
                def order(m):
                    return key(docs[m],docs[m]['rows'][i])
                rank=min(range(1,5),key=order)
                for m in ['local','raw','full','ridge',rank,4]:
                    a=docs[m]; r=a['rows'][i]
                    if cap==24:
                        print(rot,m,a['grid'][r['idx']][:3],*['%.7f'%v for v in r['test']],
                              '%.2f %.2f'%tuple(r['price']))
                    allplans[m,rot]=(order(m),r['test'][0])
                allplans['adaptive',rot]=allplans[rank,rot]
            winner=min([False,True],key=lambda b:allplans['ridge',b][0])
            result=[allplans[m,b][1] for m,b in [('adaptive',True),('adaptive',False),('full',False),
                    ('full',True),('raw',True),('ridge',winner),('local',True),(4,True)]]
            results.append((axis,result))
            print(axis,cap,'chosen ridge rotation',winner,'scores',*[round(v,7) for v in result])
        for axis in ['peak','total']:
            rows=[r for x,r in results[-len(CAPS):] if x==axis]
            print(axis,'wins',*[sum(r[0]<r[i]-1.e-12 for r in rows) for i in range(1,8)])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
