"""Audit matched communication, all coordinate grids, and nested menus."""
from itertools import combinations
from math import isclose,isfinite
from check_followups import check
from check_decisions import price,key


def close(a,b):
    assert isclose(a,b,abs_tol=1.e-10),(a,b)


def feasible(n,name):
    for j in range(1,n+1):
        subsets=combinations(range(n),j) if name=='native' else [tuple(range(j))]
        for idx in subsets:
            for div in combinations(range(1,12),j-1):
                yield idx,tuple(y-x for x,y in zip((0,)+div,div+(12,)))


def run(which):
    docs=check('decisions')['decisions']
    if which!='matched':
        menu=check('menu')['menu']
        import hashlib
        from check_followups import HERE
        digest=hashlib.sha256((HERE/'decisions/decisions.json').read_bytes()).hexdigest()
        assert digest+'  decisions.json' in (HERE/'menu.pbs').read_text()
        assert len(menu['simulation'])==4 and len(menu['runs'])==len(docs)==2
        for lo,hi,integral,sim,se in menu['simulation']:
            assert 0<=lo<hi<1 and abs(integral-sim)<6*se
        for doc,test in zip(docs,menu['runs'],strict=True):
            assert test['fold']==doc['fold']
            assert test['validation_rows']==doc['metadata']['n_valid']
            assert test['test_rows']==doc['metadata']['n_test']
            assert 0<test['unique']<=test['validation_rows']
            primary=test['rank']
            records={r['method']:r for r in doc['records']}
            assert primary==min(range(1,5),key=lambda m:key(records[m],records[m]['rows'][9]))
            print('Fold',test['fold'],'primary rank',primary,'mask pairs',test['unique'])
            assert len(test['audit'])==40 and len(test['curves'])==24
            curves={(q['method'],q['which']):q for q in test['curves']}
            assert len(curves)==24
            for (m,q),v in curves.items():
                assert len(v['rows'])==16
                assert all(0<=x<=1 for x in v['rows'])
                if q in ('cca','baseline'):
                    for r,x in zip(records[m]['rows'],v['rows'],strict=True):close(x,r['test'][0])
                if m==primary:
                    print(q,'exact',v['exact'][0],'24-bit',v['rows'][9])
                if m==4:close(v['exact'][0],records['full']['oracle_test'][0])
            for e in test['audit']:
                a=e['history']
                assert 0<=e['worst']<1.e-9 and min(a)>-1.e-10
                assert len(a)==(6 if e['which'] in ('mm','iter') else 1)
                assert all(y<=x+1.e-9 for x,y in zip(a,a[1:]))
                if e['rank']>=e['n']:assert max(a)<1.e-9
                if e['rank']==primary:print(e['n'],e['which'],a[0],a[-1])
            base=curves[primary,'cca']['rows'][9]
            for name,(gap,l,h) in test['intervals'].items():
                m,i,q=name.split('-')
                close(gap,curves[int(m) if m.isdigit() else m,q]['rows'][int(i)]-base)
                assert all(isfinite(x) for x in (gap,l,h)) and l<=h
                print(name,'minus chosen',round(gap,8),round(l,8),round(h,8))
            for m in range(1,5):
                print('times',m,[(q,round(t,3)) for r,q,t in test['seconds'] if m==r])
    if which!='menu':
        data=check('matched')['matched']
        assert len(data)==2
        for fold,d in enumerate(data):
            assert d['fold']==fold
            assert tuple(d['prices'])==price(2,True,6,6,6)==price(3,True,6,4,6)
            print('Matched',fold,d['prices'])
            assert set(d['results'])=={'native','cca','mm'}
            for name,v in d['results'].items():
                total=0.
                for n,region in zip((3,4),v['regions'],strict=True):
                    grid=region['grid']
                    assert [(tuple(i),tuple(b)) for loss,i,b in grid]==list(feasible(n,name))
                    best=min(range(len(grid)),key=grid.__getitem__)
                    assert best==region['selected'] and 0<=region['test']<=1
                    assert all(0<=loss<=1 for loss,_,_ in grid)
                    print(n,name,len(grid),grid[best],region['test'])
                    total+=n*region['test']/7
                close(total,v['test'])
                print(name,'total',total,'interval',d['intervals'].get(name))
                if name!='native':
                    gap,l,h=d['intervals'][name]
                    close(gap,total-d['results']['native']['test'])
                    assert l<=h


if __name__=='__main__':
    import sys
    if not __debug__:raise SystemExit('Enable assertions')
    run(sys.argv[1] if len(sys.argv)>1 else 'both')
