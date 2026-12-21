"""Certify fractional routing plans, price and interpolation on saved grids."""
from collections import Counter
from math import isfinite, isclose
from itertools import product
from functools import lru_cache
from check_followups import check

GRID = list(product(range(17),repeat=2))


@lru_cache(None)
def prices(n,count,multiplicity):
    peak,total=[],[]
    length=120*n
    assert length%count==0
    for b,p in GRID:
        if b+p==0:
            peak.append(0.)
            total.append(0.)
            continue
        width = ((1+(n-1)*((1<<b)-1))**3 * (1+(n-1)*((1<<p)-1))**6)**(length//count)
        byte_count = 16+((width-1).bit_length()+7)//8
        peak.append(8*byte_count*multiplicity/length)
        total.append(2*(n-1)*byte_count*count/length)
    return peak,total


def verify_graph(n,trees,name):
    counts=Counter()
    for tree in trees:
        reached={0}
        assert len(tree)==n-1
        for u,v in tree:
            assert 0<=u<v<n
            counts[u,v]+=1
        for _ in range(n):
            for u,v in tree:
                if {u,v}&reached:
                    reached.update([u,v])
        assert len(reached)==n
    assert len(set(counts.values()))==1
    # Equal edge loads certify the singleton partition bound.
    assert len(counts)==dict(path=n-1,ring=n,radius2=2*n,complete=n*(n-1)//2)[name]
    for i,j in counts:
        assert (j-i==1 if name=='path' else
                min(j-i,n+i-j)<=dict(ring=1,radius2=2,complete=n)[name])
    return prices(n,len(trees),max(counts.values()))


def run():
    records=check('bw')['bandwidth']
    assert [(x['name'],x['fold']) for x in records]==[(n,i) for n in ('sarcos','mfeat') for i in (0,1)]
    for row in records:
        n=row['sites']
        assert n==(7 if row['name']=='sarcos' else 6)
        assert row['minimum_svd']>0 and min(row['ranges'])>0
        costs={k:verify_graph(n,trees,k) for k,trees in row['trees'].items()}
        tv=row['test']
        assert tv['rows']==(400 if n==6 else [4449,8897][row['fold']])
        for v in (row['test'],row['validation']):
            assert len(v['grid'])==len(GRID)
            for entry in v['grid']:
                assert len(entry)==5 and all(isfinite(z) and z>=0 for z in entry)
                assert entry[-2]<=entry[-1]<=v['rows']
        print(row['name'],row['fold'],'exact mse', tv['exact_mse'],'clip count',sum(tv['clips']))
        assert set(row['runs'])=={'path','path_oracle','ring','radius2','radius2_equal','complete'}
        for method,runs in row['runs'].items():
            pk,tot=costs[method.split('_')[0]]
            fit=tv if method=='path_oracle' else row['validation']
            vals=[v[0] for v in fit['grid']]
            eligible=[i for i,(b,p) in enumerate(GRID) if method!='radius2_equal' or b==p]
            assert [r['F'] for r in runs]==[24,32,40,48,56,64,80,96]
            for r in runs:
                mix=r['mix']
                assert 1<=len(mix)<=2 and all(i in eligible and 0<=w<=1 for i,w in mix)
                assert isclose(sum(w for i,w in mix),1.)
                def mean_value(z):
                    return sum(z[i]*w for i,w in mix)
                for actual,data in [(r['peak'],pk),(r['bytes'],tot),*zip(r['test'],zip(*tv['grid']))]:
                    assert isclose(actual,mean_value(list(data)),abs_tol=1.e-15)
                assert r['peak']<=r['F']+1.e-10
                if len(mix)==2:
                    i,j = [x[0] for x in mix]
                    slope=(vals[j]-vals[i])/(pk[j]-pk[i])
                    assert slope<=0 and isclose(r['peak'],r['F'])
                    assert all(vals[u]>=vals[i]+(pk[u]-pk[i])*slope-1.e-13 for u in eligible)
                else:
                    assert mean_value(vals)==min(vals[i] for i in eligible)
            a=runs[3]
            print(method,'KL',format(a['test'][0],'.6g'),'mse',round(a['test'][1],7),
                  'vs full',format(a['test'][2],'.5g'),'repairs',a['test'][3:],
                  'bytes',round(a['bytes'],4),[(GRID[i],round(w,4)) for i,w in a['mix']])
        # Post hoc equal-total-byte control. The grids are unchanged.
        for budget in (12*(n-1),24*n):
            results = []
            for method in ('path','radius2'):
                prices_total=costs[method][1]
                vals=[v[0] for v in row['validation']['grid']]
                from bandwidth import mixture
                mix=mixture(prices_total,vals,budget)
                assert sum(w*prices_total[i] for i,w in mix)<=budget+1.e-10
                results.append(sum(w*tv['grid'][i][0] for i,w in mix))
            print('Equal total bytes',budget,'tree, radius2',*results)
        for ref in ('path_oracle','ring','radius2_equal'):
            gains=[1-a['test'][0]/b['test'][0] for a,b in zip(row['runs']['radius2'],row['runs'][ref])]
            print('radius2 vs',ref, [round(100*x,3) for x in gains])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
