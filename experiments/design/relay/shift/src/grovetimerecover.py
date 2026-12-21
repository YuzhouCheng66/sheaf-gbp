# The timing computation wrote fold labels 0,6,7,8. Its original manifest expected shard labels 0..3.
from grovecore import *
for i in [0,6,7,8]:
    data=lambda name:list(csv.DictReader(open(ROOT/('grove-'+name+str(i)+'.csv'))))
    a=data('timing');b=data('profile')
    for src in {z['src']for z in b}:
        ref=float(next(r['certificate']for r in b if r['src']==src and r['method']=='pooled_opt' and r['noisy']=='1'))
        for m in ('cap','full','refine','refine_with_price'):
            t=[r for r in a if r['src']==src and r['method']==m]
            assert sorted(int(r['rep'])for r in t)==list(range(7))
            assert min(float(r['seconds'])for r in t)>0.
            if m.startswith('refine'):assert max(abs(float(r['bound'])-ref)for r in t)<1.e-6
    print(i,len(a))
    assert len(a)==(6 if i<=6 else 1)*28
