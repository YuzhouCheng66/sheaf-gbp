"""Recheck saved run aggregates. Do not fit models or require private inputs."""
from pathlib import Path
import hashlib
import json
import statistics
from collections import Counter
import optree

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'

def audit():
    for name,root in [('inputs',HERE),('result',OUT)]:
        for line in (OUT/(name+'.sha256')).read_text().splitlines():
            digest,rel=line.split()
            assert Path(rel).name==rel and hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest,rel
    def read(name):
        return json.loads((OUT/(name+'.json')).read_text())
    tri=read('triangle')
    assert len(tri)==15
    for x in tri:
        k=x['k']
        i='csl'.index(x['center'])
        tau=lambda t:t*(t+1)//2
        r=[8*k+4,8*k+6,8*k+6][i]
        a,b=[(2*k+1,k),(k+1,k),(2*k+1,k+1)][i]
        c=x['cost']
        assert c['feedback']==r and c['diag']==r+a+b
        assert c['compressed']==r+tau(a)+tau(b)
        assert c['block']==r+tau(k)+tau(k+1)+(0 if i==1 else tau(b))
        assert x['max_error']<1.e-8
    bb=read('binary')
    for d in bb['regimes']:
        for r in d['routes'].values():
            assert r['max_gaussian_variance_error']<1e-8
            assert r['feedback']['scalars']==r['rank_sum_both_directions']
            assert r['compressed']['scalars']==r['feedback']['scalars']+r['update_rank_sum']
            for mode in ['feedback','compressed','full']:
                assert r[mode]['max_mean_error']<1e-8
    print('Verified the constructed triangle and binary controls.')
    rows=[]
    for name,count,n in [('mfeat',6,6),('sarcos',2,7)]:
        for fold in range(count):
            z=read(name+str(fold))
            assert z['data']['name']==name and z['data']['fold']==fold
            assert len(z['runs'])==2*n
            if name=='sarcos' and not fold:
                assert z['data']['removed_test_input_matches']==4449
            for prior in ('dense','two_factor'):
                group=[r for r in z['runs'] if r['prior']==prior]
                assert sorted(r['s'] for r in group)==list(range(n))
                for r in group:
                    assert r['max_error']<1e-8 and r['items']==64
                    f=r['choices']['3']['plans']['diag']
                    assert r['traffic']=={k:f['cost'][k] for k in r['traffic']}
                    assert r['traffic']['mean']<=r['traffic']['diag']<=r['traffic']['cavity']<=r['traffic']['full']
                    for cap,rec in r['choices'].items():
                        for mode,plan in rec['plans'].items():
                            assert plan['cost'][mode]==min(p['cost'][mode] for p in rec['plans'].values())
                            assert len(plan['edges'])==n-1
                            assert max(Counter(u for e in plan['edges'] for u in e).values())<=int(cap)
                        if not fold and not r['s']:
                            assert rec['oracle']['trees']==sum(1 for _ in optree.prufer_trees(n,0,int(cap)))
                rows.extend(group)
                if not fold:
                    print(name,prior,group[0]['traffic'], 'MSE vs stale',
                          *(round(statistics.mean(r['mse'][k] for r in group),6)
                            for k in ('posterior','stale')))
    print('Conditions',len(rows),'item runs',sum(r['items'] for r in rows),
          'max coordinate disagreement',max(r['max_error'] for r in rows))
    print('Original graph tests',Counter(v['status'] for r in rows for v in r['native']))

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    audit()
