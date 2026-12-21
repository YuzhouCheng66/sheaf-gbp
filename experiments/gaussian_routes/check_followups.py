"""Offline checks for all follow-ups. Standard library only."""
from pathlib import Path
import json
import hashlib
import statistics as st
from math import comb,exp

HERE=Path(__file__).resolve().parent

def check(folder):
    target=HERE/folder
    for f,dir_ in [('inputs',HERE), ('result',target)]:
        files=[]
        for row in (target/(f+'.sha256')).read_text().splitlines():
            digest,name=row.split()
            assert Path(name).name==name and name not in files
            assert hashlib.sha256((dir_/name).read_bytes()).hexdigest()==digest,name
            files.append(name)
    assert sorted(files)==sorted(x.name for x in target.glob('*.json'))
    return {p[:-5]:json.loads((target/p).read_text()) for p in files}


def geometry():
    scale=check('scale')
    rev=scale['degree']['cases'][0]['comparisons']['reversal']
    assert rev['parallel_before_after']==[6,4] and rev['parallel_control_cost']==5
    a=rev['same_labelled_degrees_control_path']
    b=rev['rewired_path']
    assert all(sum(i in e for e in a)==sum(i in e for e in b) for i in range(4))
    assert rev['budget_4_control_best']<rev['budget_4_rewired_best']<rev['budget_6_rewired_best']
    z=scale['spectral']['runs']
    trials=0
    for x in z:
        n=x['n']
        assert x['topology']['directed_packets']==2*(n-1)
        for test in x['trials']:
            for m in test['methods'].values():
                trials+=1
                assert m['bits_with_headers']==m['bits']+64*(n-1)
                for name,limit in zip(['natural_error','mean_error','cov_frobenius_error'],test['bounds']):
                    assert m['max_'+name]<=limit+1e-10
            assert test['methods']['best_frame']['bits']<=min(test['methods'][k]['bits'] for k in ('fixed','svd'))
    assert trials==320
    data=check('physical')['physical']['runs']
    assert len(data)==114
    for u in data:
        n,r,k=u['n'],u['r'],u['k']
        tau=r*(r+1)//2
        lb=2*r*(n-1)+(n+k-2)*tau
        assert u['cyclic_lower_coefficient']==lb
        for name,t in u['routes'].items():
            span=n-1 if name=='full' else t['terminal_span']
            packets=t['packet_length_counts']
            assert sum(packets.values())==2*(n-1)
            assert sum(int(c)*v for c,v in packets.items())==t['scalars']==2*r*(n-1)+(n-1+span)*tau
            assert max(t['mean_max_abs'],t['covariance_max_abs'])<5.e-15
            if name=='steiner':
                assert span==u['steiner_length']
            assert t['scalars']>=u['routes']['steiner']['scalars']>=lb
            bits=t['scalars']*64+2*(n-1)*128
            assert t['public_route_bits_per_frame']==bits
            for frames,v in t['explicit'].items():
                assert v['total_bits']==int(frames)*bits+t['explicit_control_bits_per_block']
    sp=[x['routes'] for x in data if x['k']<x['n']]
    assert len(sp)==108
    print('Physical grid savings, equal sparse configuration weights')
    for j,k in [('fixed','full'),('steiner','fixed'),('steiner','best_active')]:
        print(j,'over',k,round(st.mean(100*(1-d[j]['scalars']/d[k]['scalars']) for d in sp),3))
    for frames in ['1','128']:
        print(frames,'frames',round(st.mean(100*d['steiner']['explicit'][frames]['saving_vs_fixed'] for d in sp),3))
    spins=check('spin')['spin']
    for v,(f,q) in zip(spins,[(78,42),(96,69)],strict=True):
        assert max(v['max_moment_error'].values())<1.e-14
        assert v['traffic']==dict(full=f,quotient=q)
        assert v['matched_gaussian_excess']>0 and v['draws']==2048

def distributed():
    for title,folders in [('mpi',['mpi','mpi2','mpi3']),('split',['split1','split2','split3']),
                          ('owner',['owner1','owner2','owner3'])]:
        datasets=[check(path)[title] for path in folders]
        for obj in datasets:
            assert obj['hosts']==2 and obj['workers']==8 and obj['same_host_within_group']
            assert obj['repeats']==31 and len(obj['runs'])==18
        for trials in zip(*(obj['runs'] for obj in datasets),strict=True):
            u=trials[0]
            r,B,label=u['rank'],u['batch'],u['layout']
            tau=r*(r+1)//2
            fields=('messages','posterior') if title=='mpi' else ('posterior',)
            for x in trials:
                assert (x['rank'],x['batch'],x['layout'])==(r,B,label)
                assert max(x['error'].values())<1.e-14
                if title=='mpi':
                    for name,amount in x['payload_bytes'].items():
                        span=7 if name=='full' or label=='all' else 3 if name=='fixed' and label=='leaves' else 1
                        assert amount==8*B*(14*r+(7+span)*tau)
                elif title=='owner':
                    mult=8 if label=='all' else 2
                    assert x['precision_counts']==dict(direct_full=B*7*tau,direct=B*7*tau*mult//8)
                for field in fields:
                    for rec in x[field].values():
                        t=sorted(rec['trials_us'])
                        assert len(t)==31 and t[0]>0 and rec['p50_us']==t[15]
                        assert abs(rec['p95_us']-(t[28]+t[29])/2)<1.e-7
            for field in fields:
                values={k:st.median(x[field][k]['p50_us'] for x in trials) for k in u[field]}
                if field=='messages':
                    assert min(values,key=values.get)=='mpi'
                if label=='leaves' and r==16 and B==512:
                    print(title,field,'median microseconds',{k:round(t,1) for k,t in values.items()})
                if title=='owner' and label!='all':
                    if r==16 and B>=512:
                        assert all(x[field]['direct']['p50_us']<x[field]['separate']['p50_us'] for x in trials)
                    if B==32:
                        assert all(x[field]['direct']['p50_us']>x[field]['separate']['p50_us'] for x in trials)

def main():
    geometry()
    distributed()
    sets=check('multisite')
    assert len(sets)==8
    for run in sets.values():
        n=run['n']
        sizes=[len(v['sites']) for v in run['runs']]
        assert sizes.count(2)==comb(n,2) and sizes.count(3)==comb(n,3) and sizes.count(n)==1
        for u in run['runs']:
            S=set(u['sites'])
            for tree,amount in [(u['tree'],u['traffic']),(run['fixed_tree'],u['fixed'])]:
                edges={tuple(sorted(e)) for e in tree}
                assert len(edges)==n-1 and edges<=set(map(tuple,run['hosts']))
                rem=set(range(n))
                while True:
                    leaves={i for i in rem-S if sum(i in e for e in edges)==1}
                    if not leaves: break
                    rem-=leaves
                    edges={e for e in edges if not leaves.intersection(e)}
                assert amount==7*(n-1)+3*len(edges)
            assert u['traffic']<=u['fixed']
            for tag in ('opt','fixed_run','full'):
                assert u[tag]['error_max']<1e-8
        if run['fold']==0:
            rows=run['runs'][:-1]
            print(run['data'],'adaptive/fixed',sum(x['traffic'] for x in rows),sum(x['fixed'] for x in rows))
    study=check('design')
    selection=study['selection']['cases']
    assert sum(c['validation']['selections_dp_vs_formula'] for c in selection)==272
    for c in selection:
        assert c['validation']['max_posterior_abs_error']<1.e-8
        assert c['comparisons']['minimum_ratio_to_positive_optimum']['partition_greedy']>=1-exp(-1)-1e-10
    assert len(study['ports']['runs'])==8
    for run in study['ports']['runs']:
        n=run['n']
        for z in run['scenarios'].values():
            cnt={int(k):v for k,v in z['traffic_histogram'].items()}
            assert sum(cnt.values())==n**(n-2) and min(cnt)==z['complete_optimum']
            assert min(cnt)==4*(n-1)+(n-1)*z['q']+n-len(z['components'])
            for r in z['routes'].values():
                assert r['traffic']==sum(r['payloads'].values()) and r['traffic'] in cnt
                assert max(r['mean_max_abs'],r['covariance_max_abs'])<1e-8
    rows=[]
    joint=check('joint')
    assert len(joint)==8
    for obj in joint.values():
        for label,seq in obj['results'].items():
            for p in seq:
                out=p['methods']
                for key,r in out.items():
                    assert len(r['set'])<=p['K'] and r['extra']<=p['b'] and r['max_error']<1.e-8
                    assert r['nats']<=out['oracle']['nats']+1e-10
                assert out['partition']['nats']>=(1.-exp(-1))*out['oracle']['nats']-1.e-10
                rows.append(out)
    assert len(rows)==84
    for k in rows[0]:
        print(k,'strict gain deficits',sum(x[k]['nats']<x['oracle']['nats']-1.e-9 for x in rows),
              'MSE better/worse',sum(x[k]['mse']<x['oracle']['mse']-1.e-9 for x in rows),
              sum(x[k]['mse']>x['oracle']['mse']+1.e-9 for x in rows))
    print('All follow-up checks passed.')

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    main()
