"""Rebuild forecast prices, baseline score matches and timing summaries."""
from math import gamma,pi,sqrt,isclose,isfinite
from statistics import mean
from hashlib import sha256
from check_decisions import key,price
from check_followups import check,HERE


def near(x,y,tol=1.e-8):
    assert isclose(x,y,rel_tol=1.e-10,abs_tol=tol),(x,y)


def quantile(values,p):
    a=sorted(values)
    t=p*(len(a)-1)
    i=int(t)
    return a[i]+(a[i+1]-a[i])*(t-i)


def audit_scores(r):
    assert len(r['sites'])==7 and r['max_error']<1.e-7
    for v,line in enumerate(r['sites']):
        assert len(line)==6 and all(isfinite(x) for x in line)
        score,pinball,nll,brier,mse,quad=line
        assert score>=0 and 0<=brier<=1 and mse>=0 and 0<=quad<1.e-5
        d=3+(v>=3)
        near(pinball,score*gamma(d/2)/(2*sqrt(pi)*gamma((d+1)/2)))
    for col,w in zip(zip(*r['sites']),r['mean'],strict=True):
        near(mean(col),w)


def audit(study):
    timed=study=='forecast'
    doc=check(study)[study]
    for name in ('matched','decisions'):
        path=HERE/name/(name+'.json')
        assert sha256(path.read_bytes()).hexdigest()+'  '+path.name in (HERE/(study+'.pbs')).read_text()
    ctl=doc['validation']
    assert ctl['nodes']==[32,64,128] and ctl['draws']==65536
    assert [q['d'] for q in ctl['isotropic']]==[1,2,3,4]
    for t in ctl['isotropic']:
        for row in t['estimates']:
            for x,y in zip(row,t['expected'],strict=True):
                near(x,y,2.e-7*abs(y)+1.e-12)
    assert [q['d'] for q in ctl['simulation']]==[3,4]
    for r in ctl['simulation']:
        for method in ('energy','pinball'):
            q=r[method]
            near(q['mean'],q['expected'],6*q['se']+1.e-12)
    for r in ctl['quadrature']:
        assert r['max_abs_32_128']<2.e-7 and r['max_abs_64_128']<2.e-10
    docs=check('decisions')['decisions']
    prior=check('matched')['matched']
    for f,r in enumerate(doc['runs']):
        assert f==r['fold']==docs[f]['fold'] and r['n']==docs[f]['metadata']['n_test']
        audit_scores(r['ridge'])
        print(f,'ridge',r['ridge']['mean'])
        p=r['placements']
        assert sorted(p)==(['mixed','separated'] if timed and f==0 else ['separated'])
        records={v['method']:v for v in docs[f]['records']}
        near(r['ridge']['mean'][3],records['ridge']['oracle_test'][0])
        for location,entries in p.items():
            assert set(entries)=={'native','weighted','allgather','fixed-full','fixed-selected',
                                  'rotate-full','rotate-selected'}
            for name,a in entries.items():
                b=a['bytes']
                assert b==p['separated'][name]['bytes']
                ns=a['ns']
                if timed and f==0:
                    assert len(ns)==3*(r['n']//120) and min(ns)>0
                    for level,v in zip((.5,.95),a['timing_ms'],strict=True):
                        near(quantile(ns,level)/1.e6,v)
                else:assert not ns
                near(max(b.values(),default=0)/15,a['peak'])
                near(sum(b.values())/15,a['total'])
                if name=='allgather':
                    assert not b
                    expected=records['full']['oracle_test'][0]
                else:
                    if name in ('native','weighted'):
                        expected=prior[f]['results']['native' if name=='native' else 'mm']['test']
                        rates=price(2,True,6,6,6)
                    else:
                        rot=name.startswith('rotate')
                        i=9 if rot else 1
                        method='full' if name.endswith('full') else min(range(1,5),
                            key=lambda m:key(records[m],records[m]['rows'][i]))
                        info=records[method]
                        pick=info['rows'][i]
                        expected=pick['test'][0]
                        rates=price(method,rot,*info['grid'][pick['idx']][:3])
                    near(rates[0],a['peak'])
                    near(rates[1],a['total'])
                if location=='separated':
                    audit_scores(a)
                    near(expected,a['mean'][3],1.e-7)
                if f==0 and name in ('rotate-full','rotate-selected'):
                    near(price(method,False,*info['grid'][pick['idx']][:3])[0],37+1/15)
                if f==0 and name=='fixed-full':
                    p0,t0=price(method,True,*info['grid'][pick['idx']][:3])
                    near(p0,20+4/15)
                    near(t0,299+1/3)
                print(f,location,name,*[round(x,7) for x in a.get('mean',[])],
                      a.get('timing_ms'),(a['peak'],a['total']) if b else 'unmetered')
    assert len(doc['runs'])==2


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    import sys
    if sys.argv[1:] not in ([],['wiretest']):raise SystemExit('usage: check_forecast.py [wiretest]')
    audit('wiretest' if sys.argv[1:] else 'forecast')
