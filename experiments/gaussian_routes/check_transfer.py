"""Audit range ablations and paired proper-score risk comparisons."""
from math import sqrt,log,isfinite
from check_continuous import near,audit_case
from check_followups import check


def rates(data,doc):
    for tag in ('wide','infinite'):
        print('Range test',tag)
        for d,p in zip(data[tag],doc,strict=True):
            for key in ('fold','n','sv','rho','ridge'):
                assert d[key]==p[key]
            for case,orig in zip(d['cases'],p['cases'],strict=True):
                assert case['rank']==orig['rank'] and case['exact']==orig['exact']
                audit_case(case)
                for rec,r0 in zip(case['records'],orig['records'],strict=True):
                    for k in ('rotate','project'):
                        assert rec[k]==r0[k]
                    for x,y in zip(rec['rows'],r0['rows'],strict=True):
                        for k in ('widths','peaks','total','F'):
                            assert x[k]==y[k]
                        events=x['outside']
                        assert [k for k,_,_ in events]==['source']*2+['bridge']*2+['return']*2
                        assert sum(a+b for _,a,b in events)==x['clip']
                        assert all(type(v) is int and v>=0 for _,a,b in events for v in (a,b))
                        if tag=='infinite' and not y['clip']:
                            for k in ('kl','mse','energy'):near(x[k],y[k])


def compare(data,doc):
    keys=set()
    for r in data:
        f,k,s,t=[r[key] for key in ('fold','rank','start','end')]
        assert 0<=s<t<=2 and f in (0,1) and k in (1,2,3)
        keys.add((f,k,s,t))
        rec=doc[f]['cases'][k-1]['records']
        y=[rec[i]['rows'][4] for i in (0,2,3)]
        assert all(p['F']==90 for p in y)
        near(y[s]['energy']-y[t]['energy'],r['actual'])
        near(r['g']+r['residual'],r['actual'])
        assert 0<=r['largest_excess']<=1.e-9 and r['d']>=0
        assert 0<=r['u']<=r['maximum'] and abs(r['residual'])<=2*r['u']+1.e-9
        mult=2*sqrt(2*log(40)/256)
        near(r['u']*mult,r['importance_radius'])
        near(r['maximum']*mult,r['uniform_radius'])
        assert all(isfinite(v) for v in r.values())
        assert 0<=r['importance_sd']<=2*r['u']/16+1.e-10
        assert min(r['correction_sd'],r['raw_sd'])>=0
        if k==3 and s==1:
            for name in ('g','d','u','actual','residual','maximum'):near(r[name],0)
        print(f,k,s,t,'model, labels, residual, weighted and uniform radii',
              *[round(1.e6*r[key],5) for key in ('g','actual','residual','importance_radius','uniform_radius')])
    assert len(keys)==len(data)==18


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    doc=check('continuous')['continuous']
    rates(check('tails')['tails'],doc)
    compare(check('transfer')['transfer'],doc)
    codes=check('compand')['compand']
    for mode in ('compand','uniform'):
        print('Matched partial sums',mode)
        for d,p in zip(codes[mode],doc,strict=True):
            for key in ('fold','n','sv','rho','ridge'):
                assert d[key]==p[key]
            for case,orig in zip(d['cases'],p['cases'],strict=True):
                assert case['rank']==orig['rank'] and case['exact']==orig['exact']
                audit_case(case)
                for rec,r0 in zip(case['records'],orig['records'],strict=True):
                    for k in ('rotate','project'):assert rec[k]==r0[k]
                    for x,y in zip(rec['rows'],r0['rows'],strict=True):
                        for k in ('widths','peaks','total','F'):assert x[k]==y[k]
                        if mode=='compand':assert x['clip']==0
