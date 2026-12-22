"""Offline checks of charged field sizes and the nonlinear forecast controls."""
from fractions import Fraction
from math import isfinite,log2
from statistics import mean

from check_followups import check
from check_logscore import near


def coefficient_check():
    # Rational two-point interpolation with no floating point cancellation.
    psi = Fraction(1,10)
    for f in (Fraction(0), Fraction(1,7), Fraction(3,5), Fraction(1)):
        for k in (1,4,32,256):
            p = Fraction(round(f*k),k)
            for h in (Fraction(1,4),Fraction(1,128)):
                j=1+h*f
                v=1+psi*j
                direct=j/v-((1-p)/(1+psi)+p*(1+h)/(1+psi*(1+h)))
                d=[-h*f,h*(1-f)]
                curve=sum(w*x*x/(v+psi*x) for w,x in zip([1-p,p],d))
                assert direct==(psi*curve-h*(p-f))/v**2
                assert direct+h/k>0
    # Uniform-in-depth one-bit correction in Appendix L.3.
    for m in (2,4,8,16):
        for a in range(1,m+1):
            for weight in (1,3,20):
                delta=Fraction(1,2**a)
                r=Fraction(weight,21)
                k=int(m*r)
                t=m*r-k
                values=[delta*(int(s<=k)+Fraction(int(t*2**s)%2,2**s))
                        for s in range(1,m+1)]
                assert 0<=delta*r-mean(values)<=delta**2
                assert max(abs(v-delta*r) for v in values)<=2*delta


def fit(rows):
    if not all(x['worst'] for x in rows):
        return None
    x=[v['field_bits'] for v in rows]
    y=[-log2(v['worst']) for v in rows]
    a,b=mean(x),mean(y)
    return sum((s-a)*(t-b) for s,t in zip(x,y))/sum((s-a)**2 for s in x)


def audit(d,first):
    assert {k:v for k,v in d.items() if k!='table'}=={k:v for k,v in first.items() if k!='table'}
    assert d['train']==4760 and d['n']==4784
    print('fold',d['fold'],'base, linear, expanded',d['base'],d['linear'],d['expanded'])
    minimum=d['lower']/(1.+d['lower']*d['noise'])
    assert minimum>0 and d['noise']>0
    assert set(d['table'])==set(first['table'])|{'smaller'}
    maxerr=0.
    for mode,rows in d['table'].items():
        shared=mode=='one_shared'
        prev=first['table'].get(mode,[])
        expected=list(range(6,25,3)) if shared else list(range(5,25 if mode in ('finite_guard','two_guard') else 17))
        assert [r['field_bits'] for r in rows]==expected
        for i,r in enumerate(rows):
            b=r['field_bits']
            near(r['peak'],2*b+128/120)
            assert r['error']<1.e-9 and r['kl']>=0 and r['mse']>=0
            assert all(isfinite(t) for t in r['single']) and len(r['single'])==4
            assert r['single']==sorted(r['single'])
            assert 0<=r['bad']<=2*d['n'] and (r['worst'] is None)==(r['bad']>0)
            if r['worst'] is not None:
                assert r['worst']+1.e-10>=max(r['kl'],r['measured'])
            if shared:
                assert 3*r['a']==2*b
                guard=(d['rj']+d['rh']**2)*2.**(-2*r['a'])
            else:
                den=(1<<b)-1
                dh,dj=d['rh']/den,d['rj']/den
                guard={'exact_guard':dh*dh,'finite_guard':dh*dh+dj*2**(-b),
                       'two_guard':dh*dh+dj/4,
                       'smaller':(dj+dh*minimum**.5)*2**(-b)}.get(mode,0.)
                maxerr=max(maxerr,r['coefficient_error'])
            near(r['guard'],min(guard,minimum/2))
            assert r['capped']==(guard>minimum/2)
            if guard>0 or mode=='exact':
                assert r['bad']==0
            if i<len(prev):
                q=prev[i]
                for field in ('field_bits','peak','capped','single','measured','mse','kl','guard'):
                    assert q[field]==r[field]
                assert q['bad']==r.get('direct_bad',r['bad'])
        print(mode, 'slopes',fit([r for r in rows if r['field_bits']<=16][-6:]),fit(rows[-6:]),
              'caps',sum(r['capped'] for r in rows),'bad counts',sum(r['bad'] for r in rows))
        print('12 bit', next(x for x in rows if x['field_bits']==12))
    assert maxerr<1.e-10
    print('max coefficient discrepancy',maxerr)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    coefficient_check()
    records=check('stable')['stable']
    baseline=check('power')['power']
    assert [r['fold'] for r in records]==[0,1]
    for run,orig in zip(records,baseline,strict=True):
        audit(run,orig)
