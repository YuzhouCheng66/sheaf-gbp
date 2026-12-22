"""Audit the matched forecasts and response sensitivity from stored summaries."""
from math import exp, log, sqrt, pi, isfinite
from statistics import mean
from check_followups import check
from check_logscore import near, traffic, slope


def numerical():
    # Independent dense checks of the maximization in SHIFT.md. Check only
    # representative Gaussian pairs, not a re-evaluation of the learned fits.
    for l,u,w,m,j in ((.2,3.,1.5,.1,.5),(1.,1.01,.01,.003,1.005),
                      (1.,4.,2.,1.,4.),(1.,4.,2.,0.,2.)):
        normalizer=1+w*sqrt(u/(2*pi))+log(u/l)/sqrt(2*pi*exp(1))
        def envelope(y):
            d=max(0.,y-w,-y)
            z=max(l,min(u,1/max(1.e-30,d*d)))
            return sqrt(z/(2*pi))*exp(-.5*z*d*d)
        step=1.e-3
        v=[i*step for i in range(-20000,24001)]
        target=sum(envelope(x) for x in v)*step
        assert abs(target-normalizer)<2.e-6
        d=min(m,w-m)
        r=min(1/sqrt(l),max(1/sqrt(u),.5*(sqrt(d*d+4/j)-d)))
        exact=max(.5*log(j/u),.5*(log(j*r*r)-j*(r+d)**2+1))
        sample=max(.5*log(j/(2*pi))-.5*j*(x-m)**2-log(envelope(x)) for x in v)
        assert -1.e-10<=exact-sample<2.e-6


def audit(d,ref):
    for key in ('fold','n','train'):
        assert d[key]==ref[key]
    nml,cert,measured=[],[],[]
    shifts=[[] for _ in range(5)]
    print('fold',d['fold'])
    assert len(d['models'])==7
    for b in range(4,19):
        rows=[]
        for p,orig in zip(d['models'],ref['models'],strict=True):
            assert p['target']==orig['target']
            for k in orig['fit']:
                near(p['fit'][k],orig['fit'][k])
            assert len(p['rows'])==15
            a,r=p['rows'][b-4],orig['rows'][b-4]
            assert a['width']==b and a['radii']==[2.**(-2*b),2.**(-b),.01,1.]
            near(a['nominal'],r['near'][0])
            loss=[a['nominal']]+a['robust']
            assert len(loss)==5
            order=sorted(zip([0]+a['radii'],loss,strict=True))
            assert all(isfinite(v) and v>=0 for v in loss)
            assert all(x[1]<=y[1]+1.e-13 for x,y in zip(order,order[1:]))
            w,c,y=a['nml']
            assert isfinite(w+c+y) and 0<=w<=c+1.e-10 and y<=w+1.e-10
            rows.append(loss+a['nml'])
        summary=[mean(z) for z in zip(*rows)]
        for i,line in enumerate(shifts):
            line.append(summary[i])
        nml.append(summary[5])
        cert.append(summary[6])
        measured.append(summary[7])
        if b in (8,10,12,14,16,18):
            print(b,'nominal, shifts, NML worst, certificate, observed',*summary)
    print('shift rates, NML, certificate',*[round(slope(x),7) for x in shifts+[nml,cert]])
    for target in (.01,.001,.0001):
        b=next((i+4 for i,x in enumerate(nml) if x<=target),None)
        print('NML',target,b,None if b is None else [traffic(b,m) for m in (1,7)])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    numerical()
    for d,ref in zip(check('shift')['shift'],check('logscore')['logscore'],strict=True):
        audit(d,ref)
