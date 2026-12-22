"""Packet and risk audit of LOGSCORE.md. Standard library, no training data."""
from itertools import product
from math import isclose, isfinite, log, log2, ceil
from statistics import mean
from check_followups import check


def near(x, y):
    assert isclose(x, y, rel_tol=1.e-10, abs_tol=1.e-11), (x,y)


def slope(values):
    v = [-log2(x) for x in values[-6:]]
    return sum((i-2.5)*z for i,z in enumerate(v))/17.5


def exhaustive():
    # Exact support enumeration is independent of the convolution in logscore.
    for j0 in (0.1, 2.0):
        j,h,dj,dh = (j0+1.3, .25, .2, .5)
        jp = [0., .15, .35, 1., .4, .6, 1.]
        hp = [.03, .97, .7, .1, .5, .5, .37]
        def dist(p, t, dt):
            for mask in product((0, 1),repeat=7):
                w=1.
                for r,x in zip(p,mask):
                    w *= r if x else 1.-r
                yield t+(sum(mask)-sum(p))*dt,w
        def nll(y,H,J):
            return .5*(J*(y-H/J)**2-log(J))
        for y in (-35.,.17,7.):
            loss=kl=0.
            for J,p in dist(jp,j,dj):
                for H,q in dist(hp,h,dh):
                    loss += p*q*(nll(y,H,J)-nll(y,h,j))
                    kl += .5*p*q*(log(j/J)-1.+J/j+J*(h/j-H/J)**2)
            near(loss,kl)
            assert kl>0


def traffic(b, trees):
    assert trees in (1,7)
    frame=840//trees
    alphabet=1+6*(2**b-1)
    width=ceil(log2(alphabet))
    packet=8*(16+ceil(2*width*frame/8))
    # Exactly two directions per edge. Complementary transmissions.
    loads={}
    for center in range(trees):
        for leaf in range(7):
            if center==leaf:
                continue
            for side in ((leaf,),tuple(i for i in range(7) if i!=leaf)):
                for x in (0,2**b-1):
                    code=sum(x for _ in side)
                    assert 0<=code<2**width
                    assert code+(7-len(side))*x==7*x
            for link in [(center,leaf),(leaf,center)]:
                loads[link]=loads.get(link,0)+packet
    return max(loads.values())/840,sum(loads.values())/840

def audit(d):
    data=d["models"]
    assert [p['target'] for p in data]==list(range(7))
    assert d['n'] in (4449,8897) and d['train']>20000
    print('split',d['fold'],d['n'],'rows')
    def pair(tag):
        return [mean(p[tag][k] for p in data) for k in range(2)]
    print('NLL,MSE',*(str((tag,pair(tag))) for tag in ('linear','expanded','base')))
    for p in data:
        assert min(p['fit'][f] for f in ('rh','rj','min_prior'))>0.
        assert len(p['rows'])==15
    series={k:[] for k in ('random','safe','oracle','nearKL')}
    maxerror=0.
    for idx,b in enumerate(range(4,19)):
        rows=[p['rows'][idx] for p in data]
        for r in rows:
            assert r['width']==b
            for m in (1,7):
                peak,total=traffic(b,m)
                near(peak,r['prices'][str(m)]['peak'])
                near(total,r['prices'][str(m)]['total'])
            for tag in ('random','safe','near'):
                k,y,w,ms=r[tag]
                assert min(k,ms)>=0 and isfinite(k+y+ms)
                assert w is None if tag=='near' else w>=max(k-1.e-10,y-1.e-10)
            assert 0<r['infinite_rows']<=d['n']
            assert 0<=r['oracle']<=r['safe'][2]+1.e-10
            assert 0<=r['max_identity_error']<1.e-9
            maxerror=max(maxerror,r['max_identity_error'])
            near(r['random'][0],r['random'][1])
            near(r['random'][0],r['random'][2])
        def get(tag,i):
            return mean(r[tag][i] for r in rows)
        for tag in ('random','safe'):
            series[tag].append(get(tag,2))
        series['oracle'].append(mean(r['oracle'] for r in rows))
        series['nearKL'].append(get('near',0))
        if b in (6,8,10,12,14,16,18):
            print('b',b,'infinite',sum(r['infinite_rows'] for r in rows),
                  'oracle',series['oracle'][-1])
            for tag in ('random','safe','near'):
                print(' ',tag,'KL, measured NLL increase, worst increase, MSE',
                      [None if tag=='near' and i==2 else get(tag,i) for i in range(4)])
    print('max identity error',maxerror)
    for tag,values in series.items():
        print('rate',tag,slope(values))
        if tag=='nearKL':
            continue
        for target in (1.e-2,1.e-3,1.e-4):
            w=next((i+4 for i,v in enumerate(values) if v<=target),None)
            print(tag,target,w,None if w is None else [traffic(w,m) for m in (1,7)])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    exhaustive()
    panels=check('logscore')['logscore']
    assert [d['fold'] for d in panels]==[0,1]
    for d in panels:
        audit(d)
