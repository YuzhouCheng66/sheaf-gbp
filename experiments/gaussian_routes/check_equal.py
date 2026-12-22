"""Verify the per-receiver estimator algebra and price each tested threshold."""
from itertools import product
from fractions import Fraction
from statistics import mean
from math import isfinite

from check_coin_cycle import execute,certificate
from check_followups import check

N=7
GOALS=(4,8,12,16,20,24,32,40,48,56,64,72)
NAMES=('tree','tree_center','cycle','cycle_center')


def branches():
    # Recover the centered and uncentered signs from local packet receipts.
    for a in (6,16,32,48):
        t=1<<(a//2)
        for mode in range(4):
            X=[(113*(i+2)**5+mode*9328477)%(t*t) for i in range(N)]
            Y=[(273*(i+1)**7+mode*8730006781473)%(t*t) for i in range(N)]
            if mode==0:
                X=Y=[t*t-1]*N
            for j in range(N):
                x,y=X.copy(),Y.copy()
                x[j]=y[j]=0
                for tree in (False,True):
                    estimates=[]
                    for s in range(2):
                        f=0
                        for c in range(2):
                            u=[(z//(t**(1-c)))%t for z in x]
                            v=[(z//(t**(1-c)))%t for z in y]
                            role=(c+s)%2
                            if tree:
                                k=sum(v) if role==0 else 0
                            else:
                                z,k0=execute(u,v,role,lambda i,j,b:b)
                                assert z==[sum(u)]*N
                                k=k0[j]
                            f+=2*k*t**(1-c)
                        estimates.append(f)
                    target=sum(y)
                    assert mean(estimates)==target
                    p=range(1,j)
                    first=lambda v,w:(w[0] if j else 0)-sum(v[i] for i in p)
                    a0=first([v//t for v in x],[v//t for v in y])
                    a1=first([v%t for v in x],[v%t for v in y])
                    r0,r1=sum(v//t for v in y),sum(v%t for v in y)
                    amp=t*r0-r1 if tree else t*(2*a0-r0)-(2*a1-r1)
                    assert estimates==[target+amp,target-amp]
                    wt=N-1 if tree else 2*(int(j!=0)-len(p))-(N-1)
                    offset=Fraction(wt*(t-1)**2,2)
                    assert (estimates[0]-offset)+(estimates[1]+offset)==2*target


def pricing(out):
    slots=certificate(N)
    assert list(map(int,out))==list(range(6,49,2))
    for a,row in out.items():
        a=int(a)
        count=lambda k,v: k*(2**v-1)+1
        for b,prices in row.items():
            b=int(b)
            def charged(q):
                z=(q*q-1).bit_length()
                return Fraction(128+((b*z+7)//8)*8,b) if b else z
            def side(k):
                return charged(count(k,a)*count(k,a//2))
            edges=[side(k)+side(N-k) for k in range(1,N)]
            # A star attains the cheapest possible cut in this experiment.
            assert edges[0]==min(edges)
            byrole=sum(charged(count(k,a//2)) for slot in slots[:2] for _,_,k in slot)
            for name,price in [('cycle',byrole),('tree',(N-1)*edges[0]),('path',sum(edges))]:
                assert abs(prices[name]-float(price))<1.e-10


def audit(out,ref):
    tariffs=out['prices']
    pricing(tariffs)
    blocks=('0','1','120','840')
    for fold,(run,base) in enumerate(zip(out['runs'],ref,strict=True)):
        print('fold',fold)
        assert run['fold']==fold==base['fold']
        assert run['n']==base['n'] and run['train']==base['train']
        for t,(r,q) in enumerate(zip(run['models'],base['models'],strict=True)):
            assert r['target']==q['target']==t and r['fit']==q['fit']
            assert [str(e['a']) for e in r['rows']]==list(tariffs)
            for e in r['rows']:
                assert set(e['scores'])==set(NAMES)
                for scores in e['scores'].values():
                    if scores is not None:
                        kl,w,m=scores
                        assert all(map(isfinite,scores)) and w>=kl>=0 and w>=m-1.e-28
        def minima(models):
            table=[]
            for name in NAMES:
                for group in zip(*(m['rows'] for m in models)):
                    a=group[0]['a']
                    values=[v['scores'][name] for v in group]
                    if None in values:
                        continue
                    kl,w,m=map(mean,zip(*values))
                    table.append((name,a,kl,w,m))
            def best(route,b,k,center=None):
                return min(((round(tariffs[str(a)][b][route],8),a,name,w,m)
                         for name,a,kl,w,m in table
                         if name.startswith('tree' if route=='path' else route)
                         and (center is None or name.endswith('_center')==center)
                         and w<=2.**-k),default=(float('inf'),0,'-',None,None))
            def mixture(route,b,k):
                # Post hoc envelope. A public schedule shares whole blocks of
                # the two formats, independent of all samples and hidden seeds.
                points=[(w,tariffs[str(a)][b][route]) for name,a,kl,w,m in table
                        if name.startswith(route)]
                limit=2.**-k
                candidates=[v for x,v in points if x<=limit]
                for (x,u),(y,v) in product(points,repeat=2):
                    if x<limit<y:
                        candidates.append(u+(v-u)*((limit-x)/(y-x)))
                value=min(candidates,default=float('inf'))
                assert value<=best(route,b,k)[0]+1.e-6
                return value
            best.mix=mixture
            return best
        pick=minima(run['models'])
        others=[minima([m]) for m in run['models']]
        for b in blocks:
            print('block',b)
            for k in GOALS:
                x,z,p=[pick(route,b,k) for route in ('cycle','tree','path')]
                singles=[f('cycle',b,k)[0]-f('tree',b,k)[0] for f in others]
                print(k,'ring tree path',*[round(q[0],3) for q in (x,z,p)],
                      'a',x[1],z[1], 'individual wins',sum(i<0 for i in singles),
                      'ties',sum(i==0 for i in singles))
            print('mixture',[(k,round(pick.mix('cycle',b,k)-pick.mix('tree',b,k),3))
                              for k in GOALS])
            for flag in [False,True]:
                print('centered',flag,'pooled cycle wins',
                      [k for k in GOALS if pick('cycle',b,k,flag)[0]<pick('tree',b,k,flag)[0]])
        for k in GOALS:
            v=min(((z[0]['prices']['1']['total'],z[0]['width']) for z in
                   zip(*(x['rows'] for x in base['models']))
                   if mean(x['random'][2] for x in z)<=2.**-k),default=None)
            print('detail',k,pick('cycle','840',k),pick('tree','840',k),'independent',v)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit("Enable assertions")
    branches()
    audit(check('equal')['equal'],check('logscore')['logscore'])
