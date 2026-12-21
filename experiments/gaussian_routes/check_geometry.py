"""Recompute integer geometry, cover and LP certificates, and conditional rates."""
from collections import defaultdict
from statistics import mean
from math import sqrt
from check_followups import check
from geometry import draws, verify_one


def wilson(x,n,z=1.959963984540054):
    p=x/n
    mid=p+z*z/(2*n)
    rad=z*sqrt(p*(1-p)/n+z*z/(4*n*n))
    return (max(0,(mid-rad)/(1+z*z/n)), min(1,(mid+rad)/(1+z*z/n)))


def run():
    rows=check('geom')['geometry']
    assert len(rows)==3000
    groups=defaultdict(list)
    trials={}
    for k,row in zip(draws(),rows,strict=True):
        costs=verify_one(k,row)
        p,r,i,attempts=k[:4]
        for label in ((p,r),'relay' if p else 'disk'):
            groups[label].append(costs)
        trials[p,r]=attempts
    assert len(trials)==12
    trials['relay']=sum(v for (p,r),v in trials.items() if p)
    trials['disk']=sum(v for k,v in trials.items() if k!='relay' and not k[0])
    for name,tab in groups.items():
        n=len(tab)
        counts=[sum(r[j]>r[-1] for r in tab) if tab[0][j] is not None else None for j in range(4)]
        def gains(j,i):
            if tab[0][j] is None:
                return None
            return [float(1-r[i]/r[j])*100 for r in tab]
        print(name,n,trials[name],counts,'average % vs dense, fixed, greedy, tree',
              [round(mean(gains(j,-1)),5) if tab[0][j] is not None else None for j in range(4)],
              'max % vs tree',round(max(gains(3,-1)),5),
              'fixed to best tree %',round(mean(gains(1,3)),5))
        if isinstance(name,tuple):
            print('strict vs tree, Wilson interval (%)',*(round(100*z,4) for z in wilson(counts[3],n)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    run()
