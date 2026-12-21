"""Certified four-relay entropy/Fisher converse and weighted protocol replay.

Run from the relay root as python3 -B shift/src/lyrebound.py SHARD 8 [verify].
Standard output is the exact input format of atriumverify.cpp or atriumtight.cpp.
Only proposal mode requires SciPy. The optional LYRE_GRID sets steps per unit.
"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import csv, os, sys
from atriumcert import D, R, A, Q, expminus, cdf, encode
from atriumrank import transport, frontier

assert __debug__ and Q==10**7 and R==10**26 and D==10**72
ROOT=Path('results/shift')
N=int(os.environ.get('LYRE_GRID','16'))
C=F(202,125) # 1.616
CAP=(16160000,30000000,35000000,37500000)
def bounds_of_sum(*args):
    return tuple(sum(z) for z in zip(*args))
def mul(u,v):
    a=[x*y for x in u for y in v]
    return min(a),max(a)
def scale(x,u):
    return mul((x,x),u)
def span(x,radius):
    return (x-radius,x+radius)
def ln_interval(x):
    u=(x-1)/(x+1)
    assert abs(u)<=F(7,8)
    err=2*F(7,8)**361/(361*(1-F(7,8)**2))
    return span(2*sum(u**(2*j+1)/(2*j+1) for j in range(180)),err)

@lru_cache(None)
def normal(p):
    # centers of upper-tail quantile brackets, in units of 1e-9
    center={F(1,4):674489750,F(1,2):0,F(3,4):-674489750,
            F(9,10):-1281551566,F(1,8):1150349380,F(7,120):1568919632,
            F(1,60):2128045234}[p]
    a,b=(center-10)*D//10**9,(center+10)*D//10**9
    err=F(1,10**24)
    assert F(cdf(a),R)+err<1-p<F(cdf(b),R)-err
    x=center*D//10**9
    z=(F(a,D),F(b,D))
    # Density is 1-Lipschitz. Use the same grid error as in Appendix D.
    phi=span(F(A*expminus(x),D*D),F(1,10**8)+err)
    q=scale(1/p,phi)
    h=scale(p,mul(q,q))
    dh=bounds_of_sum(scale(2,mul(z,q)),scale(-1,mul(q,q)))
    return h,dh,bounds_of_sum(q,scale(-1,z))

def verify_entropy():
    c=F(9,8)
    h0,dh0,r0=normal(F(1,4))
    assert 4*h0[1]<C
    assert 0<r0[0] and 2*r0[1]**2<2-c<2*normal(F(1,2))[2][0]**2
    @lru_cache(None)
    def g(p):
        h=(0,0)if p==1 else normal(p)[0]
        y=p-F(1,4)
        return bounds_of_sum(h0,scale(y,dh0),scale(-1,h),
                             scale(-c*p,ln_interval(4*p)),(c*y,c*y))
    def dg(p):
        return bounds_of_sum(dh0,scale(-1,normal(p)[1]),scale(-c,ln_interval(4*p)))
    assert g(F(1,2))[0]>F(1,1000)
    cuts=[F(1,2),F(3,4),F(9,10),F(1)]
    for l,h in zip(cuts,cuts[1:]):
        a=(1-(l+h)/2)/3
        for p in [l,h]:
            lower=bounds_of_sum(g(p),scale(3,g(a)),scale(1-p-3*a,dg(a)))[0]
            assert lower>F(3,1000)

def upper(v,r):
    # For a normalized gain m = r*v*x/(v-1), the displayed converse
    # left side is strictly increasing on 0 <= x < 1. Binary-search
    # rational multiples of 1/Q using a lower polynomial for -log(1-x).
    assert v>1
    def impossible(n):
        m=F(n,Q);x=(v-1)*m/(v*r)
        assert 0<=x<1
        series=F(0)
        for k in range(24,0,-1):
            series=x*(series+F(1,k))
        return m/(v*(1-x))+F(9*r,64)*series>C
    l,h=0,r*Q
    assert impossible(h)
    while h-l>1:
        mid=(l+h)//2
        if impossible(mid):h=mid
        else:l=mid
    return h
def caps(v):
    if v is None:return CAP
    a,b=upper(v,3),upper(v,4)
    u=tuple(min(x,y)for x,y in zip(CAP,(a,b,b,b)))
    assert list(u)==sorted(u)
    return u

def propose(z,u,ids):
    import numpy as np
    from scipy.optimize import linprog
    n=len(z);M=np.array(z,dtype=float)/np.array(u)
    res=linprog(np.r_[np.zeros(n),-1.],A_ub=np.c_[-M.T,np.ones(4)],
                b_ub=np.zeros(4),A_eq=np.r_[np.ones(n),0][None,:],
                b_eq=[1.],bounds=(0,None),method='highs')
    assert res.success
    return {i:w for i,x in zip(ids,res.x[:-1])if (w:=max(0,round(10**6*x)))}

def run(a,n,replay):
    assert n==8 and 0<=a<n and N>=1
    verify_entropy()
    book=[]
    for i in range(n):
        with (ROOT/f'atrium-cert{i}.csv').open()as f:
            for r in csv.DictReader(f):
                g=tuple(int(r['g'+j])for j in '1234')
                if replay and i==a:assert tuple(encode(r)[0])==g
                book.append((len(r['groups'].split()),1+8*F(r['t']),g))
    signals=set(s for _,s,_ in book)
    assert len(book)==705 and len(signals)==15
    assert all(sum(s==v for _,s,_ in book)==47 for v in signals)
    path=ROOT/f'lyre-primal{a}.csv'
    jobs=range(a,15*N+1,n)
    if replay:
        with path.open()as f:prior=list(csv.DictReader(f))
        assert [int(x['idx'])for x in prior]==list(jobs)
    out=[]
    for j,idx in enumerate(jobs):
        l=1+F(idx,N);h=l+F(1,N)if idx<15*N else None
        u=caps(h)
        raw=[transport(q,s,l,d)for d,s,q in book]
        z,ids=frontier(raw)
        assert len(z)>0 and max(x[0]for x in z)>=Q//2
        assert all(0<w<=upper for v in z for w,upper in zip(v,u))
        if replay:
            weights={int(i):int(w)for i,w in (p.split(':')for p in prior[j]['mix'].split())}
        else:weights=propose(z,u,ids)
        assert weights and all(w>0 and i in ids for i,w in weights.items())
        value=min(Q*sum(w*raw[i][k] for i,w in weights.items())//(u[k]*sum(weights.values()))for k in range(4))
        single=max(min(Q*v[k]//u[k]for k in range(4))for v in z)
        item=dict(idx=idx,l=str(l),h=str(h),count=len(z),single=single,achieved=value,
                  mix=' '.join(f'{i}:{w}'for i,w in weights.items()),
                  u1=u[0],u2=u[1],u3=u[2],u4=u[3])
        if replay:assert {k:str(v)for k,v in item.items()}==prior[j]
        out.append(item)
        print(idx,*u,len(z))
        for row in z:print(*row)
    if not replay:
        with path.open('x',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

if __name__=='__main__':
    assert len(sys.argv)==3 or (len(sys.argv)==4 and sys.argv[3]=='verify')
    run(int(sys.argv[1]),int(sys.argv[2]),len(sys.argv)==4)
