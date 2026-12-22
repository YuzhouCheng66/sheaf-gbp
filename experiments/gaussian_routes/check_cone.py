"""Exact cone audit without SciPy. Regenerate the chains, rays and cut ranks."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations,permutations
from math import gcd
from check_followups import check
import sys

def configure(four):
    global FOUR, STUDY, N, GROUPS, LINKS, M, DIM, FULL
    FOUR=four
    STUDY='four' if FOUR else 'cone'
    N=8 if FOUR else 7
    GROUPS=list(combinations(range(4),3))[:N-4]
    LINKS=[(i,v) for v in range(4,N) for i in GROUPS[v-4]]
    M=len(LINKS)
    DIM=M+4
    FULL=(1<<M)-1


configure(False)


def flags(p=(1,2,4,8)):
    if len(p)==2:
        yield (p,)
    else:
        for a,b in combinations(p,2):
            m=tuple(sorted([x for x in p if x not in (a,b)]+[a+b]))
            for f in flags(m):yield f+(p,)


def inequalities(f):
    for v in reversed(range(4,N)):
        mask=sum(1<<i for i,t in LINKS if t==v)
        for m in range(15,0,-1):
            if m&~mask or m.bit_count()<2:continue
            row=[1]+[int(v==t and m>>i&1) for i,t in LINKS]
            yield tuple(row+[1-sum(1 for b in p if b&m) for p in f])


def codimension(rows):
    # Rank over Q by fraction-free elimination.
    pivots={}
    for row in rows:
        while any(row):
            j=next(i for i,v in enumerate(row) if v)
            if j not in pivots:
                pivots[j]=row
                break
            p=pivots[j]
            row=[p[j]*x-row[j]*y for x,y in zip(row,p)]
            scale=gcd(*row)
            if scale>1:row=[x//scale for x in row]
    return len(pivots)


def regenerate(flag):
    # Each bit represents a ray. A coordinate of the signature stores
    # which current rays are in a particular supporting hyperplane.
    R=[tuple(int(i==j) for j in range(DIM)) for i in range(DIM)]
    active=R.copy()
    for new in inequalities(flag):
        zeros=[]
        for w in active:
            zeros.append(sum(1<<i for i,r in enumerate(R) if not sum(a*b for a,b in zip(w,r))))
        v=[sum(a*b for a,b in zip(new,r)) for r in R]
        result={r for r,x in zip(R,v) if x>=0}
        for m,x in enumerate(v):
            if x>=0:continue
            for p,y in enumerate(v):
                if y<=0:continue
                pair=(1<<m)|(1<<p)
                # Unlike the solver, check the dimension of the common
                # face algebraically. The price cone is full dimensional.
                tight=[w for h,w in zip(zeros,active) if h&pair==pair]
                if len(tight)<DIM-2 or codimension(tight)!=DIM-2:continue
                raw=[a*y-b*x for a,b in zip(R[m],R[p])]
                divisor=gcd(*raw)
                result.add(tuple(z//divisor for z in raw))
        active.append(new)
        R=sorted(result)
    return set(R)


def orbit(q):
    u=q[0]; v=q[-1]
    for pi in permutations(range(4) if FOUR else (1,2,3)):
        p=pi if FOUR else (0,)+pi
        z=[0]*M
        for s,(i,t) in enumerate(LINKS):
            new=4+GROUPS.index(tuple(sorted(p[a] for a in GROUPS[t-4])))
            z[LINKS.index((p[i],new))]=q[s+1]
        yield (u,*z,v)


def rank(mask):
    components=[{i} for i in range(N)]
    for i,(a,b) in enumerate(LINKS):
        if not (mask>>i&1):
            x=next(s for s in components if a in s)
            y=next(s for s in components if b in s)
            if x!=y:
                components.remove(y)
                x.update(y)
    return sum(min(c)<4 for c in components)-1


def shannon_rows():
    for i in range(M):
        a=1<<i
        yield {FULL:1,FULL-a:-1},0
        for j in range(i):
            b=1<<j
            for S in range(FULL+1):
                if S&(a+b)==0:
                    yield {S+a:1,S+b:1,S:-1,S+a+b:-1},0
    for S in range(1,FULL):
        lower=rank(S)
        if lower>0:yield {S:1},lower

def certify(row,system):
    q=tuple(row['q'])
    u,v=q[0],q[-1]
    target=Counter()
    for vertex in range(N):
        target[sum(1<<i for i,e in enumerate(LINKS) if vertex in e)]+=u
    for i,value in enumerate(q[1:-1]):target[1<<i]+=value
    rhs=F(0)
    assert 'certificate' in row, q
    for idx,value in row['certificate'].items():
        c=F(value)
        assert c>0 and 0<=int(idx)<len(system)
        terms,lower=system[int(idx)]
        for i,m in terms.items():target[i]-=m*c
        rhs+=lower*c
    assert all(target[i]==0 for i in range(1,FULL))
    lower=rhs+3*target[FULL]-6*u
    assert lower==F(row['lower']) and lower>=v,(q,lower)
    return min(orbit(q))


def check_reduction(needed,projected):
    from check_followups import HERE,hashlib
    d=check('price')['price']
    digest=hashlib.sha256((HERE/'price/price.json').read_bytes()).hexdigest()
    assert digest+'  price.json' in (HERE/'four.pbs').read_text()
    remaining=set(needed)
    for key,terms in d['dropped']:
        q=tuple(key)
        remaining.remove(q)
        acc=[F(0)]*len(q)
        for raw,x in terms:
            r=tuple(raw)
            assert r in projected and F(x)>0
            if r[-1]:assert min(orbit(r)) in remaining
            for j,v in enumerate(r):acc[j]+=v*F(x)
        assert tuple(acc)==q
    assert sorted(remaining)==list(map(tuple,d['kept']))
    print('conic combinations',len(d['dropped']),'direct',len(remaining))
    return remaining


def run():
    data=check(STUDY)[STUDY]
    flags_expected=set(flags())
    assert len(flags_expected)==len(data['rays'])==18
    projected=set()
    count=0
    for raw,archive in data['rays']:
        flag=tuple(map(tuple,raw))
        flags_expected.remove(flag)
        R=regenerate(flag)
        assert len(R)==len(archive) and R==set(map(tuple,archive))
        count+=len(R)
        for r in R:
            projected.add(r[:M+1]+(sum(i*x for i,x in enumerate(r[M+1:],1)),))
    assert not flags_expected
    needed={min(orbit(q)) for q in projected if q[-1]}
    print('rays',count,'projected',len(projected),'positive',sum(q[-1]>0 for q in projected))
    print('orbits',len(needed),'at zero scale',sum(q[0]==0 for q in needed))
    if FOUR:needed=check_reduction(needed,projected)
    system=list(shannon_rows())
    for row in data['checks']:
        needed.remove(certify(row,system))
    assert not needed
    print('All inequalities verified with rational coefficients')


if __name__=='__main__':
    if sys.argv[1:] not in ([],['four']):raise SystemExit('usage: check_cone.py [four]')
    if not __debug__:raise SystemExit('Enable assertions')
    configure(sys.argv[1:]==['four'])
    run()
