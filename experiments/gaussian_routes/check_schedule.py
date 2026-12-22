"""Exact finite stress test of Appendix H.1 and a four-neighbor obstruction.

Times use an integer grid. A unit of ordinary time equals cap grid steps.
Enumerate all global subset constraints directly, independently of the
formula for the continuing block. Python standard library only.
"""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product


def blocks(r,Y):
    out=[]
    for x in range(Y):
        rest=tuple(i for i,v in enumerate(r) if v>x)
        assert rest
        out.append([rest]+[(i,) for i,v in enumerate(r) if v<=x])
    return out


def admissible(chain,z,cap):
    for n in range(2,len(z)+1):
        for subset in combinations(range(len(z)),n):
            left=sum(sum(any(i in block for i in subset) for block in level)-1
                     for level in chain)
            if left>cap+sum(z[i] for i in subset):
                return False
    return True


def allocate(r,z,Y):
    p=[max(Y-v,0) for v in z]
    R=max(min(i,j) for i,j in zip(r,p))
    q=[max(j-i,0) for i,j in zip(r,p)]
    chosen=[None]*Y   # None denotes the continuing block
    marked=[[] for x in range(Y)]
    W=R+sum(q)
    if max(q)<=Y-R:
        state='no-trim' if W<=Y else 'trim'
        remaining=max(0,W-Y)
        requests=[]
        for j,v in enumerate(q):
            d=min(remaining,v)
            remaining-=d
            for x in range(Y-d,Y):
                marked[x].append(j)
            if v>d:
                requests.append((d==0,j,v-d))
        start=R
        for _,j,d in sorted(requests):
            assert start+d<=Y
            chosen[start:start+d]=[j]*d
            start+=d
    else:
        state='switch'
        i=next(j for j,v in enumerate(q) if v>Y-R)
        a=Y-q[i]
        chosen[a:]=[i]*(Y-a)
        for x in range(a,R):marked[x].append(None)
        for j,v in enumerate(q):
            if i!=j:
                for x in range(r[j],r[j]+v):
                    marked[x].append(j)
    return state,chosen,marked


def audit(chain,z,cap,chosen,marked):
    Y=len(chain)
    assert len(marked)==len(chosen)==Y
    assert sum(map(len,marked))<=cap
    counts=Counter()
    anchors=[]
    for B,f,events in zip(chain,chosen,marked):
        anchor=B[0] if f is None else (f,)
        assert anchor in B
        anchors.append(anchor)
        assert len(events)==len(set(events))
        for j in events:
            b=B[0] if j is None else (j,)
            assert b in B and anchor!=b
            counts.update(b)
    for i,v in enumerate(z):
        cutoff=Y-counts[i]
        assert 0<=cutoff<=Y
        assert sum(i not in b for b in anchors[:cutoff])<=v


def boundary():
    # Two 2-element groups for two units, then four singletons for three.
    # Half units remove fractions. H2 holds, but even the sum of all four
    # individual coverage requirements cannot fit the schedule.
    A=[[(0,1),(2,3)]]*4+[[(0,),(1,),(2,),(3,)]]*6
    z=[5]*4
    cap=2
    assert admissible(A,z,cap)
    required=sum(len(A)-e for e in z)
    upper=sum(max(map(len,b)) for b in A)+cap*max(len(e) for b in A for e in b)
    assert (required,upper)==(20,18)
    print('two-pair obstruction',required,upper)


def main():
    stats=Counter()
    for d,Y in ((2,6),(3,6),(4,4),(5,3),(6,2)):
        before=sum(stats.values())
        for exits in combinations_with_replacement(range(Y+1),d-1):
            r=exits+(Y,)
            chain=blocks(r,Y)
            for z in product(range(Y+1),repeat=d):
                for cap in (1,2):
                    if not admissible(chain,z,cap):
                        continue
                    state,f,M=allocate(r,z,Y)
                    audit(chain,z,cap,f,M)
                    stats[state]+=1
        print('degree',d,'horizon',Y,'feasible',sum(stats.values())-before,flush=True)
    print('totals',sum(stats.values()),dict(stats))
    boundary()


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    main()
