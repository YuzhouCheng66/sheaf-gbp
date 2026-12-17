"""Independent exact checks of the two-round packet design. Standard library only.

Outputs results/finite.json. Redirect stdout to logs/finite.log. Run from
the project root. Does not import any experimental implementation.
"""
import itertools as it
import collections as co
import math
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def affine(q):
    # Represent F4 as F2[X]/(X^2+X+1) in coefficient order 1,X.
    if q == 4:
        add = int.__xor__
        def mul(x, y):
            z = (x if y & 1 else 0) ^ (x << 1 if y & 2 else 0)
            return z ^ 7 if z & 4 else z
    else:
        assert q in (3, 5)
        def add(x, y):
            return (x+y) % q
        def mul(x, y):
            return x*y % q
    R = range(q)
    A = [tuple(tuple(q*i+j for j in R) for i in R)]
    for a in R:
        A.append(tuple(tuple(i*q+add(mul(i, a), b) for i in R) for b in R))
    pairs = co.Counter(p for C in A for L in C for p in it.combinations(L, 2))
    assert len(pairs)==math.comb(q*q, 2) and set(pairs.values())=={1}
    return A


def rectangle(s, t):
    return [tuple(tuple(s*i+(i*a+b)%s for i in range(3)) for b in range(s))
            for a in range(t+1)]


def star():
    edges = list(it.combinations(range(5), 2))
    return tuple(tuple(i for i, e in enumerate(edges) if v in e) for v in range(5))


def join(partition, mask):
    # A partition of ALL items, including uncovered items as singletons.
    touched = mask
    separate = []
    for C in partition:
        if C & mask:
            touched |= C
        else:
            separate.append(C)
    separate.append(touched)
    return tuple(sorted(separate))


def cuts(lines, t, static=False):
    """Count every subset up to 2t deletions by a partition-valued recurrence.

    Different histories may coalesce only at equal exact partitions and
    equal spent budgets. No incidence or connectivity theorem shortcuts.
    A split into arbitrary non-singleton components fails this test.
    """
    K = max(map(max, lines))+1
    m = len(lines)
    singleton = tuple(1<<i for i in range(K))
    masks = [sum(1<<i for i in L) for L in lines]
    assert all(len(x)==len(set(x))>=2 for x in lines)
    assert all(sum(i in L for L in lines)==(2*t+1 if static else t+1) for i in range(K))
    ways = {(0,singleton):1}
    for M in masks:
        out = co.defaultdict(int)
        for (d, part), n in ways.items():
            out[d,join(part,M)] += n
            if d < 2*t:
                out[d+1,part] += n
        ways = out
    totals = [0]*(2*t+1)
    split = [0]*(2*t+1)
    for (d,part), n in ways.items():
        totals[d] += n
        if len(part)>1:
            assert not static and sorted(z.bit_count() for z in part)==[1,K-1], (lines,t,part)
            split[d] += n
    for d in range(2*t+1):
        assert totals[d]==math.comb(m,d)
        if not static:
            assert split[d]==(0 if d<t+1 else K*math.comb(m-t-1,d-t-1))
    # Sharpness check outside the cut budget. Delete the union of
    # incident packets for two points on the same chart, or remove all
    # packets through one point for the nonadaptive construction.
    worst=lines[-1][:(1 if static else 2)]
    erased=[a for a,L in enumerate(lines) if set(worst).intersection(L)]
    assert len(erased)==2*t+1
    part=singleton
    for i,M in enumerate(masks):
        if i not in erased:
            part=join(part,M)
    assert all(1<<u in part for u in worst)
    return dict(items=K,packets=m,t=t,static=static,by_erased=totals,
                split_by_erased=split,first_outside=dict(items=worst,deleted=erased))


def topology():
    counts=[]
    for q in (3,4,5):
        A=affine(q)
        for static in (False,True):
            for t in range(1,1+(q//2 if static else q)):
                pick=2*t+1 if static else t+1
                examples=[]
                for classes in it.combinations(range(q+1),pick):
                    lines=sum((A[i] for i in classes),())
                    examples.append(cuts(lines,t,static))
                one=examples[0]
                assert all(x['split_by_erased']==one['split_by_erased'] for x in examples)
                counts.append(dict(design='affine',q=q,subsets=len(examples),**one))
    counts.append(dict(design='K5-star',subsets=1,**cuts(star(),1)))
    for s in (5,7,9):
        for t in (1,2):
            counts.append(dict(design='rectangle',s=s,r=3,subsets=1,
                               **cuts(sum(rectangle(s,t),()),t)))
    return counts


class Group:
    def __init__(self,s3):
        self.s3=s3
        if s3:
            P=list(it.permutations(range(3)))
            self.el=tuple(range(6))
            self.table=[[P.index(tuple(x[j] for j in y)) for y in P] for x in P]
            self.inv=[row.index(0) for row in self.table]
            assert self.table[1][2]!=self.table[2][1]
            self.mul=lambda a,b:self.table[a][b]
            self.div=lambda a,b:self.table[a][self.inv[b]]
            self.neg=lambda a:self.inv[a]
        else:
            self.el=(0,-1,1)
            self.mul=int.__add__
            self.div=int.__sub__
            self.neg=int.__neg__


def word(g,x,lines):
    return tuple(tuple(g.div(x[i],x[L[0]]) for i in L) for L in lines)


def unground(g,x):
    return tuple(g.div(a,x[0]) for a in x)


def differs(a,b):
    return sum(x!=y for x,y in zip(a,b))


def small_code(g,lines,K,t):
    """Brute-force state vectors. No incidence decoder is used.

    For Z, anchored reported entries range over -1,0,+1. Each alternative
    differs at most at one coordinate up to translation by the checked cut
    condition. At least one packet incident there must agree. Consequently
    its difference is 0 or +/-1, even when it is the packet's pivot.
    For S3 the state and report alphabets are unrestricted.
    """
    codes=[]
    d=len(lines)
    for rest in it.product(g.el,repeat=K-1):
        x=(0,)+rest
        dist=0
        for L in lines:
            c=x[L[0]]
            if x[L[1]]!=c or x[L[2]]!=c or (len(L)==4 and x[L[3]]!=c):
                dist+=1
                if dist>2*t:
                    break
        if 0<dist<d:
            d=dist
        if dist<=2*t:
            codes.append((x,word(g,x,lines)))
    assert d==t+1 and len(codes)==1+K*(len(g.el)-1)
    return codes


def decoder(g,lines,K,t,classes):
    """Fresh implementation using local pivots and redundant transports.

    Outputs every passing candidate in a fixed global gauge. The K5
    branch propagates on the retained incidence graph after each deletion.
    """
    mul,inv,div=g.mul,g.neg,g.div
    if classes is not None:
        transport=[]
        for C in classes:
            R=lines.index(C[0])
            group=[]
            for line in C[1:]:
                k=lines.index(line)
                across=[]
                for j,T in enumerate(lines):
                    if T in C:
                        continue
                    a,=set(line).intersection(T)
                    b,=set(lines[R]).intersection(T)
                    across.append((j,line.index(a),T.index(a),T.index(b),lines[R].index(b)))
                group.append((k,across))
            transport.append((R,group))
    def candidates(y):
        out=set()
        if classes is not None:
            for r,group in transport:
                x=[None]*K
                for i,z in zip(lines[r],y[r]):
                    x[i]=z
                for k,across in group:
                    votes=co.Counter()
                    for j,a,u,v,b in across:
                        # y_L(a)^(-1) y_T(a) y_T(b)^(-1) y_R(b)
                        h=mul(mul(inv(y[k][a]),div(y[j][u],y[j][v])),y[r][b])
                        votes[h]+=1
                    h,n=max(votes.items(),key=lambda p:p[1])
                    if 2*n<=len(across):
                        break
                    for i,z in zip(lines[k],y[k]):
                        x[i]=mul(z,h)
                else:
                    z=unground(g,x)
                    if z not in out and differs(y,word(g,z,lines))<=t:
                        out.add(z)
        else:
            assert t==1
            for skip in range(len(lines)):
                x=[None]*K
                x[0]=0
                left=set(range(len(lines)))-{skip}
                while left:
                    before=len(left)
                    for k in tuple(left):
                        j=next((j for j,i in enumerate(lines[k]) if x[i] is not None),None)
                        if j is None:
                            continue
                        h=mul(inv(y[k][j]),x[lines[k][j]])
                        for a,i in enumerate(lines[k]):
                            if x[i] is None:
                                x[i]=mul(y[k][a],h)
                        left.remove(k)
                    assert len(left)<before
                if differs(y,word(g,x,lines))<=t:
                    out.add(tuple(x))
        return out
    return candidates


def variants(base,replacements,t):
    y=list(base)
    for d in range(t+1):
        for positions in it.combinations(range(len(y)),d):
            for vals in it.product(replacements,repeat=d):
                for i,z in zip(positions,vals):
                    y[i]=z
                yield d,tuple(y)
            for i in positions:
                y[i]=base[i]


def discrete(t,s3=False,k5=False):
    g=Group(s3)
    div,mul=g.div,g.mul
    classes=None if k5 else affine(3)[:t+1]
    lines=star() if k5 else sum(classes,())
    k=len(lines[0])
    K=10 if k5 else 9
    alphabet=[(0,)+p for p in it.product(g.el,repeat=k-1)]
    base=(alphabet[0],)*len(lines)
    assert not any(alphabet[0])
    ref=small_code(g,lines,K,t)
    # Generate ground truth with unequal labels. Gauge x[0]=identity.
    truth=tuple((i*5+i//3)%6 if s3 else i*i-2*i for i in range(K))
    assert truth[0]==0
    if s3:
        assert any(mul(i,j)!=mul(j,i) for i in truth for j in truth)
    # Left multiplication at individual points carries the identity world
    # to truth. Local right gauges cancel when forming reports.
    remap=[{p:tuple(div(mul(truth[i],v),truth[L[0]]) for i,v in zip(L,p))
            for p in alphabet} for L in lines]
    code=[(tuple(mul(a,b) for a,b in zip(truth,x)),y) for x,y in ref]
    solve=decoder(g,lines,K,t,classes)
    # Fast Hamming comparisons via bit sets of (packet, symbol) matches.
    key={p:i for i,p in enumerate(alphabet)}
    def bitmap(y):
        # Direct brute force includes words with out-of-alphabet symbols.
        # Skip any such symbol to represent a guaranteed mismatch.
        return sum(1<<(len(key)*i+key[p]) for i,p in enumerate(y) if p in key)
    packed=[(x,bitmap(y)) for x,y in code]
    lens=co.Counter()
    repaired=0
    for d,u in variants(base,alphabet[1:],t):
        obs=tuple(shift[p] for shift,p in zip(remap,u))
        v=bitmap(u)
        exact={x for x,b in packed if len(lines)-(v&b).bit_count()<=t}
        assert truth in exact
        got=solve(obs)
        assert got==exact,(t,s3,k5,obs,got,exact)
        lens[len(got)]+=1
        if len(got)==1:
            continue
        # Localize by checking equality outside each candidate coordinate.
        # No knowledge of truth or error positions is passed to the votes.
        first=next(iter(got))
        i,=[i for i in range(K) if len({unground(g,x[:i]+x[i+1:]) for x in got})==1]
        anchor=int(i==0)
        target=div(truth[i],truth[anchor])
        votes=[]
        for L,p in zip(lines,obs):
            if i not in L:
                continue
            # Any one other index supplies a common reference.
            j=next(z for z in L if z!=i)
            val=mul(div(p[L.index(i)],p[L.index(j)]),div(first[j],first[anchor]))
            votes.append(val)
        assert len(votes)==t+1
        # Pair outputs are represented by value times inverse(anchor).
        for _,extra in variants((0,)*t,g.el[1:],t-d):
            votes2=votes+[div(mul(truth[i],b),truth[anchor]) for b in extra]
            assert votes2.count(target)>t
            reconstruction=[div(x,first[anchor]) for x in first]
            reconstruction[i]=target
            assert unground(g,reconstruction)==truth
            repaired+=1
    expected=sum(math.comb(len(lines),j)*(len(alphabet)-1)**j for j in range(t+1))
    assert sum(lens.values())==expected
    assert max(lens)==min(t+1,len(g.el))
    return dict(design='K5-star' if k5 else 'affine3',group='S3' if s3 else 'Z',
                t=t,worlds=len(g.el)**(K-1),low_weight=len(code),
                first_transcripts=expected,list_size_counts=dict(sorted(lens.items())),
                repair_transcripts=repaired)


def tightness(q,t):
    """Integer witnesses for t+1 candidates and insufficiency of t-1 checks."""
    C=affine(q)[:t+1]
    lines=sum(C,())
    K=q*q
    g=Group(False)
    all_counts=[]
    for u in range(K):
        possible=[tuple(h if i==u else 0 for i in range(K)) for h in range(t+1)]
        words=[word(g,x,lines) for x in possible]
        indices=[j for j,L in enumerate(lines) if u in L]
        y=list(words[0])
        for h,j in enumerate(indices):
            y[j]=words[h][j]
        assert all(differs(y,w)==t for w in words)
        y=list(words[0])
        y[indices[0]]=words[1][indices[0]]
        # Append t-1 reports agreeing with state 1 on the disputed item.
        pair=(u,int(u==0))
        append=[(0,-1)]*(t-1)
        costs=[differs(y,w)+differs(append,word(g,x,[pair]*(t-1)))
               for x,w in zip(possible[:2],words[:2])]
        assert costs==[t,t]
        all_counts.append(costs)
    return dict(q=q,t=t,max_list_witness=t+1,coordinate_checks=len(all_counts),
                costs_with_one_too_few=all_counts[0])


def main():
    cutsums=topology()
    out={'cuts':cutsums,'tightness':[tightness(q,t) for q in (3,4,5) for t in range(1,q+1)],
         'finite':[]}
    for family in ('affine','static','K5-star','rectangle'):
        selected=[r for r in cutsums if ('static' if r['static'] else r['design'])==family]
        agg=sum(r['subsets']*sum(r['by_erased']) for r in selected)
        print(family,'designs',sum(r['subsets'] for r in selected),'deletions',agg,flush=True)
    for opts in [(1,False,True),(1,False,False),(2,False,False),(3,False,False),
                 (1,True,False),(2,True,False)]:
        line=discrete(*opts)
        print(line,flush=True)
        out['finite'].append(line)
    dest=Path('results/finite.json')
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out,indent=2)+'\n')
    print('PASS finite',flush=True)


if __name__=='__main__':
    main()
