"""Exact packet checks for a finite common seed on a Hamiltonian cycle.

All estimates are for one scalar. An a-bit coarse word and an a-bit fine
word represent a multiple of 2**(-2*a). A public schedule executes one A,
one B and M-2 tree reductions on chunks of a/M bits. A uniform hidden state
permutes the input chunks among these fixed slots. The checks do not draw
random numbers, fit a model, or claim finite-grid optimality.
"""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import factorial
from operator import add, sub


class Form(tuple):
    """An integer linear form in (X_1,...,X_n,Y_1,...,Y_n)."""

    def __add__(self, other):
        return Form(map(add, self, other))

    def __sub__(self, other):
        return Form(map(sub, self, other))


def execute(x, y, role, send):
    """Return each site's coarse sum and its own correction in one slot.

    Sites have zero-based indices. send(i,j,value) returns the received
    payload. A receiving site otherwise sees only its input and prior state.
    """
    n = len(x)
    zero = x[0]-x[0]
    total = [None]*n
    if role == 0:
        # A: site 0 starts a descending cycle, then broadcasts ascending.
        incoming = [None]*n
        v = x[0]+y[0]
        for j in reversed(range(1,n)):
            incoming[j] = send((j+1) % n, j, v)
            v = incoming[j]+x[j]
        total[0] = send(1,0,v)-y[0]
        for j in range(1,n):
            total[j] = send(j-1,j,total[j-1])
        correction = [y[0]]+[incoming[j]-(total[j]-x[j]) for j in range(1,n)]
    elif role == 1:
        # B: site 1 has an empty prefix, then receives the first suffix.
        prefix, suffix = [None]*n, [None]*n
        prefix[1] = zero
        v = x[1]+y[1]
        for j in range(2,n):
            prefix[j] = send(j-1,j,v)
            v = prefix[j]+x[j]+y[j]
        prefix[0] = send(n-1,0,v)
        suffix[1] = send(0,1,prefix[0]+x[0])
        for j in range(1,n-1):
            suffix[j+1] = send(j,j+1,suffix[j]-y[j])
        total[-1] = suffix[-1]-y[-1]
        for j in reversed(range(n-1)):
            total[j] = send(j+1,j,total[j+1])
        correction = [prefix[0]-(total[0]-x[0])]
        correction.extend(prefix[j]+suffix[j]-total[j] for j in range(1,n))
    else:
        # A spanning path for each remaining coarse-only slot.
        v = x[0]
        for j in range(1,n):
            v = send(j-1,j,v)+x[j]
        total[-1] = v
        for j in reversed(range(n-1)):
            total[j] = send(j+1,j,total[j+1])
        correction = [zero]*n
    return total, correction


def certificate(n):
    log = []

    def send(i,j,v):
        assert (i-j) % n in (1,n-1)
        assert min(v)>=0 and max(v)==1
        log.append((i,j,sum(v)))
        return v

    basis = [Form(int(i==j) for j in range(2*n)) for i in range(2*n)]
    x,y = basis[:n],basis[n:]
    zero = Form([0]*(2*n))
    slots, corrections = [],[]
    for role, count in enumerate((2*n-1,3*n-3,2*n-2)):
        log.clear()
        total, k = execute(x,y,role,send)
        assert len(log)==count and total==[sum(x,zero)]*n
        corrections.append(k)
        slots.append(tuple(log))
    a,b,c = corrections
    for j in range(n):
        assert a[j]+b[j]==sum(y,zero) and c[j]==zero
        assert max(sum(map(abs,a[j])),sum(map(abs,b[j])))<=2*n
    return slots


def schedule(slots,m):
    return slots[0]+slots[1]+slots[2]*(m-2)


def balance(n,m,slots):
    packets = schedule(slots,m)
    count = len(packets)
    assert Fraction(count,m)==2*(n-1)+Fraction(n,m)
    # Split each role further into equal-length subchunks and apply all
    # cycle rotations and reflections. Each traversal maps to each arc
    # exactly once, so payload widths are balanced as well as counts.
    arcs, terms = Counter(), Counter()
    for offset,step in product(range(n),(1,-1)):
        for i,j,k in packets:
            arc = (offset+step*i)%n,(offset+step*j)%n
            arcs[arc] += 1
            terms[arc,k] += 1
    assert len(arcs)==2*n and set(arcs.values())=={count}
    assert Counter(k for _,_,k in packets)==Counter({k:terms[(0,1),k] for _,_,k in packets})
    assert all(terms[arc,k]==terms[(0,1),k] for arc,k in terms)
    assert Fraction(count,2*n*m)==(n-1+Fraction(n,2*m))/n
    # For a complete graph each input arc maps to any given directed arc
    # under exactly (n-2)! permutations. No factorial enumeration.
    assert Fraction(count*factorial(n-2),factorial(n)*m)==Fraction(count,n*(n-1)*m)


def bits(k,b):
    """Number of bits for the sum of k unsigned b-bit indices."""
    return (k*((1<<b)-1)).bit_length()


def replay(x,y,m,a,slots):
    n = len(x)
    assert a%m==0
    width = a//m
    mask = (1<<width)-1
    target = (sum(x)<<a)+sum(y)
    accumulated = [0]*n
    for seed in range(m):
        trace = iter(schedule(slots,m))

        def send(i,j,v):
            src,dst,k = next(trace)
            assert (i,j)==(src,dst) and 0<=v<=k*mask
            w = bits(k,width)
            assert v < 1<<w
            return v & ((1<<w)-1)

        answer = [0]*n
        for role in range(m):
            shift = ((seed+role)%m)*width
            X = [(v>>shift)&mask for v in x]
            Y = [(v>>shift)&mask for v in y]
            total, k = execute(X,Y,role,send)
            assert total==[sum(X)]*n
            for j in range(n):
                answer[j] += ((total[j]<<a)+m*k[j])<<shift
        assert next(trace,None) is None
        for j,value in enumerate(answer):
            assert abs(value-target) <= (2*m+1)*n*((1<<a)-1)
            accumulated[j] += value
    assert accumulated==[m*target]*n


def costs(n,m,a,slots,frames=None):
    """Charge a fixed-length binary symbol for each directed traversal.

    The tree sends the entire coarse field and one seed-selected fine
    chunk in each direction. A subtree of k sources uses one mixed-radix
    symbol for the two sums. Side information beyond subtree size is not
    used for compression. When frames is set, use one 16-byte header per
    traversal for the entire block and round each packet up to a byte.
    """
    assert a%m==0
    width = a//m

    def charge(w):
        return w if frames is None else 128+8*((frames*w+7)//8)

    def tree_direction(k):
        coarse = 1+k*((1<<a)-1)
        fine = 1+k*((1<<width)-1)
        return charge((coarse*fine-1).bit_length())

    cycle = sum(charge(bits(k,width)) for i,j,k in schedule(slots,m))
    # For a rooted tree on s vertices, detach one child subtree of size k.
    # Its edge separates k from n-k in the original tree. Recursive costs
    # for the two remaining rooted trees use the same original n throughout.
    edge = [0]+[tree_direction(k)+tree_direction(n-k) for k in range(1,n)]
    best = [0,0]
    for s in range(2,n+1):
        best.append(min(best[k]+best[s-k]+edge[k] for k in range(1,s)))
    path = sum(edge)
    assert best[n] <= min(path,(n-1)*edge[1])
    return cycle, path, best[n]


def main():
    if not __debug__:
        raise SystemExit('Enable assertions')
    tables = {}
    tests = 0
    for n in range(3,31):
        slots = certificate(n)
        tables[n] = slots
        for m in (2,3,4,8):
            balance(n,m,slots)
            for a in (m,3*m,8*m):
                top = (1<<a)-1
                vectors = [[0]*n,[top]*n,
                           [top*(i%2) for i in range(n)],
                           [((i+1)*2654435761)&top for i in range(n)]]
                for i,j in ((0,0),(1,1),(1,0),(0,1),(2,3),(3,2),(2,2),(3,3)):
                    replay(vectors[i],vectors[j],m,a,slots)
                    tests += 1
    # Additional exhaustive check on 3 sites and two 2-bit fields per site.
    for field in product(range(4),repeat=6):
        replay(field[:3],field[3:],2,2,tables[3])
        tests += 1
    # At these sufficiently large widths the carry overhead is identical.
    # Test the measured slopes of the two explicit payload constructions.
    for n,m in product((3,7,14),(2,4)):
        lo,hi = [costs(n,m,a,tables[n]) for a in (32,64)]
        rates = tuple(Fraction(h-l,32) for h,l in zip(hi,lo))
        assert rates[0]==2*(n-1)+Fraction(n,m)
        assert rates[1]==rates[2]==2*(n-1)*(1+Fraction(1,m))
    print('Symbolic packet identities and cycle load checks: n=3..30, M=2,3,4,8')
    print('All seeds replayed for',tests,'integer inputs, including 4096 exhaustive triples.')
    print('Each triple of costs: cycle, path, best mixed-radix tree on the clique.')
    print('n M a | payload bits/frame | packet bits/1 frame | packet bits/120 frames')
    for n,m,a in product((3,7,14),(2,4),(8,16,32,64)):
        print(n,m,a,*['| '+' '.join(map(str,costs(n,m,a,tables[n],f)))
                     for f in (None,1,120)])


if __name__=='__main__':
    main()
