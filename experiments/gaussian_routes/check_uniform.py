"""Uniform-in-M cycle construction, verified using integer arithmetic.

Reuse the A/B traversals and the path sum from check_coin_cycle. Each
source input is an integer divided by B*2**ell. In particular the test
does not assume that the source has a terminating binary expansion.
Prices are per scalar and execution, in payload bits, with a pre-shared
seed. No packet headers, seed distribution or model fitting are charged.
"""
from functools import lru_cache
from fractions import Fraction
from itertools import product

from check_coin_cycle import bits, certificate, execute


@lru_cache(None)
def layout(ell, m):
    """Return mask width, padded coarse width and a proper cyclic coloring."""
    assert ell >= 1 and m >= 2
    w = (ell+m-1)//m
    colors = tuple(s % 2 for s in range(m-m%2)) + ((2,) if m%2 else ())
    assert len(colors)==m and all(colors[s-1]!=colors[s] for s in range(m))
    padded = max(ell, (2+m%2)*w)
    assert ell <= padded <= ell+2
    return w,padded,colors


def lengths(ell,m):
    """Each slot is an independent exact sum with its own carry space."""
    w,padded,_ = layout(ell,m)
    tail = padded-(2+m%2)*w
    return ((0,w),(1,w)) + ((2,w),)*(m%2) + (((2,tail),) if tail else ()) + ((2,1),)


def price(n,ell,m,slots):
    """Compare exact per-traversal sizes with an n-only remainder bound."""
    w,padded,_ = layout(ell,m)
    plan = lengths(ell,m)
    cost = sum(bits(k,b) for role,b in plan for _,_,k in slots[role])
    raw = sum(len(slots[role])*b for role,b in plan)
    assert raw == (5*n-4)*w + 2*(n-1)*(padded-2*w+1)
    # At most two remaining coarse intervals, plus the 1-bit indicator.
    # A/B packets sum at most 2n-1 terms, path packets at most n.
    carry = (5*n-4)*(2*n-2).bit_length()+6*(n-1)*(n-1).bit_length()
    ideal = (2*(n-1)+Fraction(n,m))*ell
    slack = n+6*(n-1)+carry
    assert ideal <= raw <= cost <= raw+carry <= ideal+slack
    return cost, cost-ideal, slack


def traverse(role, width, x, y, slots):
    """Check each traversal against its fixed directed packet sequence."""
    trace = iter(slots[role])

    def send(i,j,value):
        src,dst,k = next(trace)
        assert (src,dst)==(i,j)
        assert 0 <= value <= k*((1<<width)-1)
        budget = bits(k,width)
        assert value.bit_length() <= budget
        return value & ((1<<budget)-1)

    total,corr = execute(x,y,role,send)
    assert next(trace,None) is None and total==[sum(x)]*len(x)
    return total,corr


def check(nums,B,ell,m,slots):
    n = len(nums)
    assert all(0<=v<(B<<ell) for v in nums)
    w,padded,colors = layout(ell,m)
    masks = 2+m%2
    K = 1<<(m*w)
    X,r = zip(*(divmod(v,B) for v in nums))
    k,t = zip(*(divmod(m*u,B) for u in r))
    fine,omitted = zip(*(divmod(K*u,B) for u in t))
    assert all(0<=a<m for a in k)
    zero = [0]*n
    combined = [0]*n
    pair = [[0]*n for _ in range(m)]
    mask = (1<<w)-1
    for s in range(m):  # digits and seeds indexed from zero here
        coarse,extra = [0]*n,[0]*n
        c = (s+1)%m
        plan = iter(lengths(ell,m))

        def packet(role,b,x,y):
            assert next(plan)==(role,b)
            return traverse(role,b,x,y,slots)

        for role,digit in enumerate((s,c)):
            shift = colors[digit]*w
            place = (m-1-digit)*w
            # The same digit uses the same X mask in its two executions.
            xs = [(v>>shift)&mask for v in X]
            ys = [(v>>place)&mask for v in fine]
            total,corr = packet(role,w,xs,ys)
            for j in range(n):
                coarse[j] += total[j]<<shift
                extra[j] += corr[j]<<place
                pair[digit][j] += corr[j]
                assert abs(corr[j]) <= 2*n*mask

        unused = set(range(masks))-{colors[s],colors[c]}
        assert len(unused)==m%2
        rest = [(u*w,w) for u in unused]
        if padded > masks*w:
            rest.append((masks*w,padded-masks*w))
        for shift,b in rest:
            field = [(v>>shift)&((1<<b)-1) for v in X]
            total,_ = packet(2,b,field,zero)
            for j in range(n):
                coarse[j] += total[j]<<shift
        assert coarse==[sum(X)]*n
        ones,_ = packet(2,1,[int(s < u) for u in k],zero)
        assert next(plan,None) is None
        for j in range(n):
            # In units of delta/K. Signed terms are local, never transmitted.
            estimate = (coarse[j]+ones[j])*K+extra[j]
            assert abs(B*estimate-K*sum(nums)) <= 5*n*B*K
            combined[j] += estimate

    for digit,totals in enumerate(pair):
        target = sum((v>>((m-1-digit)*w)) & mask for v in fine)
        assert totals==[target]*n
    for total in combined:
        # Exact bias in units of delta/(B*K*M), including the truncated tail.
        bias = m*K*sum(nums)-B*total
        assert bias==sum(omitted) and 0<=bias<n*B
        assert (bias<<ell) <= n*B*K*m  # normalized bias <= n*delta**2
    return sum(omitted)>0


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    cases = runs = truncated = 0
    states = (2,3,4,5,7,8,16,31)
    levels = (1,2,7,16,23,64)
    samples = []
    for n in (3,7,14):
        slots = certificate(n)
        for ell,m in product(levels,states):
            sample = price(n,ell,m,slots)
            if n==7 and ell==23:
                samples.append((m,sample))
            B = 257
            last = (B<<ell)-1
            values = [[0]*n,[last]*n,[last*(i%2) for i in range(n)],
                      [((i+13)*2654435761)%(last+1) for i in range(n)],
                      [((last+1)*(i+1))//(n+1) for i in range(n)]]
            for nums in values:
                truncated += check(nums,B,ell,m,slots)
                cases += 1
                runs += m
    # Every triple x_i in {0, .1, ..., .9}. Two leading zeros are necessary.
    slots = certificate(3)
    for nums in product(range(10),repeat=3):
        truncated += check(nums,5,1,3,slots)
        cases += 1
        runs += 3
    assert 0<truncated<cases
    print('n = 3, 7, 14; M =',states,'; ell =',levels)
    print(cases,'input instances,',runs,'seed executions,',truncated,'nonzero truncation biases')
    print('n=7 ell=23: M, exact payload bits, excess over leading term, n-only bound')
    for m,(cost,excess,bound) in samples:
        print(m,cost,excess,bound)


if __name__=='__main__':
    main()
