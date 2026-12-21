"""Predictive risk on the classical 15-node Skutella relay network."""
import itertools
import json
import math
from pathlib import Path
from statistics import mean

R, N, K, T, BLOCK = 7, 15, 8, 28, 128
SEED = 918342
BUDGETS = list(range(10000, 20001, 2000))
METHODS = ['code', 'tree', 'ideal_tree', 'star', 'ideal_star']
WIDTHS = list(itertools.product(range(31), repeat=2))
LEAVES = range(1, 8)
RELAYS = range(8, 15)
ADJ = {i: [j for j in RELAYS if (i & (j-7)).bit_count() % 2] for i in LEAVES}
PARENT = {i: next(j for j in (8,9,11) if j in ADJ[i]) for i in LEAVES}


def base(j, b):
    return 1 + j*((1 << b)-1)


def lower(b, p, hull):
    # For a split with j and k-j sources, products of alphabet sizes
    # are smallest at j=1 or k-1 among the nonempty proper splits.
    return (14*R*(b+math.log2(base(14,b))) +
            T*(hull*(p+math.log2(base(7,p)))+(14-hull)*math.log2(base(8,p))))


def basis():
    import numpy as np
    # Columns labelled 1,3,5,7,2,4,6. Every leaf sees an integer basis.
    C = {k: np.eye(4,dtype=np.int64)[:,a] for a,k in enumerate([8,10,12,14])}
    C.update({9:np.array([1,1,1,0]),11:np.array([1,1,0,1]),13:np.array([0,1,1,1])})
    out = {}
    for i in LEAVES:
        A = np.stack([C[j] for j in ADJ[i]], axis=1)
        inv = np.rint(np.linalg.inv(A)).astype(np.int64)
        assert np.array_equal(A@inv, np.eye(4)) and abs(inv).max() == 1
        for j,v in zip(ADJ[i],inv):
            out[i,j] = v.tolist()
    return {k:v.tolist() for k,v in C.items()}, out


def packets(mode,b,p,factors):
    # Each entry is source, destination, vector summands, number of
    # precision coordinates, width of each precision interval in units q.
    fields = []
    if mode == 'star':
        for j in range(1,N):
            active = int(j < K)
            fields.extend([(j,0,1,T,active),(0,j,14,T,K-active)])
    else:
        assert mode in ('code','tree')
        for i in LEAVES:
            parent = PARENT[i]
            if mode == 'code':
                for j in ADJ[i]:
                    fields.append((i,j,int(j==parent),T//4,sum(map(abs,factors[i,j]))))
            else:
                fields.append((i,parent,1,T,1))
            fields.append((parent,i,14,T,7))
        for j in RELAYS:
            z = list(PARENT.values()).count(j)
            if mode == 'code':
                width = sum(sum(map(abs,v)) for (i,u),v in factors.items() if u==j)
                fields.extend([(j,0,1+z,T//4,width),(0,j,14-z,T,8)])
            else:
                fields.extend([(j,0,1+z,T,z),(0,j,14-z,T,8-z)])
    trace = []
    for u,v,w,k,s in fields:
        size = base(w,b)**R * base(s,p)**k
        if size > 1:
            bits = (size**BLOCK-1).bit_length()
            trace.append([u,v,w,k,s,bits,(bits+7)//8+16])
    return trace


def prices(factors):
    costs = {m:[] for m in METHODS}
    for b,p in WIDTHS:
        for mode in ('code','tree','star'):
            count = sum(k[-1] for k in packets(mode,b,p,factors))
            costs[mode].append(count*8/BLOCK)
        costs['ideal_tree'].append(lower(b,p,10))
        costs['ideal_star'].append(lower(b,p,7))
        assert costs['ideal_tree'][-1] <= costs['tree'][-1]+1.e-7
        assert costs['ideal_star'][-1] <= costs['star'][-1]+1.e-7
    return costs


def audit(C, factors):
    import numpy as np
    rng = np.random.default_rng(SEED+1)
    checked = 0
    for b in range(31):
        q = (1<<b)-1
        # Independent integer endpoint check, including zero, all-high and
        # every extreme pattern on each four-dimensional group.
        X = rng.integers(0,q+1,(BLOCK, N, T),dtype=np.int64)
        H = rng.integers(0,q+1,(BLOCK, N, R),dtype=np.int64)
        for a,pattern in enumerate(itertools.product((0,q),repeat=4)):
            X[a] = list(pattern)*7
            H[a] = pattern[0]
        X[:,8:] = 0
        hp = {j:H[:,j].copy() for j in RELAYS}
        ps = {j:np.zeros((BLOCK,T//4),dtype=np.int64) for j in RELAYS}
        limits = {j:[0,0] for j in RELAYS}
        for (i,j),v in factors.items():
            y = X[:,i].reshape(BLOCK,-1,4)@np.array(v)
            lo,hi = q*sum(min(x,0) for x in v), q*sum(max(x,0) for x in v)
            assert lo<=y.min()<=y.max()<=hi
            ps[j] += y
            limits[j][0] += lo
            limits[j][1] += hi
            if j==PARENT[i]:
                hp[j] += H[:,i]
        total = X[:,0].copy()
        h = H[:,0]+sum(hp.values())
        for j in RELAYS:
            assert limits[j][0]<=ps[j].min()<=ps[j].max()<=limits[j][1]
            total += (ps[j][:,:,None]*np.array(C[j])).reshape(BLOCK,T)
            z = list(PARENT.values()).count(j)
            assert 0<=hp[j].min() and hp[j].max()<base(z+1,b)
            assert 0<=(h-hp[j]).min() and (h-hp[j]).max()<base(14-z,b)
        assert np.array_equal(total,X.sum(axis=1))
        assert np.array_equal(h,H.sum(axis=1))
        assert 0<=total.min() and total.max()<base(8,b)
        for i in LEAVES:
            recovered = X[:,i]+(total%base(7,b)-X[:,i])%base(7,b)
            assert np.array_equal(recovered,total)
            assert 0<=(h-H[:,i]).min() and (h-H[:,i]).max()<base(14,b)
        checked += BLOCK
    return checked


def losses(seed, size):
    import numpy as np
    rng = np.random.default_rng(seed)
    upper = np.triu_indices(R)
    # Eight positive definite updates I/4 + perturbation, plus a unit prior.
    unit = 1/32
    x = rng.random((size,K,T))
    def precision(y):
        F = np.zeros((size,R,R))
        s = (y.sum(axis=1)*2-K)*unit
        F[:,upper[0],upper[1]] = F[:,upper[1],upper[0]] = s
        return F+3*np.eye(R)
    J = precision(x)
    M = np.linalg.inv(J)
    L = np.linalg.cholesky(M)
    eye = np.eye(R)
    risk = []
    check = []
    for p in range(31):
        Jh = precision((np.floor(x*2**p)+.5)/2**p)
        Mh = np.linalg.inv(Jh)
        # Evaluate eigenvalue remainder without subtracting two logdets.
        e = np.linalg.eigvalsh(L.swapaxes(-2,-1)@(Jh-J)@L)
        f = e-np.log1p(e)
        small = abs(e)<1.e-5
        y = e[small]
        f[small] = y*y*(.5-y/3+y*y/4)
        constant = f.sum(axis=1)
        def square(A):
            return (A*(Jh@A)).sum(axis=(1,2))
        v,w = (N/3)*square(Mh-M),(N/3)*square(M)
        risk.append([float(a.mean()) for a in (constant,v,w)])
        if p in (0, 7, 16, 27):
            exact = np.trace(Jh@M,axis1=1,axis2=2)-R-np.linalg.slogdet(Jh@M)[1]
            b = p
            # Second quadrature for the mean term. Independent centered
            # orthogonal point masses with the required covariance suffice.
            delta = 4.**(-b)
            U = np.concatenate([(Mh-M)*math.sqrt(N/3*(1-delta)),
                                M*math.sqrt(N/3*delta)],axis=2)
            alt = (exact+np.trace(U.swapaxes(-1,-2)@Jh@U,axis1=1,axis2=2))/2
            primary = (constant+(1-delta)*v+delta*w)/2
            err = float(abs(primary-alt).max())
            assert err < 3.e-14
            check.append(err)
    return dict(seed=seed, n=size, components=risk, errors=check)


def grid(res):
    return [.5*(c+(1-4.**(-b))*v+4.**(-b)*w) for b,p in WIDTHS
            for c,v,w in [res['components'][p]]]


def interpolate(prices, values, budget):
    hull = []
    for x,y,i in sorted((x,y,i) for i,(x,y) in enumerate(zip(prices,values))):
        if hull and (hull[-1][0]==x or hull[-1][1]<=y):
            continue
        while len(hull)>=2:
            a,u,_ = hull[-2]
            d,v,_ = hull[-1]
            if (d-a)*(y-v)>(v-u)*(x-d):
                break
            hull.pop()
        hull.append((x,y,i))
    assert hull[0][0]<=budget
    if budget>=hull[-1][0]:
        return [[hull[-1][2],1.]]
    for (x,_,i),(z,_,j) in zip(hull,hull[1:]):
        if x<=budget<=z:
            s = (budget-x)/(z-x)
            return [[i,1-s],[j,s]]
    raise AssertionError


def policies(costs, val, test):
    vals = grid(val)
    runs = list(map(grid,test))
    avg = list(map(mean,zip(*runs)))
    by_method = {}
    for mode in METHODS:
        plans = []
        scores = avg if mode.startswith('ideal') else vals
        for F in BUDGETS:
            mix = interpolate(costs[mode],scores,F)
            def expectation(seq):
                return sum(w*seq[i] for i,w in mix)
            assert expectation(costs[mode])<=F+1.e-8
            plans.append(dict(F=F, mix=mix, risk=expectation(avg),
                              tests=list(map(expectation,runs))))
        by_method[mode] = plans
        print(mode,[f"{v['risk']:.5g}" for v in plans],flush=True)
    return by_method


if __name__ == '__main__':
    C, factors = basis()
    count = audit(C, factors)
    costs = prices(factors)
    print('grid verified',count,flush=True)
    val = losses(SEED+20,4096)
    test = [losses(SEED+80+i,512) for i in range(10)]
    plans = policies(costs,val,test)
    result = dict(checked=count,columns=C, factors=[[i,j,v] for (i,j),v in factors.items()],
                  plans=plans, validation=val, test=test, costs=costs)
    Path('score.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
