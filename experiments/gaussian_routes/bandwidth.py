"""All-active posterior risks and fixed-width link budgets. No timing claim."""
from functools import lru_cache
from itertools import combinations, product
from collections import Counter
import json
import os
from pathlib import Path

WIDTHS = list(product(range(17),repeat=2))
BUDGETS = [24,32,40,48,56,64,80,96]


def schedule(n):
    def graph(k):
        return [(i,j) for i,j in combinations(range(n),2) if min(j-i,n+i-j)<=k]

    def spanning(edges):
        z = {0}
        for _ in range(n):
            for a,b in edges:
                if a in z or b in z:
                    z.update([a,b])
        return len(z)==n

    def base(k):
        for s in combinations(graph(2),n-1):
            if sum(e in graph(1) for e in s)==k and spanning(s):
                return s
        raise ValueError

    def rotate(edges):
        return [[tuple(sorted(((i+t)%n,(j+t)%n))) for i,j in edges] for t in range(n)]

    line = [(i,i+1) for i in range(n-1)]
    plans = dict(path=[line],ring=rotate(line),radius2=rotate(base(1))+rotate(base(n-2)),
                 complete=rotate([(0,i) for i in range(1,n)]))
    for key,trees in plans.items():
        assert all(spanning(t) and len(t)==n-1 for t in trees)
        loads=Counter(e for tree in trees for e in tree)
        assert len(set(loads.values()))==1
        assert set(loads)==set(line if key=='path' else graph(dict(ring=1,radius2=2,complete=n)[key]))
    return plans


@lru_cache(None)
def cost(n,tag,b,p):
    # Separate packet per tree, direction and block. No coalescing across trees.
    if not b+p:
        return 0.,0.
    B = 120*n
    nt,peak = dict(path=(1,1),ring=(n,n-1),radius2=(2*n,n-1),complete=(n,2))[tag]
    assert B%nt==0
    size = (1+(n-1)*(2**b-1))**3*(1+(n-1)*(2**p-1))**6
    num = 16+((size**(B//nt)-1).bit_length()+7)//8
    return peak*num*8/B,2*(n-1)*nt*num/B


def audit(n,trees):
    import numpy as np
    rng = np.random.default_rng(347953)
    B = 120*n
    data = rng.integers(0,65536,size=(B,n,9),dtype=np.int64)
    data[0]=65535
    data[-1]=0
    for tag,plan in trees.items():
        for t,payload in zip(plan,np.split(data,len(plan))):
            # Bottom-up and top-down passes with actual integer tensors.
            parent = {0:None}
            order = [0]
            for u in order:
                for i,j in t:
                    if u==i or u==j:
                        v = i+j-u
                        if v not in parent:
                            order.append(v)
                            parent[v]=u
            values = [payload[:,i].copy() for i in range(n)]
            for v in order[:0:-1]:
                assert values[v].max()<=(n-1)*65535
                values[parent[v]] += values[v]
            for v in order[1:]:
                msg = values[parent[v]]-values[v]
                assert msg.min()>=0 and msg.max()<=(n-1)*65535
                values[v] += msg
            assert all(np.array_equal(payload.sum(axis=1),ans) for ans in values)


def mixture(costs,loss,budget,balanced=False):
    hull=[]
    for x,y,i in sorted((x,y,i) for i,(x,y) in enumerate(zip(costs,loss))
                        if not balanced or WIDTHS[i][0]==WIDTHS[i][1]):
        if hull and (hull[-1][0]==x or hull[-1][1]<=y):
            continue
        while len(hull)>=2:
            a,u,_=hull[-2]
            d,v,_=hull[-1]
            if (d-a)*(y-v)>(v-u)*(x-d):
                break
            hull.pop()
        hull.append((x,y,i))
    if budget>=hull[-1][0]:
        return [[hull[-1][2],1.]]
    for (x,_,i),(z,_,j) in zip(hull,hull[1:]):
        if x<=budget<=z:
            w = (budget-x)/(z-x)
            return [[i,1-w],[j,w]]
    raise AssertionError


def run(name,fold):
    import numpy as np
    from real_data import load
    train,val,test,meta = load(name,os.environ['DATA_ROOT'],fold)
    n = len(meta['dims'])
    a = train.shape[1]//n
    trees = schedule(n)
    audit(n,trees)
    eig,V = np.linalg.eigh(train.T@train/len(train))
    U = (V[:,-3:]*np.sqrt(.9*eig[-3:])).reshape(n,a,3)
    H = 1.-np.sum(U**2,axis=-1)
    assert H.min()>0
    R = np.eye(a)/H[:,:,None]
    static = np.eye(3)+sum(U[i].T@np.diag(1/(1+H[i]))@U[i] for i in range(n))
    ij = np.triu_indices(3)
    seed = 772345+10*n+2*fold

    def signals(data,seed):
        rng = np.random.default_rng(seed)
        x = data.reshape(-1,n,a)
        info = x+rng.normal(size=x.shape)
        G = rng.normal(size=(*x.shape,a))
        J = .25*np.eye(a)+G@G.swapaxes(-1,-2)/a
        info += (J@x[...,None]+np.linalg.cholesky(J)@rng.normal(size=(*x.shape,1)))[...,0]
        C = np.linalg.inv(R+np.eye(a)+J)
        A = C@(R@U)
        b = (A.swapaxes(-1,-2)@info[...,None])[...,0]
        loc = (C@info[...,None])[...,0]
        prior = U.swapaxes(-1,-2)@(U/(1+H[...,None]))
        change = (R@U).swapaxes(-1,-2)@(U-A)-prior
        return x,loc,A,np.concatenate([b,change[:,:,ij[0],ij[1]]],axis=2)
    valid=signals(val,seed)
    ranges=abs(valid[-1]).max(axis=(0,1))
    assert ranges.min()>0

    def risks(inputs):
        x,loc,A,source=inputs
        def unpack(f):
            K = np.empty((len(f),3,3))
            K[:,ij[0],ij[1]]=K[:,ij[1],ij[0]]=f
            return static+K
        def local(mu):
            return loc+(A@mu[:,None])[:,:,:,0]
        original = source.sum(axis=1)
        J = unpack(original[:,3:])
        M = np.linalg.inv(J)
        L = np.linalg.cholesky(M)
        mu = M@original[:,:3,None]
        ref = local(mu)
        z = np.clip((source/ranges+1)*.5,0,1)
        sums = []
        for bits in range(17):
            m = 1<<bits
            idx = np.minimum(np.floor(z*m),m-1).astype(np.int64)
            sums.append((2*(idx.sum(axis=1)+n*.5)/m-n)*ranges)
        result = {}
        for p in range(17):
            Jh = unpack(sums[p][:,3:])
            ev,V = np.linalg.eigh(Jh)
            invalid = int((ev.min(axis=1)<=0).sum())
            # Conditional on this model all increments are PSD. At minimum
            # the unit prior is public and applies to every frame.
            small=ev.min(axis=1)<1
            if small.any():
                Jh[small] = (V[small]*np.maximum(ev[small],1)[:,None,:])@V[small].swapaxes(-1,-2)
            Mh = np.linalg.inv(Jh)
            err = np.linalg.eigvalsh(L.swapaxes(-1,-2)@(Jh-J)@L)
            c = (err-np.log1p(err)).sum(axis=1)
            for b in range(17):
                mh = Mh@sums[b][:,:3,None]
                pred = local(mh)
                d = mh-mu
                losses = (c+(d.swapaxes(-1,-2)@Jh@d)[:,0,0])*.5
                result[b,p]=[float(losses.mean()),float(np.mean((pred-x)**2)),
                             float(np.mean((pred-ref)**2)),invalid,int(small.sum())]
        return dict(rows=len(x), exact_mse=float(np.mean((ref-x)**2)),
                    clips=(abs(source)>ranges).sum(axis=(0,1)).tolist(),
                    grid=[result[i] for i in WIDTHS])

    va=risks(valid)
    te=risks(signals(test,seed+1))
    out={}
    for method in ['path','ring','radius2','complete','radius2_equal','path_oracle']:
        prices = [cost(n,method.split('_')[0],b,p) for b,p in WIDTHS]
        losses = [v[0] for v in (te if method=='path_oracle' else va)['grid']]
        rows=[]
        for F in BUDGETS:
            mix = mixture([v[0] for v in prices],losses,F,method=='radius2_equal')
            def weighed(seq):
                return sum(w*seq[i] for i,w in mix)
            peak,total = map(weighed,zip(*prices))
            assert peak <= F+1.e-8
            rows.append(dict(F=F,mix=mix,peak=peak,bytes=total,
                             test=list(map(weighed,zip(*te['grid'])))))
        out[method]=rows
        print(name,fold,method,rows[3]['test'],flush=True)
    return dict(name=name,fold=fold,sites=n,seed=seed,ranges=ranges.tolist(),
                trees=trees,minimum_svd=float(np.linalg.svd(U,compute_uv=False).min()),
                validation=va,test=te,runs=out)


if __name__=='__main__':
    values=[run(name,f) for name in ('sarcos','mfeat') for f in (0,1)]
    Path('bandwidth.json').write_text(json.dumps(values,allow_nan=False,indent=2)+'\n')
