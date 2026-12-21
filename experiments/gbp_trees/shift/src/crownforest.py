"""Verify CROWN-FOREST. Input files are the sealed PRISM tree and stable tables.

predict() uses local fields and a two-pass Ising marginal calculation only.
The archived independent ranks came from full hidden marginalisation. For
the extra small trees we also enumerate and compute those ranks here.
"""
from pathlib import Path
from itertools import combinations
import csv
import numpy as np
from prismtree import shapes, spins, sv

ROOT = Path('results/shift')
ZERO = 1.e-10
RTOL = 1.e-11


def cavity(J, h):
    return np.arctanh(np.tanh(J)*np.tanh(h))


def predict(m, b, chains, h):
    """Paths stored as (vertices, couplings), with IDs 0:m leaves, m:m+b junctions."""
    N = len(h)
    adj = [[] for _ in range(N)]
    for path, J in chains:
        assert len(path) == len(J)+1
        for i, j, k in zip(path[:-1], path[1:], J):
            adj[i].append((j, k))
            adj[j].append((i, k))
    order = [m]
    parent = {m: (-1, 0.)}
    for i in order:
        for j, k in adj[i]:
            if j != parent[i][0]:
                assert j not in parent
                parent[j] = i, k
                order.append(j)
    assert len(order) == N and sum(map(len, adj)) == 2*(N-1)
    partial = np.array(h, dtype=float)
    for i in reversed(order[1:]):
        j, k = parent[i]
        partial[j] += cavity(k, partial[i])
    fields = partial.copy()
    corr = {}
    for i in order[1:]:
        j, k = parent[i]
        left = fields[j]-cavity(k, partial[i])
        fields[i] += cavity(k, left)
        # Regression coefficient E[X_i | X_j] times sd(j)/sd(i).
        slope = (np.tanh(partial[i]+k)-np.tanh(partial[i]-k))*.5
        r = slope*np.cosh(fields[i])/np.cosh(fields[j])
        assert 0 < abs(r) < 1
        corr[i,j] = corr[j,i] = r
    t = np.sinh(fields)
    graph = {v: [] for v in range(m, m+b)}
    marked = set()
    active = one = two = none = 0
    tests = []
    for path, _ in chains:
        u,v = path[0],path[-1]
        # All path sites except branch endpoints are interior after adding reports.
        if any(h[i] != 0 for i in path if i not in graph):
            active += 1
            continue
        if min(u,v) < m:
            j = max(u,v)
            tests.append(abs(t[j]))
            if abs(t[j]) > ZERO:
                marked.add(j)
            continue
        r = np.prod([corr[i,j] for i,j in zip(path[:-1],path[1:])])
        a = abs(2*r*t[v]-(1+r*r)*t[u])
        c = abs(2*r*t[u]-(1+r*r)*t[v])
        tests.extend([a,c])
        if min(a,c)>ZERO:
            graph[u].append(v)
            graph[v].append(u)
            two += 1
        elif max(a,c)>ZERO:
            marked.add(u if a>ZERO else v)
            one += 1
        else:
            none += 1
    seen = set()
    components = slow = 0
    for i in graph:
        if i in seen:
            continue
        components += 1
        group = [i]
        seen.add(i)
        for u in group:
            for v in graph[u]:
                if v not in seen:
                    seen.add(v)
                    group.append(v)
        slow += int(marked.isdisjoint(group))
    assert components == b-two
    return dict(b=b,q=active,k=b+active,p=b+active-slow,slow=slow,
                components=components,marked=len(marked),one=one,two=two,none=none,
                min_positive=min((x for x in tests if x>ZERO),default=''),
                max_zero=max((x for x in tests if x<=ZERO),default=''))


def archive(z, mode):
    m,b,e,tid = [int(z[k]) for k in ('m','b','e','topology_id')]
    name,bb,edges = list(shapes(m))[tid]
    assert name==z['topology'] and b==bb and e==len(edges)
    J,h,mid = [np.fromstring(z[k],sep=' ') for k in ('J','h','mid')]
    J = J.reshape(-1,2)
    if mode not in ('tips','endpoints','all'):
        h[:m] = 0.
    if mode not in ('junctions','endpoints','all'):
        h[m:] = 0.
    if mode not in ('middle','all','cancel'):
        mid[:] = 0.
    if mode=='cancel':
        for j,(u,v) in enumerate(edges):
            if min(u,v)<m:
                L,R = J[j] if u<v else J[j,::-1]
                h[min(u,v)] = -.5*(cavity(L,mid[j]+R)+cavity(L,mid[j]-R))
    paths = [([u,m+b+j,v],J[j]) for j,(u,v) in enumerate(edges)]
    return predict(m,b,paths,np.r_[h,mid])


def ordinary():
    def key(z):
        return z['m'],z['topology'],z['rep']
    with (ROOT/'prism-tree.csv').open() as f:
        cases = {key(z):z for z in csv.DictReader(f)
                 if z['mode']=='biased' and int(z['m'])>=3}
    with (ROOT/'prism-stable.csv').open() as f:
        stable = list(csv.DictReader(f))
    assert len(cases)==112 and len(stable)==784
    assert len({(*key(z),z['mode']) for z in stable})==784
    for z in stable:
        pred = archive(cases[key(z)],z['mode'])
        P,K = int(z['p']),int(z['full'])
        out = {k:z[k] for k in ('m','topology','mode','rep')}
        yield dict(**out,**pred,ref_p=P,ref_k=K,
                   ok=int(pred['p']==P and pred['k']==K==int(z['expected'])))


def exact(m, chains, h):
    """Independent census for small trees, using every original spin as a target."""
    x = spins(len(h))
    logp = x@np.asarray(h)
    for path,J in chains:
        for i,j,k in zip(path[:-1],path[1:],J):
            logp += k*x[:,i]*x[:,j]
    p = np.exp(logp-logp.max())
    p /= p.sum()
    u = x-p@x
    c = u.T@(p[:,None]*u[:,:m])
    A = np.column_stack([u.T@(p*u[:,i]*u[:,j])
                         for i,j in combinations(range(m),2)])
    B = np.column_stack([u.T@(p*u[:,i]*u[:,j]*u[:,l])
                         - c[:,i]*c[j,l]-c[:,j]*c[i,l]-c[:,l]*c[i,j]
                         for i,j,l in combinations(range(m),3)])
    z = spins(m)
    kernel = ((1+.44*z[:,None,:]*z[None,:,:])/2).prod(axis=2)
    t = (p[:,None]*x).reshape(len(z),-1,len(h)).sum(axis=1)
    w = p.reshape(len(z),-1).sum(axis=1)@kernel
    mean = kernel.T@t/w[:,None]
    q = np.linalg.qr(np.c_[np.ones(len(z)),z]*np.sqrt(w)[:,None])[0]
    M = mean*np.sqrt(w)[:,None]
    ranks = [int(np.sum(sv(a)>RTOL)) for a in (A,np.c_[A,B],M-q@(q.T@M))]
    return dict(ref_p=ranks[0],ref_k=ranks[1],posterior=ranks[2])


def smalltrees():
    # Two junctions with one controlled vanishing derivative. Only v is
    # independently pinned, so incorrectly connecting u would change the count.
    J = [.82,-.78,.93,.88]
    tails = [([4+i//2,i],[j]) for i,j in enumerate(J)]
    for rho in [-.36,.36]:
        for case in ['one','near','both','regular']:
            tv = 0. if case=='both' else .23
            tu = 2*rho*tv/(1+rho*rho)+dict(one=0.,near=.0001,both=0.,regular=.12)[case]
            mu = np.array([tu,tv])/np.sqrt(1+np.square([tu,tv]))
            xy = spins(2)
            prod = xy[:,0]*xy[:,1]
            joint = (1+xy@mu+prod*(mu.prod()+rho*np.sqrt(np.prod(1-mu*mu))))/4
            assert joint.min()>0
            a,b,k = np.c_[xy,prod].T@np.log(joint)/4
            h = [.18,-.12,.16,0.,a,b]
            for j in range(4):
                h[4+j//2] -= cavity(J[j],h[j])
            yield case+'_'+('positive' if rho>0 else 'negative'),tails+[([4,5],[k])],h
    # Longer inactive and active paths. Two intentionally cancelling
    # terminal fields leave the original leaf marginal conditional means
    # antisymmetric while an interior mixed coefficient remains.
    for n in [1,2,3,4]:
        for case in ['zero','root','middle','tail','both','tuned']:
            h = [0.,.2,0.,-.17,.14,-.23]+[0.]*(2*n)
            if case=='zero':
                h = [0.]*len(h)
            a = [.91*(-1)**i for i in range(n+1)]
            d = [.85*(-1)**(i//2) for i in range(n+1)]
            paths = tails[1:]+[([4]+list(range(6,6+n))+[5],a),
                               ([4]+list(range(6+n,6+2*n))+[0],d)]
            if case in ('middle','both'):
                h[6+n//2] = -.25
            if case in ('tail','both','tuned'):
                h[6+n+n//2] = .31
            if case=='tuned':
                def end(s):
                    y = d[0]*s
                    for j in range(n):
                        y = cavity(d[j+1],y+h[6+n+j])
                    return y
                h[0] = -.5*(end(1.)+end(-1.))
            yield case+'_length'+str(n),paths,h


def specials():
    for case,paths,h in smalltrees():
        out = predict(4,2,paths,h)
        ref = exact(4,paths,h)
        fine = out['k']==ref['ref_k']==ref['posterior'] and out['p']==ref['ref_p']
        if case.startswith('one_'):
            fine &= out['one']==1 and out['slow']==1
        if case.startswith('near_'):
            fine &= out['two']==1 and out['slow']==0
        if case.startswith('both_') and 'length' not in case:
            fine &= out['none']==1 and out['slow']==2
        yield dict(case=case,n=len(h),**out,**ref,ok=int(fine))


if __name__=='__main__':
    failure = []
    for name,rows in [('forest',list(ordinary())),('special',list(specials()))]:
        with (ROOT/f'crown-{name}.csv').open('x',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        fail = [x for x in rows if not x['ok']]
        failure.extend(fail)
        print(name,'cases',len(rows),'fast',sum(x['p'] for x in rows),
              'slow',sum(x['slow'] for x in rows),'mismatches',len(fail),flush=True)
    if failure:
        raise AssertionError(failure[:5])
