"""Fractional load programs. Verify with fractions independently of SciPy."""
from fractions import Fraction as F
from pathlib import Path
from cut_audit import cuts
import json

def cheap(n,E,T,weights,span):
    order=sorted(range(len(E)),key=lambda j:weights[j])
    B=set(range(n))
    if span:
        T=B
    best=None
    others=sorted(B-T)
    for mask in range(1<<len(others)):
        V=T|{v for j,v in enumerate(others) if mask>>j&1}
        a=list(range(n))
        work=[]
        w=0
        for idx in order:
            i,j=E[idx]
            if i not in V or j not in V or a[i]==a[j]:
                continue
            w+=weights[idx]
            work.append(idx)
            x,y=a[i],a[j]
            a=[x if v==y else v for v in a]
            if len(work)==len(V)-1:
                if best is None or w<best[0]:
                    best=w,tuple(sorted(work))
                break
    assert best is not None
    return best

def check_tree(n,E,T,idx):
    assert len(set(idx))==len(idx)
    nodes=set(T)
    for k in idx:
        assert 0<=k<len(E)
        nodes.update(E[k])
    assert len(idx)==len(nodes)-1
    reach=set([min(T)])
    for _ in range(n):
        for k in idx:
            if reach.intersection(E[k]):reach.update(E[k])
    assert reach==nodes

def certify(src,mode,o):
    n,E,T=src['n'],src['edges'],set(src['active'])
    e=len(E)
    z=F(o['peak'])
    prices=list(map(F,o['prices']))
    assert len(prices)==e and min(prices)>=0 and sum(prices)==1
    load=[F(0)]*e
    lower=0
    groups=['spanning']+(['steiner'] if mode=='shared' else [])
    for g in groups:
        span=g=='spanning'
        need=(18 if mode=='dense' else 12) if span else 6
        tot=F(0)
        for idx,q in o[g]:
            check_tree(n,E,set(range(n)) if span else T,idx)
            a=F(q)
            assert a>0
            tot+=a
            for j in idx:
                load[j]+=a
        assert tot==need
        lower+=need*cheap(n,E,T,prices,span)[0]
    if mode=='coded':
        x=list(map(F,o['arc']))
        y={int(k):F(v) for k,v in o['cut'].items()}
        assert len(x)==2*e and min(x)>=0 and all(v>0 for v in y.values())
        dual=[F(0)]*(2*e)
        for j,a in enumerate(x):
            load[j%e]+=a
        lower+=6*sum(y.values())
        for mask,idx in cuts(n,E,T):
            assert sum(x[j] for j in idx)>=6
            if mask in y:
                v=y.pop(mask)
                for j in idx:dual[j]+=v
        assert not y and all(a<=prices[j%e] for j,a in enumerate(dual))
    assert max(load)==z==lower,(z,lower)

def recover(rows, rhs):
    # Select a nonsingular subsystem numerically. Solve that subsystem over Q.
    import numpy as np
    from scipy.linalg import qr
    n=rows.shape[1]
    _,_,ids=qr(rows.T,mode='economic',pivoting=True)
    assert len(ids)>=n
    a=[[int(v) for v in rows[i]]+[int(rhs[i])] for i in ids[:n]]
    prev=1
    for i in range(n):
        j=next(j for j in range(i,n) if a[j][i]!=0)
        a[i],a[j]=a[j],a[i]
        pivot=a[i][i]
        for j in range(i+1,n):
            e=a[j][i]
            for k in range(i+1,n+1):
                v=pivot*a[j][k]-e*a[i][k]
                a[j][k],rem=divmod(v,prev)
                assert rem==0
            a[j][i]=0
        prev=pivot
    ans=[F(0)]*n
    for i in reversed(range(n)):
        ans[i]=(F(a[i][-1])-sum(a[i][j]*ans[j] for j in range(i+1,n)))/a[i][i]
    return ans

def exact_vectors(q,A,U,f,target,e,C):
    import numpy as np
    cols=np.flatnonzero(q.x>1.e-8)
    rows=np.flatnonzero(q.slack<1.e-8)
    lhs=np.vstack([A[:,cols],U[rows,:][:,cols].toarray()])
    rhs=np.r_[target,np.array([0]*e+[-6]*len(C))[rows]]
    x=[F(0)]*len(q.x)
    for i,v in zip(cols,recover(lhs,rhs)):
        x[i]=v
    # Use complementary slackness, retaining the support of the dual BFS.
    dual=np.flatnonzero(-q.ineqlin.marginals>1.e-8)
    tight=np.flatnonzero(q.lower.marginals<1.e-8)
    lhs=np.vstack([A[:,tight],-U[dual,:][:,tight].toarray()]).T
    sol=recover(lhs,f[tight])
    y=[F(0)]*len(q.slack)
    for j,v in zip(dual,sol[len(target):]):
        y[j]=v
    return x,y

def solve(src,mode):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.optimize import linprog
    n,E,T=src['n'],src['edges'],set(src['active'])
    e=len(E)
    C=cuts(n,E,T) if mode=='coded' else []
    cost=[1]*e
    labels=['spanning']+(['steiner'] if mode=='shared' else [])
    terms=[[cheap(n,E,T,cost,g=='spanning')[1]] for g in labels]
    target=[18 if mode=='dense' else 12]+([6] if mode=='shared' else [])
    for _ in range(2000):
        r,c,v=[],[],[]
        for j in range(e):
            r.append(j);c.append(0);v.append(-1)
        ne=1+2*e if C else 1
        if C:
            for i,(_,idx) in enumerate(C):
                r.extend([e+i]*len(idx));c.extend(j+1 for j in idx);v.extend([-1]*len(idx))
            for j in range(2*e):
                r.append(j%e);c.append(j+1);v.append(1)
        A=np.zeros((len(terms),ne+sum(map(len,terms))))
        index=ne
        for g,trees in enumerate(terms):
            for tree in trees:
                A[g,index]=1
                for j in tree:r.append(j);c.append(index);v.append(1)
                index+=1
        U=csr_matrix((v,(r,c)),shape=(e+len(C),index))
        f=np.zeros(index); f[0]=1
        q=linprog(f,A_ub=U,b_ub=[0]*e+[-6]*len(C),A_eq=A,b_eq=target,method='highs-ds')
        assert q.success
        w=-q.ineqlin.marginals[:e]
        done=True
        for g,trees in enumerate(terms):
            a,t=cheap(n,E,T,w,g==0)
            if a<q.eqlin.marginals[g]-1.e-8:
                assert t not in trees
                trees.append(t)
                done=False
        if done:break
    assert done
    x,y=exact_vectors(q,A,U,f,target,e,C)
    result=dict(peak=str(x[0]),prices=list(map(str,y[:e])))
    if C:
        result.update(arc=list(map(str,x[1:ne])),
                      cut={m:str(y[e+k]) for k,(m,_) in enumerate(C) if y[e+k]})
    i=ne
    for label,trees in zip(labels,terms):
        result[label]=[[list(t),str(x[i+j])] for j,t in enumerate(trees) if x[i+j]]
        i+=len(trees)
    certify(src,mode,result)
    return result

if __name__=='__main__':
    items=[]
    for i,src in enumerate(json.loads(Path('cuts.json').read_text())):
        ans={k:solve(src,k) for k in ['dense','shared','coded']}
        items.append(ans)
        print(i,*(row['peak'] for row in ans.values()),flush=True)
    Path('peak.json').write_text(json.dumps(items,indent=2)+'\n')
