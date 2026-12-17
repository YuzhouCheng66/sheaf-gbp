"""Algebraic ordinary GBP and equal-mechanism fit using the same incidences."""
from scaling import *
def fast(S,Y,t):
    # Distinct directions; implicitly centered global RHS.
    d=t+1;q=Y.shape[1];v=S.ravel()
    scores=Y-Y.mean(1,keepdims=True)
    rhs=np.bincount(v,weights=scores.ravel(),minlength=q*q)
    z=np.bincount(v,weights=np.repeat(rhs[S].mean(1),q),minlength=q*q)
    return (rhs+z/t)/d
def projected(S,Y,t):
    # Exact integer test for zero minimum RSS after each deletion
    q=Y.shape[1];assert t==1
    A,B=Y[:q],Y[q:].T
    D=A-B
    M=q*q*D-q*D.sum(0)-q*D.sum(1)[:,None]+D.sum()
    d2=M*M; E=d2.sum()
    if E==0:return [relative((B+D[0]).ravel())]
    r=d2.sum(1);c=d2.sum(0)
    ans=[]
    i=int(r.argmax());j=int(c.argmax())
    if q*r[i]==(q-1)*E:ans.append(relative((B+D[(i+1)%q,:]).ravel()))
    if q*c[j]==(q-1)*E:ans.append(relative((A-D[:,(j+1)%q,None]).ravel()))
    return ans
def run():
    rng=np.random.default_rng(622)
    logs=[];data=[]
    for q,t in [(3,1),(5,1),(7,1),(11,1),(17,1),(3,2),(5,2),(7,2)]:
        S=layout(q*q,t)
        W=design(tuple(map(tuple,S)),q*q)[0]
        methods={'matrix':lambda s,y,t:W@y.ravel(),'fast':fast,'line':exact_list}
        if t==1:methods.update(cross=cross,project=projected)
        stats=defaultdict(list)
        for k in range(-8,192):
            x=rng.integers(-1024,1024,q*q)
            Y=relative(x[S])
            u=int(rng.integers(len(x)));pos=np.argwhere(S==u)
            ids=pos[rng.permutation(t+1)[:t]]
            Y[ids[:,0],ids[:,1]]+=int(rng.choice([-3073,3073]))
            def ask(Q):return relative(x[Q])
            refs={}
            for name in rng.permutation(list(methods)):
                fn=methods[name]
                raw=name in ('matrix','fast')
                tic=ns()
                out=fn(S,Y,t) if raw else audited(S,Y,t,ask,solver=fn)
                ms=(ns()-tic)*1.e-6
                refs[name]=out
                ok=np.ptp(out-x)<1.e-6
                assert ok==(not raw)
                if k>=0:
                    stats[name].append(ms)
                    logs.append([q,t,name,k,ms,int(ok)])
            assert np.allclose(refs['matrix'],refs['fast'],atol=1.e-8,rtol=0)
            if t==1:
                for setting in ('spike','none','packet'):
                    T=Y if setting=='spike' else relative(x[S])
                    if setting=='packet':T[int(rng.integers(len(T)))]+=rng.integers(-500,500,q)
                    z=[set(tuple(v) for v in fn(S,T,t)) for fn in (exact_list,projected,cross)]
                    assert z[0]==z[1]==z[2]
        for name,a in stats.items():
            row=[q,t,name,len(a),np.median(a),np.quantile(a,.95),np.mean(a)]
            data.append(row);print(q,t,name,*np.round(row[4:],6),flush=True)
    for name,header,rows in [('net','q t solver n med_ms p95_ms mean_ms',data),('net_rows','q t solver rep ms ok',logs)]:
        with open('results/'+name+'.csv','w') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
if __name__=='__main__':run()
