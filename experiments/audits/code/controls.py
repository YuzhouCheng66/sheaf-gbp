"""Tighter timing controls. Compare pre-bound operators on a single task."""
from scaling import *
def bind(S,t):
    key=tuple(map(tuple,S))
    mat=design(key,int(S.max())+1)[0]
    rows,W,A=modes(key,t)
    def full(S,y,t):
        return mat@y.ravel()
    def mask(S,y,t):
        z=y[rows].astype(float);z-=z.mean(axis=2,keepdims=True)
        z=z.reshape(len(rows),-1,1)
        x=W@z
        err=np.sum((A@x-z)**2,axis=(1,2))
        return list(np.unique(np.rint(relative(x[err<1e-8,:,0])).astype(np.int64),axis=0))
    return full,mask
def benchmark():
    rng=np.random.default_rng(2379)
    logs=[];data=[]
    for q,t in [(3,1),(5,1),(7,1),(11,1),(17,1),(3,2),(5,2),(7,2)]:
        for fn in [alignment,modes,design]:fn.cache_clear()
        S=layout(q*q,t)
        plain,mask=bind(S,t)
        methods={'plain':plain,'mask':mask,'line':exact_list}
        if t==1:methods['cross']=cross
        stats=defaultdict(list)
        for k in range(-8,192):
            x=rng.integers(-1024,1024,q*q)
            Y=relative(x[S])
            u=int(rng.integers(len(x)));pos=np.argwhere(S==u)
            ids=pos[rng.permutation(t+1)[:t]]
            Y[ids[:,0],ids[:,1]]+=int(rng.choice([-3073,3073]))
            def ask(Q):return relative(x[Q])
            ref=None
            for name in rng.permutation(list(methods)):
                fn=methods[name]
                tic=ns()
                out=fn(S,Y,t) if name=='plain' else audited(S,Y,t,ask,solver=fn)
                ms=(ns()-tic)*1.e-6
                ok=np.ptp(out-x)<1.e-6
                assert ok==(name!='plain')
                if k>=0:
                    stats[name].append(ms)
                    logs.append([q,t,name,k,ms,int(ok)])
        for name,a in stats.items():
            row=[q,t,name,len(a),np.median(a),np.quantile(a,.95),np.mean(a)]
            data.append(row);print(q,t,name,*np.round(row[4:],6),flush=True)
        del plain,mask,methods,fn
    for name,header,rows in [('bound','q t solver n med_ms p95_ms mean_ms',data),('bound_rows','q t solver rep ms ok',logs)]:
        with open('results/'+name+'.csv','w') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
if __name__=='__main__':benchmark()
