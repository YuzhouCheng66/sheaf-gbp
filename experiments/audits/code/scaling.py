"""Warm decoder cost alone. Timing excludes layout construction and acquisition."""
from time import perf_counter_ns as ns
import numpy as np,csv
from cover import layout,exact_list,gaussian_candidates,audited,relative,fit,alignment,modes,design
from collections import defaultdict
def cross(S,Y,t):
    """Integer two-class solver. Square, ordered by rows then columns. Modest int64 inputs."""
    q=Y.shape[1]; assert t==1 and Y.shape==(2*q,q) and q>=3
    A,B=Y[:q],Y[q:].T
    d=A-B
    M=q*q*d-q*d.sum(0)-q*d.sum(1)[:,None]+d.sum()
    i,j=divmod(int(np.abs(M).argmax()),q)
    vs=[]
    for C in (B+d[(i+1)%q,:], A-d[:,(j+1)%q,None]):
        v=relative(C.ravel())
        if (np.ptp(v[S]-Y,axis=1)!=0).sum()<=1 and (not vs or not np.array_equal(vs[0],v)):vs.append(v)
    return vs

def single():
    rng=np.random.default_rng(63928)
    rows=[];logs=[]
    for t in (1,2):
      for q in ((3,5,7,11,17) if t==1 else (3,5,7)):
        for f in (alignment,modes,design):f.cache_clear()
        S=layout(q*q,t);m=len(S)
        choices={'plain':None,'mask':gaussian_candidates,'line':exact_list}
        if t==1:choices['cross']=cross
        timings=defaultdict(list);scores=defaultdict(list);init={}
        for k in range(-5,200):
            x=rng.integers(-2048,2048,q*q)
            Y=relative(x[S])
            w=('clean','spike','diffuse','offset')[k%4]
            if w=='spike':
                u=int(rng.integers(q*q));pos=np.argwhere(S==u); pos=pos[rng.permutation(len(pos))[:t]]
                Y[pos[:,0],pos[:,1]]+=int(rng.choice([-3701,3701]))
            if w=='diffuse':
                ix=rng.choice(m,t,replace=False)
                Y[ix]+=rng.integers(-4096,4096,(t,q))
            if w=='offset':Y+=rng.integers(-4096,4096,(m,1))
            y=Y.copy()
            def ask(Q):return relative(x[Q])
            for name in rng.permutation(list(choices)):
                start=ns()
                out=fit(S,Y) if name=='plain' else audited(S,Y,t,ask,solver=choices[name])
                elapsed=(ns()-start)*1.e-6
                ok=bool(np.ptp(out-x)<1.e-6)
                assert np.array_equal(Y,y)
                if name!='plain':assert ok,(q,t,k,name)
                if k==-5:init[name]=elapsed
                if k>=0:
                    timings[name].append(elapsed);scores[name].append(ok)
                    logs.append([q,t,name,k,w,elapsed,int(ok)])
            if t==1:
                as_set=lambda z:set(tuple(s) for s in z)
                assert as_set(cross(S,Y,t))==as_set(exact_list(S,Y,t))
        for key in choices:
            a=timings[key]
            row=[q,t,key,len(a),np.mean(scores[key]),init[key],np.median(a),np.quantile(a,.95),np.mean(a)]
            rows.append(row);print(q,t,key,*np.round(row[4:],5),flush=True)
    for name,header,data in [('scaling','q t solver n exact first_ms med_ms p95_ms mean_ms',rows),('scale_rows','q t solver rep world ms ok',logs)]:
        with open('results/'+name+'.csv','w') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(data)

if __name__=='__main__':single()
