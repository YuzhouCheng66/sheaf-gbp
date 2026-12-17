"""Position bias diagnostic. Reads prior LM outputs only. Run from district/."""
import itertools as it
import numpy as np
import json,csv,time,sys
from analyze import getdata,read,noise,G,BASE,writecsv,top
from cover import fit

PAIR=list(it.combinations(range(5),2))
H=np.eye(5)[np.repeat(np.arange(5),4)]
X=np.eye(10)[G.ravel()]
B=np.tile(np.eye(4),(5,1))
# x_0=beta_0=0 fixes the two additive degrees of freedom.
A=np.c_[X[:,1:],-H,B[:,1:]]
assert A.shape==(20,17) and np.linalg.matrix_rank(A)==17
L=np.linalg.pinv(A)
BB=np.vstack([np.zeros(20),L[-3:]])
# Independently construct orthogonal checks after deleting each worker.
# Up to scale their errors must agree with the closed-form rectangle residual.
CHECK=[]
for bad in range(5):
    keep=np.repeat(np.arange(5)!=bad,4)
    P=A[keep]
    assert np.linalg.matrix_rank(P)==15
    CHECK.append((keep,np.eye(16)-P@np.linalg.pinv(P)))
names=['uncorrected','mean','pooled','item']
def eta_1_free(y):
    def d(a,b):
        return y[a,b-1]-y[b,a]
    vals=[]
    for bad,(keep,Q) in enumerate(CHECK):
        a,b,c,h=sorted(set(range(5))-{bad})
        rect=d(a,c)-d(a,h)-d(b,c)+d(b,h)
        e=abs(float(rect))/4
        # Every rectangular check has 8 nonzero entries of equal magnitude
        # and opposite signs within each of four packets.
        proj=Q@y.flatten()[keep]
        assert abs(np.ptp(proj.reshape(4,4),axis=1).max()-e)<1e-8
        vals.append(e)
    return min(vals)
def split(ids):
    # Earliest whole groups under a fixed 64-item capacity, with a feasibility check.
    groups={}
    for i,key in enumerate(ids):groups.setdefault(str(key),[]).append(i)
    by_size={0:()}
    for pos in groups.values():
        for k,x in list(by_size.items()):
            z=k+len(pos)
            if z<=64 and z not in by_size:by_size[z]=x+tuple(pos)
    assert 64 in by_size
    train=np.array(sorted(by_size[64]))
    test=np.setdiff1d(np.arange(len(ids)),train)
    assert len(test)==64 and not set(ids[train])&set(ids[test])
    return train,test
def solve_bias(y,kind):
    if kind=='mean':
        z=y.mean(axis=(0,1))
        return z-z[0]
    if kind=='pooled':return BB@y.mean(axis=0).flatten()
    if kind=='item':return BB@y.flatten()
    if kind=='uncorrected':return np.zeros(4)
    raise ValueError(kind)
def main():
    records,meta=getdata()
    n=len(records)
    ids=np.load('results/hot-keys.npz')['uid'][:n]
    train,test=split(ids)
    groups,idx=np.unique(ids[test],return_inverse=True)
    rng=np.random.default_rng(192601)
    boot=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=5000)[:,idx]
    def ci(x):
        return np.percentile((boot@np.asarray(x))/boot.sum(1),[2.5,97.5]).tolist()
    Y=np.array([read(c)[0] for c in records])
    U=np.array([read(c)[1] for c in records])   # half-turn logits, aligned to the initial item order
    fitted={k:solve_bias(Y[train],k) for k in ['mean','pooled']}
    # Sanity check the linear estimator against a common-effect regression
    # after projecting out per-question document and chart origins.
    RR=np.eye(20)-A[:,:14]@np.linalg.pinv(A[:,:14])
    z=np.linalg.lstsq(RR@B[:,1:],(Y[train].reshape(64,-1)@RR.T).mean(axis=0),rcond=None)[0]
    assert np.allclose(fitted['pooled'][1:],z,atol=1e-9)
    free=np.array([eta_1_free(y) for y in Y])
    free_code=np.array([eta_1_free(np.rint(128*y)/128) for y in Y])
    # Fit every arm without loading gold relevance targets.
    rows=[];measured={k:[] for k in names}
    train_time={}
    def timed(fn):
        fn()
        times=[]
        for _ in range(7):
            t=time.perf_counter_ns()
            for _ in range(10):fn()
            times.append((time.perf_counter_ns()-t)/10000.)
        return float(np.median(times))
    for name in names:
        if '--timing' in sys.argv:
            train_time[name]=timed(lambda:solve_bias(Y[train],name)) if name in fitted else 0.
        for i in test:
            y=Y[i];u=U[i]
            params=lambda:fitted[name] if name in fitted else solve_bias(y,name)
            beta=params()
            pred=lambda:top(fit(G,y-params()))
            raw=pred()
            if '--timing' in sys.argv:measured[name].append(timed(pred))
            first=y-beta
            second=u-np.roll(beta,2)
            other=top(fit(G,second))
            drift=first-second
            drift-=drift.mean(axis=1,keepdims=True)
            assert min(noise(first)[1:])+1e-8>=free[i]
            rows.append(dict(i=int(i),arm=name,j=raw[0],k=raw[1],flip=int(raw!=other),
                             heldout_mse=float((drift**2).mean()),eta1=min(noise(first)[1:]),
                             b1=float(beta[1]),b2=float(beta[2]),b3=float(beta[3])))
    if '--timing' in sys.argv:
        (BASE/'bias_time.json').write_text(json.dumps(dict(fit=train_time,readout=measured))+'\n')
    tm=json.loads((BASE/'bias_time.json').read_text())
    gold=np.load('results/hot-keys.npz')['relevance']
    for w in rows:w['complete']=int(gold[w['i'],w['j']]+gold[w['i'],w['k']]==2)
    writecsv('bias.csv',rows)
    baseline=np.array([w['complete'] for w in rows if w['arm']=='uncorrected'])
    def cost(indices):
        c=[p for i in indices for p in records[i]['initial']]
        return dict(calls=len(c),tokens=sum(z['nt']+1 for z in c),seconds=sum(z['ns'] for z in c)/1e9)
    out=dict(train=train.tolist(),test=test.tolist(),groups=len(groups),
             train_cost=cost(train),test_cost=cost(test),order_test_extra=dict(
                calls=5*len(test),tokens=sum(z['nt']+1 for i in test for z in records[i]['shift'])),
             raw_ok=int((free<1.e-9).sum()),code_ok=int((free_code==0).sum()),
             within_grid=int((free<=1./128+1.e-9).sum()),min=float(free.min()),
             median=float(np.median(free)),q=np.percentile(free,[25,75]).tolist(),
             bounds=free.tolist(),coded=free_code.tolist(),arms={})
    tex=[]
    for name,label in zip(names,['No adjustment','Mean letter logit','Shared fit','Per-question fit']):
        v=[w for w in rows if w['arm']==name]
        get=lambda tag:np.array([w[tag] for w in v])
        complete=get('complete')
        s=out['arms'][name]=dict(coverage=float(complete.mean()*100),
            coverage_ci=ci(complete*100),wins=int((complete>baseline).sum()),losses=int((complete<baseline).sum()),
            delta_ci=ci(100*(complete-baseline)),flip=int(get('flip').sum()),
            median_eta=float(np.median(get('eta1'))),rmse=float(np.sqrt(get('heldout_mse').mean())),
            readout_us=float(np.median(tm['readout'][name])),
            training_us=tm['fit'][name],beta=fitted[name].tolist() if name in fitted else None)
        tex.append(f"{label} & {s['coverage']:.2f} & {s['flip']}/64 & {s['median_eta']:.3f} & "
                   f"{s['rmse']:.3f} & {s['readout_us']:.1f} "+r"\\")
    (BASE/'bias_rows.tex').write_text('\n'.join(tex)+'\n')
    (BASE/'bias.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    for tag in ['groups','raw_ok','code_ok','within_grid','min','median','train_cost','test_cost','arms']:
        print(tag,out[tag])
if __name__=='__main__':main()
