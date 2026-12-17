"""Independent profile audit. Uses only recorded lags, scores and timings.

The audit shares the data-format helpers and the earlier baselines from
check_second.py. Neither estimator script is imported. The optional report
directory must be distinct from the input directory.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median
from check_second import (np, GRID,THREE,REF,ROOT,FAMILIES,TOL,eq,equiv,
                          fit,plan,trim,adaptive,follow)

ARMS="gbp huber seed_trim median cell profile random_pair mobile_gbp static_gbp static_trim anchor".split()
FAULTS=("0","3","12","joint","ramp")
OMIT=[GRID[:i]+GRID[i+1:] for i in range(10)]

def assemble(layout,D,idx,uq,sign,fault):
    C=np.asarray(layout)
    touched=[j for j,L in enumerate(layout) if idx in L]
    j=touched[int(uq*len(touched))]
    b=layout[j].index(idx)
    change=np.zeros(5,dtype=int)
    for a in range(5):
        p=(a-b)%5
        if fault=="ramp":
            change[a]=-8+4*p
        elif fault=="joint":
            change[a]=[12,-12,0,0,0][p]
        elif p==0:
            change[a]=int(fault)
    Y=D[C,C[:,0,None]].copy()
    Y[j]+=int(sign)*(change-change[0])
    assert np.all(Y[:,0]==0)
    return Y,j

def block_exact(Y,k):
    """Integer 2mn times each prediction before fixing the global origin."""
    row=Y[:5]
    col=Y[5:].T
    keep_r=np.arange(5)!=k
    keep_c=np.arange(5)!=k-5
    cut=np.ix_(keep_r,keep_c)
    a,b=row[cut],col[cut]
    d=a-b
    m,n=d.shape
    assert m*n==20
    r=d.sum(axis=1)
    c=d.sum(axis=0)
    centered=m*n*d-m*r[:,None]-n*c[None,:]+d.sum()
    cost=np.sum(centered**2)
    assert cost%20==0
    x=np.zeros((5,5),dtype=np.int64)
    x[cut]=m*n*(a+b)-m*r[:,None]+n*c[None,:]-(a+b).sum()
    if k<5:
        # No constraint from the deleted row. Extend the fitted column offsets.
        x[k]=2*(m*n*col[k]+n*c-a.sum())
    else:
        x[:,k-5]=2*(m*n*row[:,k-5]-m*r-b.sum())
    z=x.ravel()
    return z-z[0],int(cost//20)

def profiles(Y):
    scores=[]
    costs=[]
    for k,L in enumerate(OMIT):
        x40,c40=block_exact(Y,k)
        z,loss=fit(L,np.delete(Y,k,axis=0).flatten())
        eq(z,x40/40)
        eq(loss,c40/40)
        scores.append(x40)
        costs.append(c40)
    return np.stack(scores),np.array(costs,np.int64)

def choose(Z,J):
    i,j=sorted(range(10),key=lambda k:(J[k],k))[:2]
    d=Z[i]-Z[j]
    if np.max(d)==np.min(d):
        return (0,6),True,False
    return (int(np.argmin(d)),int(np.argmax(d))),False,bool(
        np.sum(d==np.min(d))>1 or np.sum(d==np.max(d))>1)

@lru_cache(maxsize=None)
def fit_inverse(L):
    D,_=plan(L)
    return np.linalg.inv(D.T@D)

def conditioning(L,pair,y):
    # Full augmented normal equations retaining free packet offsets and x_0=0.
    i,j=pair
    D,W=plan(L)
    basis=np.zeros(D.shape[1])
    if j:
        basis[j-1]=1
    if i:
        basis[i-1]=-1
    unit=fit_inverse(L)@basis
    v=float(basis@unit)
    x=W@y
    r=y-D@x
    return x,r@r,unit,v,basis

def refresh(L,pair,y,lag):
    x,loss,unit,v,basis=conditioning(L,pair,y)
    delta=lag-basis@x
    result=x+unit*delta/(2+v)
    true_cost=loss+delta**2/(2+v)
    # Test stationarity and the attained cost in the full fresh chart
    # model, without eliminating either of its two observed coordinates.
    D,_=plan(L)
    z=np.r_[0.,result[:24]]
    k,l=pair
    origin=(lag-z[k]-z[l])/2
    err0,err1=z[k]+origin,z[l]+origin-lag
    r=D@result-y
    eq(D.T@r+basis*err1,0.)
    eq(err0+err1,0.)
    eq(r@r+err0**2+err1**2,true_cost)
    return z,true_cost

def posterior(Y,Z,J,pair,D):
    lag=int(D[pair[1],pair[0]])
    candidates=[]
    for k,L in enumerate(OMIT):
        y=np.delete(Y,k,axis=0).flatten()
        z,c=refresh(L,pair,y,lag)
        # A coordinate-free independent check on the original optimum.
        assert c+1e-7>=J[k]/40
        candidates.append((float(np.round(c,9)),k,z,c))
    c,k,x,_=min(candidates,key=lambda t:t[:2])
    L=OMIT[k]
    fitted,l=fit(L+(pair,),np.r_[np.delete(Y,k,axis=0).flatten(),0,lag])
    eq(x,fitted)
    eq(c,l)
    ties=[other for cost,k,other,_ in candidates if cost==c]
    return x,k,len(ties),any(np.ptp(v-x)>TOL for v in ties)

def audit_profile(Y,D,full):
    # A compatible grid has a row-minus-column matrix of additive rank.
    Z=Y[:5]-Y[5:].T
    compatible=not np.any(Z-Z[:1]-Z[:,:1]+Z[0,0])
    discrepancy=max(np.ptp(y-full[list(L)]) for L,y in zip(GRID,Y))
    assert compatible==(discrepancy<1e-7)
    count={"compatible":int(compatible)}
    if compatible:
        return {"profile":(full,()),"random_pair":(full,()),"mobile_gbp":(full,())},count
    P,J=profiles(Y)
    pair,flat,extrema=choose(P,J)
    fixed=(0,6)
    count.update({"fallback":int(flat),"tied_extreme":int(extrema),
                  "pre_min_tie":int(np.sum(J==np.min(J))>1),
                  "pre_second_tie":int(np.sum(J==sorted(J)[1])>1),
                  "pre_exact":int(not min(J)),"pre_exact_two":int(np.count_nonzero(J==0)==2)})
    output={}
    for name,p in (("profile",pair),("random_pair",fixed)):
        z,k,ties,distinct=posterior(Y,P,J,p,D)
        output[name]=(z,p)
        count[name+"_tie"]=int(ties>1)
        count[name+"_nonunique"]=int(distinct)
        count[name+"_omitted"]=k
    lag=D[pair[1],pair[0]]
    z,s=refresh(GRID,pair,Y.ravel(),lag)
    direct,c=fit(GRID+(pair,),np.r_[Y.ravel(),0,lag])
    eq(z,direct)
    eq(s,c)
    output["mobile_gbp"]=(z,pair)
    return output,count

def huber(Y):
    D,_=plan(GRID)
    b=Y.flatten()
    w=np.ones(50)
    for _ in range(13):
        x=np.linalg.lstsq(D*w[:,None],b*w,rcond=None)[0]
        rms=np.sqrt(np.mean((D@x-b).reshape(10,5)**2,axis=1))
        w=np.repeat(1/np.sqrt(np.maximum(rms,1)),5)
    return np.r_[0.,x[:24]]

def old_median_probe(Y):
    # Independent derivation of the optional two nominees and two filler IDs.
    A=Y[:5]
    B=Y[5:].T
    diff=A-B
    a=A+np.median(diff[0]-diff,axis=1)[:,None]
    b=B+np.median(diff-diff[:,:1],axis=0)
    def residual(x):
        res=Y-x.ravel()[np.asarray(GRID)]
        widths=np.ptp(res,axis=1)
        idx=int(np.argmax(widths))
        return sorted(widths)[-2],idx,res[idx]
    _,k,res=min([residual(a),residual(b)],key=lambda z:z[0])
    if np.ptp(res)<=6:
        return ()
    suspects=(GRID[k][int(np.argmin(res))],GRID[k][int(np.argmax(res))])
    return tuple(i for i in range(25) if i not in suspects)[:2]+suspects

def test_exact():
    # All positions, every ternary local error pattern, including gauge-only edits.
    truth=(np.arange(25)*7)%11-5
    D=truth[:,None]-truth[None,:]
    C=np.array(GRID)
    clean=D[C,C[:,:1]]
    cases=Counter()
    for k in range(10):
        for error in product((-1,0,1),repeat=5):
            y=clean.copy()
            y[k]+=np.subtract(error,error[0])
            chosen,c=audit_profile(y,D,fit(GRID,y.ravel())[0])
            x,probe=chosen["profile"]
            equiv(x,truth)
            assert bool(probe)==(len(set(error))>1)
            if probe:
                assert c["pre_exact"] and not c["profile_nonunique"]
                cases["ambiguous"]+=c["pre_exact_two"]
                cases["repair"]+=1
            else:
                cases["gauge"]+=1
    print("Exact ternary profile checks",dict(cases),flush=True)

def audit(folder,out):
    with np.load(folder/"audit.npz",allow_pickle=False) as archive:
        truth,lag,target,uq,sgn=[archive[k] for k in ("truth","lag","target","uq","sign")]
    assert truth.shape==(900,25) and lag.shape==(900,300)
    assert np.max(abs(lag))<=24
    assert sorted(set(sgn))==[-1,1] and (uq>=0).all() and (uq<1).all()
    assert min(target)>=0 and max(target)<25
    rows=defaultdict(dict)
    names={}
    with (folder/"perclip.csv").open() as f:
        for row in csv.DictReader(f):
            i=int(row["i"])
            assert names.setdefault(i,row["clip"])==row["clip"]
            key=(i,row["env"],row["fault"])
            assert row["policy"] not in rows[key] and row["policy"] in ARMS
            assert np.isfinite(float(row["ms"])) and float(row["ms"])>0
            rows[key][row["policy"]]=row
    assert len(rows)==4500 and all(len(r)==len(ARMS) for r in rows.values())
    assert set(names)==set(range(300)) and list(map(names.get,range(300)))==sorted(names.values())
    speakers={name.split("_")[1] for name in names.values()}
    assert len(speakers)==6
    assert set(names.values())=={f"{n}_{s}_{r}.wav" for n in range(10) for s in speakers for r in range(10,15)}
    manifest=folder/"manifest.json"
    if manifest.exists():
        files=json.loads(manifest.read_text())
        assert list(files)==[names[j] for j in range(300)]
        assert all(len(h)==64 for h in files.values())
        seen=ROOT/"follow/manifest.json"
        first=ROOT/"test.sha256"
        if seen.exists() and first.exists():
            old={s.split()[0] for s in first.read_text().splitlines()}
            old.update(h for _,h in json.loads(seen.read_text()))
            print("Overlapping earlier hashes",[n for n,h in files.items() if h in old])
    totals=defaultdict(Counter)
    trials=[]
    audited=Counter()
    for i in range(300):
        rng=np.random.default_rng([64823,i])
        for index,env in enumerate(FAMILIES):
            ptr=3*i+index
            assert all(a[ptr]==a[3*i] for a in (target,uq,sgn))
            eq(truth[ptr],truth[3*i+1] if index else np.rint(truth[3*i+1]))
            D=np.zeros((25,25),dtype=np.int64)
            D[np.triu_indices(25,1)]=-lag[ptr].astype(np.int64)
            D=D-D.T
            ground=truth[ptr]
            for fault in FAULTS:
                key=(i,env,fault)
                trace=rows[key]
                assert list(trace)==list(rng.permutation(ARMS))
                def check(name,x,probe=(),layout=GRID):
                    row=trace[name]
                    pair="-".join(map(str,probe))
                    assert row["probe"]==pair,(key,name,pair,row["probe"])
                    calls=len(layout)+int(bool(probe))
                    slots=sum(map(len,layout))+len(probe)
                    fields=tuple(int(row[k]) for k in ("calls","slots","bytes","waves"))
                    assert fields==(calls,slots,2*(slots-calls),1+int(bool(probe))),(key,name)
                    err=float(np.ptp(x-ground))
                    assert abs(err-float(row["osc"]))<1e-7,(key,name,err,row["osc"])
                    assert int(err<2+1e-7)==int(row["pass"])
                    audited[name]+=1
                args=(D,int(target[ptr]),uq[ptr],sgn[ptr],fault)
                Y,bad=assemble(GRID,*args)
                S,_=assemble(THREE,*args)
                R,_=assemble(REF+REF,*args)
                base=fit(GRID,Y.ravel())[0]
                check("gbp",base)
                check("huber",huber(Y))
                check("seed_trim",trim(GRID,Y))
                check("static_gbp",fit(THREE,S.ravel())[0],(),THREE)
                check("static_trim",trim(THREE,S),(),THREE)
                mismatches=np.argwhere(R[:6]!=R[6:])
                pair=()
                if len(mismatches):
                    a,b=mismatches[0]
                    pair=(0,REF[a][b])
                check("anchor",D[:,0],pair,REF+REF)
                repaired,ask=adaptive(Y,D)
                rescue=old_median_probe(Y)
                assert ask==bool(rescue)
                check("median",repaired,rescue)
                results,c=follow(Y,D,base)
                u=c["u"]
                probe=(u,5*((u//5+1)%5)+(u%5+1)%5) if results["target"][1] else ()
                check("cell",results["target"][0],probe)
                choices,cnt=audit_profile(Y,D,base)
                for method,(x,pair) in choices.items():
                    check(method,x,pair)
                if fault!="0" and not cnt["compatible"]:
                    cnt["correct_omission"]=int(cnt["profile_omitted"]==bad)
                cnt["cell_fp_at_tie"]=c.get("target_flip",0)
                cnt["cell_loc_flip"]=int(c["loc_flip"] and c["active"])
                cnt["n"]=1
                totals[(env,fault)].update({k:v for k,v in cnt.items() if not k.endswith("_omitted")})
                trials.append(dict(i=i,env=env,fault=fault,bad_packet=bad if fault!="0" else -1,**cnt))
        if i%50==49:
            print("Profile clips checked",i+1,flush=True)
    assert dict(audited)=={name:4500 for name in ARMS}
    print("PASS",sum(audited.values()),"rows including exact probe IDs, costs, time sanity and order. No WAV or timing replay.")
    for k,v in sorted(totals.items()):
        print(k,dict(v))
    if out:
        assert folder.resolve()!=out.resolve()
        out.mkdir(exist_ok=True,parents=True)
        for name,entries in (("counts",[dict(env=k[0],fault=k[1],**v) for k,v in sorted(totals.items())]),
                             ("profiles",trials)):
            with (out/(name+".csv")).open("w",newline="") as f:
                w=csv.DictWriter(f,list(dict.fromkeys(k for r in entries for k in r)),restval=0)
                w.writeheader()
                w.writerows(entries)
        files=[folder/"perclip.csv",folder/"audit.npz",ROOT/"check_second.py",Path(__file__)]
        if manifest.exists():
            files.append(manifest)
        (out/"inputs.sha256").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in files))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"third")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    test_exact()
    audit(args.data,args.out)
