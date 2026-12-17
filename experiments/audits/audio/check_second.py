"""Lag-level audit of second.py. Does not import the estimators or alter their data.

From the project root, run
python3 -B audio/check_second.py --out audio/second_checks
for CSV tables in a separate directory. Omit --out for a read-only run.
"""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var]="1"
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import numpy as np

ROOT=Path(__file__).resolve().parent
ROW=tuple(tuple(5*r+c for c in range(5)) for r in range(5))
COL=tuple(zip(*ROW))
GRID=ROW+COL
THREE=GRID+tuple(tuple(5*r+(j+r)%5 for r in range(5)) for j in range(5))
REF=tuple((0,)+tuple(range(i,i+4)) for i in range(1,25,4))
FAMILIES=("integer","fractional","stress")
FAULTS=("0","3","12","joint")
NEW=("target","trigger2","midpoint","untargeted","extra_gbp")
NAMES=("gbp","trim","three_gbp","three_trim","adaptive","den1","den4","reference","anchor_pair")+NEW
CNT=Counter()
TOL=1e-7

def eq(a,b,tol=TOL):
    assert np.max(np.abs(np.subtract(a,b)))<tol, (a,b)

def equiv(a,b):
    eq(a-a[0],b-b[0])

@lru_cache(None)
def plan(layout):
    # x_0=0, one unconstrained additive offset per packet.
    D=np.zeros((sum(map(len,layout)),24+len(layout)))
    start=0
    for a,L in enumerate(layout):
        for i in L:
            D[start,24+a]=1
            if i:
                D[start,i-1]=1
            start+=1
    W,_,rank,_=np.linalg.lstsq(D,np.eye(len(D)),rcond=None)
    assert rank==D.shape[1]
    return D,W

def fit(layout,y):
    D,W=plan(layout)
    sol=W@y
    r=y-D@sol
    return np.r_[0.,sol[:24]],r@r

def trim(layout,Y):
    estimates=[]
    for d in range(len(layout)):
        x,cost=fit(layout[:d]+layout[d+1:],np.delete(Y,d,axis=0).ravel())
        estimates.append((np.round(cost,9),d,x))
    return min(estimates,key=lambda t:t[:2])[2]

def edges():
    A=np.zeros((40,25))
    for a,L in enumerate(GRID):
        for j,i in enumerate(L[1:]):
            A[4*a+j,i]=1
            A[4*a+j,L[0]]=-1
    # Grounded inverse is the independent projection. A finite-precision
    # tie witness is needed to preserve the measured hard-threshold path.
    return A,np.linalg.pinv(A[:,1:]),np.linalg.solve(A.T@A+np.ones((25,25))/25,A.T)

EDGE,GROUND,BINARY=edges()

def den(Y,k):
    lag=Y[:,1:].flatten().astype(float)
    sparse=np.zeros(40)
    for _ in range(100):
        obs=lag-sparse
        level=np.r_[0.,GROUND@obs]
        witness=BINARY@obs
        equiv(level,witness)
        err=lag-EDGE@level
        fp=lag-EDGE@witness
        chosen=np.argpartition(abs(fp),-k)[-k:]
        # Confirm this actually minimizes the sparse subproblem, including ties.
        assert min(abs(err[chosen]))+1e-9>=max(abs(np.delete(err,chosen)))
        alt=np.zeros(40)
        alt[chosen]=fp[chosen]
        if max(abs(alt-sparse))<1e-7:
            break
        sparse=alt
    return level

def make(C,D,i,quantile,h,joint):
    L=np.asarray(C)
    Y=D[L,L[:,:1]].copy()
    intersects=[j for j,T in enumerate(C) if i in T]
    a=intersects[int(len(intersects)*quantile)]
    b=C[a].index(i)
    # Work entirely with relative measurements from the first vertex.
    shift={i:h}
    if joint:
        shift[C[a][(b+1)%5]]=-h
    Y[a]+=[shift.get(k,0)-shift.get(C[a][0],0) for k in C[a]]
    assert (Y[:,0]==0).all() and Y.dtype==np.int64
    return Y,a

def adaptive(Y,D):
    groups=[dict(zip(GRID[a],Y[a])) for a in range(10)]
    def align(first):
        A,B=groups[first:first+5],groups[5-first:10-first]
        state=np.zeros(25)
        for G in A:
            offsets=[]
            for H in B:
                u,=set(A[0])&set(H)
                v,=set(G)&set(H)
                offsets.append(A[0][u]+H[v]-H[u]-G[v])
            off=median(offsets)
            for i in G:
                state[i]=off+G[i]
        gaps=[np.ptp([G[i]-state[i] for i in G]) for G in groups]
        return sorted(gaps)[-2],state,gaps
    _,x,gaps=min([align(0),align(5)],key=lambda a:a[0])
    if max(gaps)<=6:
        return x,False
    L=groups[gaps.index(max(gaps))]
    residual={i:L[i]-x[i] for i in L}
    marked=[min(residual,key=residual.get),max(residual,key=residual.get)]
    C=[j for j in range(25) if j not in marked][:2]+marked
    groups.append({i:int(D[i,C[0]]) for i in C})
    result=x.copy()
    for i in marked:
        values=[median((G[i]-G[j])-(x[i]-x[j]) for j in G if j!=i)
                for G in groups if i in G]
        assert len(values)==3
        result[i]+=median(values)
    return result,True

def fp_witness():
    # The only downstream use is numerical distances at exact ties.
    M=np.eye(25)[np.asarray(GRID)]
    B=(M-M.mean(axis=1,keepdims=True)).reshape(50,25)
    return np.linalg.solve(B.T@B+np.ones((25,25))/25,B.T)

SCREEN=fp_witness()

def exact_numerator(A,B):
    # 50 times the centered Gaussian fit for integer arguments.
    Z=A-B
    return (25*(A+B)-5*Z.sum(1)[:,None]+5*Z.sum(0)-A.sum()-B.sum()).ravel()

def locate(Y):
    A,B=Y[:5],Y[5:].T
    Z=A-B
    S=(25*Z-5*Z.sum(1)[:,None]-5*Z.sum(0)+Z.sum()).ravel()
    M=max(abs(S))
    canonical=int(np.argmax(abs(S)))
    # Compute the rounded order of the two means used during measurement.
    fp=Z.astype(float)
    fp-=fp.mean(0)
    fp-=fp.mean(1)[:,None]
    eq(25*fp.ravel(),S)
    actual=int(np.argmax(abs(fp)))
    assert abs(S[actual])==M
    h=fp.ravel()[actual]/.64
    eq(16*h,S[actual])
    assert (abs(h)<1e-7)==(M==0)
    assert (abs(h)<2-1e-7)==(M<32)
    return S,actual,canonical,h,int(np.count_nonzero(abs(S)==M)) if M else 0

def models(Y,u,s):
    # Amend each entire hypothesis separately. The offset at a reference
    # channel is allowed to change. A/B retain all 50 report entries.
    r,c=divmod(u,5)
    left,right=Y.copy()*16,Y.copy()*16
    left[r,c]-=s
    right[5+c,r]+=s
    x,_=fit(GRID,left.ravel()/16)
    y,_=fit(GRID,right.ravel()/16)
    a=exact_numerator(left[:5],left[5:].T)
    b=exact_numerator(right[:5],right[5:].T)
    equiv(a/800,x)
    equiv(b/800,y)
    expected=x.copy()
    expected[u]+=s/16
    equiv(y,expected)
    return x,y,a,b

def follow(Y,D,base,stable=False):
    S,u,v,h,num=locate(Y)
    if stable:
        u=v
        h=S[u]/16
    active=bool(S[u])
    x,y,ix,iy=models(Y,u,S[u])
    counts={"ties":int(num>1),"loc_flip":int(u!=v),"active":int(active),
            "trigger":int(abs(S[u])>=32),"u":u,"h16":int(S[u])}
    output={}
    witness=SCREEN@Y.astype(float).ravel()-h*SCREEN[:,u]
    equiv(witness,x)
    for method in NEW:
        if not active or (method=="trigger2" and abs(S[u])<32):
            output[method]=(base,False)
            continue
        if method=="midpoint":
            output[method]=((x+y)/2,False)
            continue
        i=0 if method=="untargeted" else u
        r,c=divmod(i,5)
        j=5*((r+1)%5)+(c+1)%5
        lag=int(D[j,i])
        if method=="extra_gbp":
            z,_=fit(GRID+((i,j),),np.r_[Y.ravel(),0,lag])
            output[method]=(z,True)
            continue
        da=abs(800*lag-(ix[j]-ix[i]))
        db=abs(800*lag-(iy[j]-iy[i]))
        # Independent exact arbitration except for reproducing a measured
        # floating-point tiebreak. Report a stable rational rerun separately.
        a=lag-(witness[j]-witness[i])
        b=a-h*(int(j==u)-int(i==u))
        eq([800*abs(a),800*abs(b)],[da,db])
        choose_b=(db<da)
        if da==db:
            counts[method+"_tie"]=1
            if not stable and abs(b)<abs(a):
                choose_b=True
                counts[method+"_flip"]=1
        else:
            assert choose_b==(abs(b)<abs(a))
        counts[method+"_B"]=int(choose_b)
        if method=="untargeted":
            counts["uninformative"]=int(u!=i and u!=j)
        output[method]=(y if choose_b else x,True)
    return output,counts

def ideal():
    values=np.array([(7*i)%13-6 for i in range(25)])
    D=values[:,None]-values[None,:]
    cases=0
    for i in range(25):
        for side in (.25,.75):
            for h in list(range(-12,0))+list(range(1,13)):
                Y,bad=make(GRID,D,i,side,h,False)
                plain,_=fit(GRID,Y.ravel())
                eq(np.ptp(plain-values),abs(h)*.6)
                result,c=follow(Y,D,plain)
                assert c["u"]==i and c["h16"]==16*(h if bad<5 else -h)
                equiv(result["target"][0],values)
                eq(np.ptp(result["midpoint"][0]-values),abs(h)/2)
                eq(np.ptp(result["trigger2"][0]-values),.6 if abs(h)==1 else 0.)
                cases+=1
    print("Analytic isolated spike checks",cases,flush=True)

def audit(d,output):
    archive=np.load(d/"audit.npz",allow_pickle=False)
    truth,lags,targets,quantiles,signs=[archive[k] for k in ("truth","lag","target","uq","sign")]
    assert truth.shape==(900,25) and lags.shape==(900,300)
    assert sorted(set(signs))==[-1,1] and np.max(abs(lags))<=24
    assert (0<=quantiles).all() and (quantiles<1).all()
    assert (0<=targets).all() and (targets<25).all()
    manifest=d/"manifest.json"
    names={}
    if manifest.exists():
        entries=json.loads(manifest.read_text())
        assert len(entries)==300 and entries==sorted(entries)
        names=dict(enumerate(n for n,_ in entries))
        head=ROOT/"test.sha256"
        if head.exists():
            earlier={line.split()[0] for line in head.read_text().splitlines()}
            collision=[name for name,h in entries if h in earlier]
            print("Older clip hash matches",collision)
    worlds=defaultdict(dict)
    sequence=defaultdict(list)
    with (d/"perclip.csv").open() as f:
        for row in csv.DictReader(f):
            j=int(row["i"])
            key=(j,row["env"],row["fault"])
            method=row["policy"]
            assert key[1] in FAMILIES and key[2] in FAULTS and method in NAMES
            assert names.setdefault(j,row["clip"])==row["clip"]
            assert method not in worlds[key]
            assert np.isfinite(float(row["ms"])) and float(row["ms"])>0
            worlds[key][method]=row
            sequence[key].append(method)
    assert len(worlds)==3600 and all(len(x)==14 for x in worlds.values())
    assert list(sorted(names))==list(range(300)) and sorted(names.values())==[names[j] for j in range(300)]
    assert len(set(names.values()))==300
    speakers={name.split("_")[1] for name in names.values()}
    assert len(speakers)==6
    assert set(names.values())=={f"{n}_{speaker}_{j}.wav" for n in range(10) for speaker in speakers for j in range(5,10)}
    details=[]
    totals=defaultdict(Counter)
    canonical=defaultdict(Counter)
    for j in range(300):
        rng=np.random.default_rng([731401,j])
        for en,environment in enumerate(FAMILIES):
            ptr=3*j+en
            ground=truth[ptr]
            D=np.zeros((25,25),dtype=np.int64)
            D[np.tril_indices(25,-1)]=0
            D[np.triu_indices(25,1)]=-lags[ptr].astype(np.int64)
            D=D-D.T
            i=int(targets[ptr])
            z=quantiles[ptr]
            assert all(vec[ptr]==vec[3*j] for vec in (targets,quantiles,signs))
            eq(ground,np.rint(truth[3*j+1]) if en==0 else truth[3*j+1])
            for fault in FAULTS:
                key=(j,environment,fault)
                assert sequence[key]==list(rng.permutation(NAMES))
                w=worlds[key]
                joint=fault=="joint"
                shift=int(signs[ptr])*(12 if joint else int(fault))
                def check(method,x,n,s,r):
                    row=w[method]
                    assert tuple(int(row[k]) for k in ("calls","slots","bytes","waves"))==(n,s,2*(s-n),r),(key,method)
                    size=float(np.ptp(x-ground))
                    assert abs(size-float(row["osc"]))<TOL,(key,method,size,row["osc"])
                    assert int(size<=2+TOL)==int(row["pass"])
                    CNT[method]+=1
                Y,a=make(GRID,D,i,z,shift,joint)
                full,_=make(THREE,D,i,z,shift,joint)
                R,_=make(REF,D,i,z,shift,joint)
                twice,_=make(REF+REF,D,i,z,shift,joint)
                assert int((twice[:6]!=twice[6:]).any())==int(shift!=0)
                check("reference",np.r_[0,R[:,1:].ravel()],6,30,1)
                check("anchor_pair",D[:,0],12+int(bool(shift)),60+2*int(bool(shift)),1+int(bool(shift)))
                base,_=fit(GRID,Y.ravel())
                equiv(base,exact_numerator(Y[:5],Y[5:].T)/50)
                check("gbp",base,10,50,1)
                check("three_gbp",fit(THREE,full.ravel())[0],15,75,1)
                check("trim",trim(GRID,Y),10,50,1)
                check("three_trim",trim(THREE,full),15,75,1)
                for k in (1,4):
                    check("den"+str(k),den(Y,k),10,50,1)
                repaired,used=adaptive(Y,D)
                check("adaptive",repaired,10+used,50+4*used,1+used)
                actual,c=follow(Y,D,base)
                stable,s=follow(Y,D,base,True)
                if not joint and shift:
                    c["localized"]=int(c["u"]==i)
                    c["exact_signed"]=int(c["u"]==i and c["h16"]==16*(shift if a<5 else -shift))
                c["target_success"]=int(w["target"]["pass"])
                details.append({"i":j,"env":environment,"fault":fault,
                                "source_channel":i,"bad_line":a if shift else -1,
                                "signed_shift":shift,**c,"stable_u":s["u"],"stable_h16":s["h16"]})
                totals[key[1:]].update({f:v for f,v in c.items() if f not in ("u","h16")})
                for method in NEW:
                    x,b=actual[method]
                    xs,bs=stable[method]
                    assert b==bs
                    check(method,x,10+b,50+2*b,1+b)
                    count=canonical[(environment,fault,method)]
                    size=float(np.ptp(x-ground))
                    size2=float(np.ptp(xs-ground))
                    count.update({"n":1,"score_changed":int(np.ptp(xs-x)>TOL),
                                  "decision_changed":int((size<=2+TOL)!=(size2<=2+TOL)),
                                  "measured_success":int(size<=2+TOL),"stable_success":int(size2<=2+TOL),
                                  "measured_mean_osc":size/300,"stable_mean_osc":size2/300})
        if j%50==49:
            print("Checked",j+1,"clips",flush=True)
    assert dict(CNT)=={k:3600 for k in NAMES}
    print("PASS",sum(CNT.values()),"error/cost rows. Time/order sanity only. No waveform regeneration.")
    stable_rows=[]
    for k in sorted(canonical):
        s=canonical[k]
        stable_rows.append(dict(zip(["env","fault","policy"],k),**s))
        if k[2]=="target":
            print(k[:2],"ties",totals[k[:2]]["ties"],"location changes",totals[k[:2]]["loc_flip"],
                  "A/B ties",totals[k[:2]]["target_tie"],"float B at tie",totals[k[:2]]["target_flip"],dict(s))
    if output:
        assert output.resolve()!=d.resolve()
        output.mkdir(parents=True,exist_ok=True)
        def save(n,records):
            cols=list(dict.fromkeys(k for row in records for k in row))
            with (output/n).open("w",newline="") as f:
                w=csv.DictWriter(f,cols,restval=0)
                w.writeheader()
                w.writerows(records)
        save("selector.csv",details)
        save("stable.csv",stable_rows)
        save("counts.csv",[dict(env=k[0],fault=k[1],**v) for k,v in sorted(totals.items())])
        files=[d/"perclip.csv",d/"audit.npz",Path(__file__)]
        if manifest.exists():
            files.append(manifest)
        (output/"inputs.sha256").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in files))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"follow")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    ideal()
    audit(args.data,args.out)
