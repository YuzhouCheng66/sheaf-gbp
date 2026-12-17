"""Independent checks from the integer lag table, without the signal archive."""
from pathlib import Path
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
from statistics import median
from collections import defaultdict
import math
import csv
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
ROWS=[[5*r+c for c in range(5)] for r in range(5)]
COLS=[[5*r+c for r in range(5)] for c in range(5)]
COHORT=ROWS+COLS
PAIR=np.triu_indices(25,1)

def report(labels,D,victim=None,delta=0):
    return {i:float(D[i,labels[0]]+delta*int(i==victim)-delta*int(labels[0]==victim))
            for i in labels}

def readouts(i,u,d,D):
    pos=[a for a,L in enumerate(COHORT) if i in L]
    bad=pos[int(u*len(pos))]
    return [report(L,D,i,d if a==bad else 0) for a,L in enumerate(COHORT)]

def spread(vals):
    return max(vals)-min(vals)

def reconstruct(Y,offset):
    group=Y[offset:offset+5]
    cross=Y[5-offset:10-offset]
    z=np.zeros(25)
    root=group[0]
    for line in group:
        shifts=[]
        for P in cross:
            a,=set(root)&set(P)
            b,=set(line)&set(P)
            shifts.append(root[a]-root[0]+P[b]-P[a]-line[b])
        value=median(shifts)
        for i in line:
            z[i]=line[i]+value
    res=[{i:packet[i]-z[i] for i in packet} for packet in Y]
    spans=[spread(p.values()) for p in res]
    return sorted(spans)[-2],z,res[spans.index(max(spans))]

def explicit_gaussian(Y):
    # Raw measurement i in chart a has mean x_i + b_a, grounding x_0=0.
    M=np.zeros((sum(map(len,Y)),24+len(Y)))
    b=np.zeros(len(M))
    n=0
    for a,line in enumerate(Y):
        for i,val in line.items():
            if i:
                M[n,i-1]=1
            M[n,24+a]=1
            b[n]=val
            n+=1
    sol,_,rank,_=np.linalg.lstsq(M,b,rcond=None)
    assert rank==M.shape[1]
    return np.r_[0.,sol[:24]]

def check(out):
    env=json.loads((out/"environment.json").read_text())
    count=env["clips"]
    assert count==(4 if env["smoke"] else 600)
    hashes=(out/"test.sha256").read_bytes()
    assert len(hashes.splitlines())==300 and hashlib.sha256(hashes).hexdigest()==env["wave_manifest_sha256"]
    data=np.load(out/"replay.npz")
    truth,lag,targets,quantiles,signs=[data[k] for k in ("truth","lag","target","uq","sign")]
    assert lag.shape==(count*3,300) and truth.shape==(count*3,25)
    worlds=defaultdict(dict)
    with (out/"trials.csv").open() as f:
        for row in csv.DictReader(f):
            k=(int(row["source"]),row["environment"],int(row["fault"]))
            method=row["method"]
            assert method not in worlds[k]
            assert int(row["bytes"])==2*int(row["pairs"])
            assert float(row["ms"])>0
            if not method.startswith("central"):
                assert int(row["pairs"])+int(row["calls"])==int(row["slots"])
            assert int(float(row["osc"])<=2+1e-8)==int(row["within2"])
            worlds[k][method]=row
    assert len(worlds)==9*count and all(len(w)==15 for w in worlds.values())
    def metrics(x,row):
        delta=x-ground
        errors=np.array([delta[i]-delta[j] for i in range(25) for j in range(i)])
        assert abs(max(abs(errors))-float(row["osc"]))<1e-7
        assert abs(np.sqrt((errors**2).mean())-float(row["rmse"]))<1e-7
    inside=0
    for (index,condition,mag),w in worlds.items():
        d=3*index+["integer","fractional","stress"].index(condition)
        D=np.zeros((25,25))
        D[PAIR]=-lag[d]
        D-=D.T.copy()
        ground=truth[d]
        Y=readouts(int(targets[d]),quantiles[d],mag*int(signs[d]),D)
        metrics(explicit_gaussian(Y),w["gbp"])
        metrics(D[:,0],w["repeat"])
        score,x,r=min([reconstruct(Y,j) for j in (0,5)],key=lambda run:run[0])
        metrics(x,w["seed"])
        process=x.copy()
        extra=[]
        if spread(r.values())>6:
            mark=[min(r,key=r.get),max(r,key=r.get)]
            extra=[i for i in range(25) if i not in mark][:2]+mark
            Y.append(report(extra,D))
            for i in mark:
                votes=[median([(L[i]-x[i])-(L[j]-x[j]) for j in L if j!=i])
                       for L in Y if i in L]
                assert len(votes)==3
                process[i]+=median(votes)
        for name in ("adaptive","adapt_gbp","adapt_trim"):
            assert w[name]["query"]=="-".join(map(str,extra))
            assert int(w[name]["slots"])==50+len(extra)
        metrics(explicit_gaussian(Y),w["adapt_gbp"])
        metrics(process,w["adaptive"])
        costs=[spread([D[i,L[0]]-ground[i] for i in L]) for L in COHORT]
        if mag:
            options=[a for a,L in enumerate(COHORT) if targets[d] in L]
            costs.pop(options[int(quantiles[d]*2)])
        if extra:
            costs.append(spread([D[i,extra[0]]-ground[i] for i in extra]))
        good=bool(mag)+sum(v>1+1e-9 for v in costs)<=1
        assert good==bool(int(w["adaptive"]["model"]))
        if good:
            assert score<=6+1e-7 and spread(process-ground)<=23+1e-7
            inside+=1
    print("PASS",len(worlds),"source-condition-fault combinations,",inside,
          "inside sufficient assumption. Raw signal regeneration and elapsed times are separate.")

if __name__=="__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"data")
