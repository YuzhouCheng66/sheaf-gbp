"""Report all delay policies and paired contrasts. No signal data required."""
from pathlib import Path
import csv
import sys
import json
import numpy as np
from collections import defaultdict

def emit(path,columns,rows):
    with path.open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)

def report(d):
    data=defaultdict(dict)
    metrics="calls slots pairs bytes waves ms osc rmse within2 model".split()
    with (d/"trials.csv").open() as f:
        for r in csv.DictReader(f):
            source=int(r["source"])
            task=("probe" if r["speaker"]=="synthetic" else "speech",r["environment"],int(r["fault"]),r["method"])
            assert source not in data[task]
            data[task][source]=[float(r[k] or "nan") for k in metrics]
    designs=sorted({k[:3] for k in data})
    methods=sorted({k[3] for k in data})
    assert len(designs)==18 and len(methods)==15
    allrows=[]
    diffs=[]
    gen=np.random.default_rng(9308)
    for case in designs:
        ordered=sorted(data[case+("adaptive",)])
        n=len(ordered)
        assert n in (2,300)
        arr={name:np.array([data[case+(name,)][i] for i in ordered]) for name in methods}
        ref=arr["adaptive"]
        weights=gen.multinomial(n,np.full(n,1/n),3000)/n
        for name in methods:
            M=arr[name]
            assert M.shape==(n,len(metrics))
            assert np.isfinite(M[:,:-1]).all()
            assert (M[:,3]==2*M[:,2]).all()
            allrows.append([*case,name,n,*M.mean(axis=0)[:-1],
                            ref[:,-1].mean() if name=="adaptive" else "",
                            *np.percentile(M[:,5],[50,95]),np.percentile(M[:,6],95)])
            if name=="adaptive":
                continue
            for i in (3,5,6,8):
                diff=ref[:,i]-M[:,i]
                boot=weights@diff
                diffs.append([*case,name,metrics[i],n,diff.mean(),*np.percentile(boot,[2.5,97.5])])
    emit(d/"summary.csv",["kind","environment","fault","method","n",*metrics,"ms50","ms95","osc95"],allrows)
    emit(d/"paired.csv",["kind","environment","fault","baseline","metric","n","adaptive_minus_baseline","lo","hi"],diffs)
    print("summary and paired computed",len(allrows),len(diffs))
    for r in allrows:
        if r[0]=="speech" and r[1]=="fractional" and r[2] in (0,12):
            print("%2d %-12s osc %.3f  within2 %.3f  ms %.2f  bytes %.1f"%(r[2],r[3],r[11],r[13],r[10],r[8]))

if __name__=="__main__":
    report(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"data")
