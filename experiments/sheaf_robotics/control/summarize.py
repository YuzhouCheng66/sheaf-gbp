"""Independent summary of fixed paired transport episodes and packet traffic."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'frozen.json').read_text())
PANELS=[p['name'] for p in PLAN['panels']]

def data(panel):
    byseed=[]
    for k in range(len(PLAN['seeds'])):
        with np.load(ROOT/'results'/f'{panel}_{k}.npz') as z:
            byseed.append(dict(z.items()))
    return {name:np.vstack([s[name] for s in byseed]) for name in PLAN['policies']}

def stats(y):
    success=y[:,2].astype(bool)
    failed=y[:,1].astype(bool)
    assert np.all((y[:,0]>=1)&(y[:,0]<=122)) and not np.any(success&failed)
    def when_success(v):
        return float(v[success].mean()) if success.any() else None
    return dict(n=len(y),successes=int(sum(success)),success_rate=float(success.mean()),
        unsafe=int(failed.sum()),timeout=int(sum(~success&~failed)),
        seconds_per_attempt=float(.08*y[:,0].mean()),seconds_per_success=when_success(y[:,0]*.08),
        mean_trial_bits=float(y[:,6].mean()),bits_per_success=when_success(y[:,6]),
        mean_bits_per_tick=float((y[:,6]/y[:,0]).mean()),
        mean_packets_per_tick=float((y[:,7]/y[:,0]).mean()),
        squared_force_time_per_success=when_success(y[:,3]),
        mean_saturation_fraction=float(np.mean(y[:,4]/y[:,0])),
        mean_pose_mse=float(np.mean(y[:,5]/y[:,0])))

def paired(diffs):
    # Stratified fixed-panel mean and independent within-panel replicates.
    p=len(diffs)
    d=np.hstack(diffs)
    wins=int(np.sum(d>0)); losses=int(np.sum(d<0))
    m=wins+losses
    exact=min(1.,(2*sum(math.comb(m,k) for k in range(1+min(wins,losses))))/(1<<m))
    delta=float(np.mean([v.mean() for v in diffs]))
    se=float(np.sqrt(sum(v.var(ddof=1)/len(v) for v in diffs))/p)
    return dict(delta=delta,se=se,wins=wins,losses=losses,
                interval=[delta-1.96*se,delta+1.96*se] if m else None,
                mcnemar_exact=exact)

def main():
    items={p:data(p) for p in PANELS}
    methods=list(PLAN['policies'])
    rows={p:{k:stats(y) for k,y in group.items()} for p,group in items.items()}
    flat={k:np.vstack([v[k] for v in items.values()]) for k in methods}
    rows['pooled']={k:stats(y) for k,y in flat.items()}
    for p,vals in items.items():
        assert np.array_equal(vals['couple'][:,:3],vals['matched'][:,:3])
        assert np.all(vals['couple'][:,6]/vals['couple'][:,0]==8*next(
            x['n'] for x in PLAN['panels'] if x['name']==p))
    comparisons=[('couple',k) for k in methods if k!='couple']
    comparisons.extend([('couple4','dense4'),('couple4rise','dense4rise'),
                        ('directed','axis'),('directed','sensor')])
    effects={}
    for first,second in comparisons:
        xs={name:vals[first][:,2]-vals[second][:,2] for name,vals in items.items()}
        effects[first+'__'+second]={key:paired([value]) for key,value in xs.items()}
        effects[first+'__'+second]['pooled']=paired(list(xs.values()))
    primary=['couple__'+k for k in ['raw','diag','tree','local_team']]
    ordered=sorted(primary,key=lambda k:effects[k]['pooled']['mcnemar_exact'])
    prev=0.
    for index,key in enumerate(ordered):
        pvalue=effects[key]['pooled']['mcnemar_exact']
        prev=max(prev,min(1.,(len(primary)-index)*pvalue))
        effects[key]['pooled']['holm_pvalue']=prev
    (ROOT/'summary.json').write_text(json.dumps(dict(stats=rows,paired=effects),indent=2)+'\n')
    print("arm",*PANELS,"pooled % | unsafe | timeout | paired gain pp | 95% normal CI")
    for k in methods:
        s=rows['pooled'][k]
        q=effects.get('couple__'+k,{}).get('pooled',{})
        print(k,*(f"{100*rows[p][k]['success_rate']:.1f}" for p in rows),
              s['unsafe'],s['timeout'],round(q.get('delta',0)*100,2),
              [round(x*100,2) for x in q['interval']] if q.get('interval') else '-')
if __name__=='__main__':main()
