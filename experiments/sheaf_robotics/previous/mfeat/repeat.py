"""Post-hoc sensitivity of the view prediction experiment. Original results are read only."""
import sys
sys.dont_write_bytecode=True
import argparse
import json
from pathlib import Path
import numpy as np
import run

HERE = Path(__file__).resolve().parent
SEEDS = list(range(17801,17813))
SHIFT_SEEDS = list(range(17821,17826))

def parts(seed,excluded=-1):
    rng = np.random.default_rng(seed)
    train, val, seen, unseen = [], [], [], []
    for c in range(10):
        rows = c*200 + rng.permutation(200)
        if c//2 == excluded:
            unseen.extend(rows)
        else:
            train.extend(rows[:120])
            val.extend(rows[120:160])
            seen.extend(rows[160:])
    assert sorted(train+val+seen+unseen)==list(range(2000))
    return train,val,seen,unseen

def evaluate(raw,seed,excluded=-1):
    tr,va,se,un = parts(seed,excluded)
    n=len(tr); v_end=n+len(va); u_start=v_end+len(se)
    views={k:run.standardize(x,tr,va,se+un) for k,x in raw.items()}
    ranks=(2,4) if excluded<0 else (1,)
    methods=('edge','common','plus') if excluded<0 else ('edge','common')
    all_scores = {}
    for src,x in views.items():
        names,targets,p={},[],0
        for k,y in views.items():
            if k!=src:
                d=y.shape[1]
                names[k]=slice(p,p+d);p+=d
                targets.append(y/np.sqrt(d))
        y=np.column_stack(targets)
        d,v=np.linalg.eigh(x[:n].T@x[:n]/n)
        v=v[:,::-1];d=np.maximum(d[::-1],0.)
        cross=v.T@(x[:n].T@y[:n]/n)
        best, selected = {}, {}
        for lam in run.LAMBDAS:
            fits=run.fit_choices(names,lam,d,v,cross)
            for b in ranks:
                for key in methods:
                    m=fits[key,b]
                    loss=run.losses(x[n:v_end],y[n:v_end],names,m).mean()
                    if (key,b) not in best or loss<best[key,b]:
                        best[key,b]=loss
                        selected[key,b]=(m,lam)
        for (key,b),(m,lam) in selected.items():
            observed=dict(lam=lam,validation=float(best[key,b]))
            observed['seen']=float(run.losses(x[v_end:u_start],y[v_end:u_start],names,m).mean())
            if un:
                observed['unseen']=float(run.losses(x[u_start:],y[u_start:],names,m).mean())
            all_scores.setdefault(b,{}).setdefault(key,{})[src]=observed
    report={}
    for b in ranks:
        report[b]={}
        for label in (['seen','unseen'] if un else ['seen']):
            report[b][label]={}
            for key in methods:
                report[b][label][key]=float(np.mean([r[label] for r in all_scores[b][key].values()]))
            for key in methods[1:]:
                report[b][label][key+'_gap']=report[b][label][key]-report[b][label]['edge']
    return dict(seed=seed,excluded_pair=excluded,scores=report,source_fits=all_scores)

def summarize(rows,b,condition,key):
    values=[r['scores'][b][condition][key+'_gap'] for r in rows]
    return dict(min=min(values),max=max(values),mean=float(np.mean(values)),positive=sum(v>0 for v in values))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    raw=run.data(args.archive)
    check=evaluate(raw,17413)
    ref=json.loads((HERE/'scores.json').read_text())
    for b,d in check['scores'].items():
        for key in ['edge','common','plus']:
            np.testing.assert_allclose(d['seen'][key],ref['fold0'][str(b)][key],rtol=1e-11)
    rows=[]
    for seed in SEEDS:
        rows.append(evaluate(raw,seed))
        print(seed,flush=True)
    shifted=[evaluate(raw,seed,i) for i,seed in enumerate(SHIFT_SEEDS)]
    out=dict(note='Post-hoc overlapping splits. Same training count among seen classes. No independent-replicate intervals.',
        split_summary={b:{key:summarize(rows,b,'seen',key) for key in ['common','plus']} for b in (2,4)},
        matched_rank1={label:summarize(shifted,1,label,'common') for label in ['seen','unseen']},
        repeats=rows, matched_shift=shifted)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'repeat.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['split_summary'],out['matched_rank1'])

if __name__=='__main__':
    main()
