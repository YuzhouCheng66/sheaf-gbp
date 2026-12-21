"""Pilot-only feedback and precision search. Does not access validation draws."""
from control import Policy, Panel,rollout,ROOT
from dataclasses import asdict
from itertools import product
import sys, json, time

PANELS=[Panel('train'),Panel('train_hard',noise=.0016,ratio=4.,force_noise=.04,
                             force_bias=.015,gain=.04)]
SEEDS=(1600357,1600379)
BATCH=96
MODES=['couple','local_team','tree','raw','diag','local','directed','full','densewire']

def candidates(mode):
    for kp,ts,p,e in product([16.,32.,56.,80.,104.],[1.2,1.6,2.],
                             [.0015,.004,.012],
                             [.25,1.,4.] if mode in ('raw','diag') else [1.]):
        bits=8 if mode in ('couple','directed') else (4 if mode=='densewire' else 32)
        yield Policy(mode,kp=kp,tau_scale=ts,prior=p,edge=e,bits=bits)

def evaluate(spec):
    results=[]
    for panel,seed in zip(PANELS,SEEDS):
        r=rollout(panel,spec,seed,BATCH)
        results.append(dict(success=int(r[:,2].sum()),unsafe=int(r[:,1].sum()),
                            energy_rate=float((r[:,3]/r[:,0]).mean()),
                            pose_mse=float((r[:,5]/r[:,0]).mean())))
    return dict(spec=asdict(spec),results=results)

def score(row):
    return (sum(x['success'] for x in row['results']),
            -sum(x['pose_mse'] for x in row['results']),
            -sum(x['energy_rate'] for x in row['results']))

def main():
    shard=int(sys.argv[1])
    folder=ROOT/'pilot'
    folder.mkdir(exist_ok=True)
    for mode in MODES:
        path=folder/f'{mode}_{shard}.json'
        if path.exists(): continue
        start=time.perf_counter()
        rows=[evaluate(spec) for spec in list(candidates(mode))[shard::3]]
        path.write_text(json.dumps(rows,indent=1)+'\n')
        print(mode,shard,round(time.perf_counter()-start,1),max(rows,key=score),flush=True)

def load():
    folder=ROOT/'pilot'
    result={}
    for mode in MODES:
        rows=sum((json.loads((folder/f'{mode}_{k}.json').read_text()) for k in range(3)),[])
        assert len(rows)==len(list(candidates(mode)))
        result[mode]=max(rows,key=score)
    return result

if __name__=='__main__':
    main()
