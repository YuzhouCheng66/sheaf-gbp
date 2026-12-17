"""Device replication, and paired counterfactual tests. No new labels used."""
from pathlib import Path
import numpy as np
from cover import layout, relative, decode
from panel import order, chosen
from report import writer
import shutil
def main():
    rows=[];mix=[]
    for ds in ('scifact','nfcorpus','hot'):
        if ds!='hot':
            t=np.load(f'results/{ds}-lex-ns.npy')/1e6
            print(ds,'lexical ms mean median',t.mean(),np.median(t))
        for model in ('mini','bge'):
            tag=f'{ds}-{model}';p=Path(f'results/{tag}-gpu.npz')
            if not p.exists():shutil.copyfile(f'private/gpu/{tag}-0.npz',p)
            host,device=np.load(f'results/{tag}.npz'),np.load(p)
            assert np.array_equal(host['lengths'],device['lengths'])
            x,y=host['code'],device['code']; N,K=x.shape
            print(tag, 'max raw abs',np.abs(host['scores']-device['scores']).max(),'integer changes',np.count_nonzero(x!=y),'queries',np.any(x!=y,axis=1).sum())
            for j,(a,b) in enumerate(zip(x,y)):
                mix.append(dict(test=tag,item=j,drift=np.abs(host['scores'][j]-device['scores'][j]).max(),errors=int((a!=b).sum()),keep=int(chosen(order(a),K)==chosen(order(b),K))))
            for t in ([1,2] if K==25 else [1]):
                S=layout(K,t)
                counters={name:np.zeros(5) for name in ['gbp','huber','trim','matched','audit','anchor','static']}
                for j,a in enumerate(x):
                    u=next(int(k) for k in order(a)[::-1] if k);b=a.copy();b[u]=int(a.max())+1024
                    assert u not in order(a)[:(2 if K==10 else 10)] and u in order(b)[:2]
                    for name,stat in counters.items():
                        prefixes=[];sol=[]
                        for world in (a,b):
                            history=[]
                            def oracle(Q):
                                if history:
                                    history.append(Q)
                                    return [relative(world[s]) for s in Q]
                                history.append(Q)
                                # Same initial report for the two worlds on shared low-multiplicity covers.
                                incident=[k for k,s in enumerate(Q) if u in s]
                                hi=set(incident[:t] if len(incident)<=2*t else (incident[:t] if world is a else incident[t:]))
                                reports=np.asarray([relative((b if k in hi else a)[s]) for k,s in enumerate(Q)])
                                assert sum(np.any(z!=relative(world[s])) for s,z in zip(Q,reports))<=t
                                prefixes.append(reports)
                                return reports
                            z=decode(name,K,t,oracle)
                            stat += [np.ptp(z-world)<1.e-6,order(z)[0]==order(world)[0],chosen(order(z),K)==chosen(order(world),K),sum(map(len,history)),sum(map(len,(s for Q in history for s in Q)))]
                            sol.append(z)
                        if name!='static':assert np.array_equal(*prefixes)
                        if name in ('gbp','huber','trim'):assert np.array_equal(*sol)
                for name,stat in counters.items():
                    exact,win,task,calls,items=stat/(2*N)
                    if name in ('gbp','huber','trim'):assert max(exact,win,task)<=.5
                    else:assert min(exact,win,task)==1.
                    rows.append(dict(test=tag,t=t,n=2*N,policy=name,exact=exact,winner=win,task=task,calls=calls,slots=items))
    writer('results/twins.csv',rows);writer('results/drift.csv',mix)
if __name__=='__main__':main()
