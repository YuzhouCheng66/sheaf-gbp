"""Measure actual forecast packets under two MPI rank layouts."""
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns
from math import gamma,sqrt,pi
import json
import numpy as np
from scipy.special import ndtr
from mpi4py import MPI

from forecast_wire import F,pipeline
from forecast_model import prepare,NAMES,REG
from energy import energy,validate

WORLD=MPI.COMM_WORLD
ROOT=WORLD.rank==0


def scores(y,m,C):
    d=y.shape[1]
    a=energy(y,m,C,32)
    b=energy(y,m,C,64)
    e=np.eye(d)
    dirs=np.stack(list(e)+[(e[i]+e[j])/sqrt(2) for i,j in combinations(range(d),2)])
    dirs=np.repeat(dirs,2,axis=0)
    thresholds=np.tile([-.5,.5],len(dirs)//2)
    sd=np.sqrt(np.einsum('ri,nij,rj->nr',dirs,C,dirs))
    prob=ndtr((m@dirs.T-thresholds)/sd)
    events=(y@dirs.T>thresholds)
    delta=y-m
    nll=.5*(np.linalg.slogdet(C)[1]+d*np.log(2*pi)+np.einsum('ni,ni->n',delta,
                   np.linalg.solve(C,delta[...,None])[...,0]))
    return [float(z) for z in (a.mean(),a.mean()*gamma(.5*d)/(2*sqrt(pi)*gamma(.5*(d+1))),
              nll.mean(),np.mean((events-prob)**2),np.mean(delta**2),np.max(abs(a-b)))]


def assess(Y,ref,measurements):
    values=[];worst=0.
    for v in range(7):
        g=int(v>=3)
        r=REG[g]
        posterior=ref[g]
        mu=posterior[int(v!=r[0])]
        cov=posterior[2]
        if measurements is not None:
            m,C=measurements[v]
            worst=max(worst,float(abs(mu-m).max()),float(abs(cov-C).max()))
            assert worst<1.e-7,(worst,v)
            mu=m;cov=C
        values.append(scores(Y[:,r],mu,cov))
    return dict(sites=values,mean=np.mean(values,axis=0).tolist(),max_error=worst)


def layouts():
    groups={}
    for rank,node in enumerate(WORLD.allgather(MPI.Get_processor_name())):
        groups.setdefault(node,[]).append(rank)
    small,big=sorted(groups.values(),key=len)
    assert (len(small),len(big))==(3,4)
    return {'separated':small+big,
            'mixed':[small[0],big[0],small[1],big[1],small[2],big[2],big[3]]}


def run(fold):
    models=oracle=local=Y=ridge=None
    if ROOT:
        local,models,oracle,ridge,Y,meta=prepare(fold)
        report=dict(fold=fold,n=len(Y),ridge=assess(Y,ridge,None),placements={})
    configs={name:WORLD.bcast(models[name] if ROOT else None,root=0) for name in NAMES}
    for placement,ranks in layouts().items():
        if fold and placement=='mixed':continue
        comm=WORLD.Split(0,ranks.index(WORLD.rank))
        own=WORLD.scatter([local[ranks.index(i)] for i in range(7)] if ROOT else None)
        n=len(own)
        bound=n//F
        blocks=np.ascontiguousarray(own[np.arange((bound+1)*F)%n]).reshape(-1,F,4)
        order=np.random.default_rng(819371+fold)
        times={name:[] for name in NAMES}
        traffic={}
        collected={name:[] for name in NAMES}
        for trial in range(-1,3 if not fold else 1):
            if trial<0 and fold:continue
            for j in range(3 if trial<0 else bound+int(trial==0)):
                for pos in order.permutation(len(NAMES)):
                    name=NAMES[pos]
                    comm.Barrier()
                    t=perf_counter_ns()
                    mu,V,log=pipeline(comm,configs[name],blocks[j],name)
                    elapsed=perf_counter_ns()-t
                    if trial>=0 and j<bound and not fold:
                        times[name].append(elapsed)
                    if trial==0:
                        if name not in traffic:traffic[name]=log
                        assert log==traffic[name]
                        if placement=='separated':collected[name].append((mu,V))
        comm.Free()
        if ROOT:rows={}
        for name in NAMES:
            arrays=None
            if placement=='separated':
                arrays=[np.concatenate(a)[:n] for a in zip(*collected[name])]
            allrows=WORLD.gather((traffic[name],times[name],arrays))
            if ROOT:
                a=[allrows[k] for k in ranks]
                packets={str(i)+'-'+str(j):count for logs,_,_ in a for (i,j),count in logs.items()}
                peak=max(packets.values(),default=0)
                total=sum(packets.values())
                longest=np.max(np.array([row[1] for row in a]),axis=0)
                result=dict(bytes=packets,peak=peak*8/F,total=total*8/F,ns=longest.tolist())
                if len(longest):
                    result['timing_ms']=(np.quantile(longest,[.5,.95])/1.e6).tolist()
                if placement=='separated':
                    expected,prior=oracle[name]
                    result.update(assess(Y,expected,[row[2] for row in a]))
                    assert abs(result['mean'][3]-prior)<1.e-7,(name,result['mean'][3],prior)
                rows[name]=result
                print(fold,placement,name,result.get('mean'),result.get('timing_ms'),flush=True)
        if ROOT:report['placements'][placement]=rows
        WORLD.Barrier()
    if ROOT:return report


if __name__=='__main__':
    try:
        assert WORLD.size==7
        if ROOT:
            validation=validate()
            print('quadrature validation passed',flush=True)
        runs=[run(fold) for fold in (0,1)]
        if ROOT:
            Path('forecast.json').write_text(json.dumps(dict(runs=runs,validation=validation),
                                                        allow_nan=False,indent=2)+'\n')
    except Exception:
        import traceback
        traceback.print_exc()
        WORLD.Abort(1)
