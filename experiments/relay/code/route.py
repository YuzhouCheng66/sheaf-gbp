"""Projection diagnostics, tolerance limits and paired expert replays. Run from the experiment root."""
import sys,csv,json,time
from pathlib import Path
import numpy as np
from scipy.stats import binom,beta
from features import pairs,U,V
P=Path('results')
clock=time.perf_counter_ns
def write(name,rows):
    with (P/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def reference(s):
    keys=[json.loads(x) for x in Path('private/'+s+'key.jsonl').read_text().splitlines()]
    gold=np.array([sorted(r['gold']) for r in keys])
    bridge=np.array([r['kind']=='bridge' for r in keys])
    assert {r['kind'] for r in keys}=={'bridge','comparison'}
    np.savez_compressed(P/(s+'-labels.npz'),gold=gold,bridge=bridge)
    if s!='dev':
        # The benchmark output itself stays with the original files.
        rows=list(csv.DictReader(open('private/paired-'+s+'.csv')))
        assert all(int(r['i'])==i for i,r in enumerate(rows)) and len(rows)==len(gold)
        hits=np.array([len(set(g)&{int(r['u']),int(r['v'])}) for r,g in zip(rows,gold)])
        assert int((hits==2).sum())==json.loads((P/('paired-'+s+'.json')).read_text())['panels']['panel']['exact']
        np.savez_compressed(P/(s+'-expert.npz'),hits=hits)
def stats(s):
    y=np.load(P/(s+'-labels.npz'))['gold']
    data={};ns={};extra=[];margins={};tilts={};costs=[]
    for name in ('doc','pair','cover','edge','full','linear'):
        z=np.load(P/(s+'-'+name+'.npz'))['z']
        assert z.shape==(len(y),10 if name=='doc' else 45) and np.isfinite(z).all()
        primary=name=='doc'
        timings=np.zeros(len(y),int)
        for row in csv.DictReader(open(P/(s+'-'+name+'.csv'))):
            if row['policy']==name:timings[int(row['i'])]=int(row['ns'])
        assert min(timings)>0
        ns[name]=timings
        if name=='full':full=z
        data[name]=z
    def project(z,T):
        w=z if T==0 else np.exp((z-z.max())/T)
        return np.bincount(U,w,10)+np.bincount(V,w,10)
    for name,T in [('gaussian',0),('tilt',1.),('cold',.1)]:
        result=[];ts=[]
        for i,z in enumerate(full):
            tic=clock()
            x=project(z,T);a,b=np.argsort(-x,kind='stable')[:2]
            u,v=sorted([int(a),int(b)])
            t=clock()-tic
            result.append(x);ts.append(t)
            if T:extra.append(dict(i=i,policy=name,u=u,v=v,ns=int(ns['full'][i]+t),tokens=0))
        data[name]=np.array(result)
        ns[name]=ns['full']+np.array(ts)
    write(s+'-tilt.csv',extra)
    res={}
    for name,z in data.items():
        idx=np.argsort(-z,axis=1,kind='stable')
        isnode=z.shape[1]==10
        out=np.sort(idx[:,:2],axis=1) if isnode else pairs[idx[:,0]]
        m=[];cost=[]
        for vec in z:
            t=clock()
            a=np.sort(vec)
            delta=a[-2]-a[-3] if isnode else a[-1]-a[-2]
            dt=clock()-t
            m.append(delta);cost.append(dt)
        m=np.array(m)
        res[name]=(m,(out==y).all(1),out,ns[name]+cost)
    for r in csv.DictReader(open(P/(s+'-full.csv'))):
        if r['policy'] in res:assert tuple(res[r['policy']][2][int(r['i'])])==(int(r['u']),int(r['v']))
    for name,T in [('tilt',1.),('cold',.1)]:
        ok=(res[name][2]==res['full'][2]).all(1)
        cert=res['full'][0]>T*np.log(8)
        assert (ok|~cert).all()
        tilts[name]=dict(certificate=int(cert.sum()),agreement=int(ok.sum()),n=len(y))
    # Verify explicit normal equations, gap decomposition and projection residuals.
    x=(data['gaussian']-full.sum(1,keepdims=True)/9)/8
    residual=full-x[:,U]-x[:,V]
    assert max(np.abs(project(h,0)).max() for h in residual)<1e-9
    discrepancy=(res['gaussian'][2]!=res['full'][2]).any(1)
    col=np.argsort(-x,axis=1,kind='stable')[:,:2]
    loc=(np.sort(col,axis=1)[:,None,:]==pairs).all(2).argmax(1)
    gains=full.max(1)-full[np.arange(len(y)),loc]
    cert=res['gaussian'][0]/8>np.ptp(residual,axis=1)
    assert not np.any(discrepancy&cert)
    tilts['raw']=dict(certificate=int(cert.sum()),agreement=int((~discrepancy).sum()),n=len(y),
                      max_regret=float(gains.max()),positive_regret=int((gains>0).sum()))
    (P/(s+'-projection.json')).write_text(json.dumps(tilts,indent=2)+'\n')
    return res
def threshold(m,correct,eps,alpha=.05):
    n=len(m)
    candidates=np.flatnonzero(binom.cdf(np.arange(n),n,eps)<=alpha)
    if not len(candidates):return 0,np.inf
    k=int(candidates[-1]+1)
    return k,float(np.sort(np.where(correct,-np.inf,m))[-k])
def upper(k,n):
    return 1. if k==n else float(beta.ppf(.95,k+1,n-k))
def go(s,dev):
    res=stats(s)
    n=len(res['full'][0])
    beam=np.load(P/(s+'-expert.npz'))['hits']==2
    summary=[];logs=[];Q=[]
    w=np.random.default_rng(23672).multinomial(n,np.full(n,1/n),size=5000)/n
    for name,(m,ok,pred,times) in res.items():
        b,c=dev[name][:2]
        for eps in (.005,.01,.02):
            k,t=threshold(b,c,eps)
            accept=m>t
            local=int(accept.sum());miss=int((accept&~ok).sum())
            saved=accept&~beam&ok
            lost=accept&beam&~ok
            success=np.where(accept,ok,beam)
            d=success*1.-beam
            lo,hi=np.percentile(w@d,[2.5,97.5])
            calls=n-local
            row=dict(split=s,policy=name,eps=eps,k=k,t=t,dev_skips=int((b>t).sum()),
                     dev_errors=int(((b>t)&~c).sum()),n=n,local=local,calls=calls,
                     local_miss=miss,upper=upper(miss,n),saved=int(saved.sum()),lost=int(lost.sum()),
                     em=float(success.mean()),beam=float(beam.mean()),delta=float(d.mean()),lo=lo,hi=hi,
                     random_em=float((local*ok.mean()+calls*beam.mean())/n),
                     cpu_ms=times.mean()/1e6,break_ms=times.sum()/1e6/local if local else np.inf)
            summary.append(row)
            if eps==.005:
                print(s,name,k,local,miss,row['saved'],row['lost'],success.sum(),round(row['upper'],5),flush=True)
            for i in range(n):
                logs.append(dict(i=i,policy=name,eps=eps,margin=m[i],local=int(accept[i]),
                                 correct=int(ok[i]),hybrid=int(success[i]),local_ns=int(times[i])))
    write(s+'-gates.csv',summary)
    write(s+'-decisions.csv',logs)
    # Private QA schedule for the three full gates, including exact expert choices.
    path=Path('private/paired-'+s+'.csv')
    if path.exists():
        rows=list(csv.DictReader(open(path)))
        with open('private/routed-'+s+'.csv','w') as dest:
            w=csv.writer(dest,lineterminator='\n');w.writerow(['i','policy','u','v'])
            for a in logs:
                if a['policy']!='full':continue
                i=a['i'];p=res['full'][2][i] if a['local'] else [rows[i]['u'],rows[i]['v']]
                w.writerow([i,'gate'+str(round(1000*a['eps'])),*p])
if __name__=='__main__':
    splits=sys.argv[2:]
    if sys.argv[1]=='stage':
        for s in ['dev']+splits:reference(s)
    else:assert sys.argv[1]=='replay'
    dev=stats('dev')
    for split in splits:go(split,dev)
