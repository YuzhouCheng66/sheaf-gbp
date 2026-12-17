"""Aggregate the paired numerical experiments and bootstrap query-level effects."""
import numpy as np, csv,sys,itertools,json
from pathlib import Path
from route import write,P
from features import U,V,pairs
def encoder(cpu=False):
    rows=[]
    for name in ('mini','bge'):
        folder=P/'cpu' if cpu else P
        n=32 if cpu else 1
        parts=[np.load(folder/('test-'+name+'-'+str(i)+'.npz')) for i in range(n)]
        ids=np.concatenate([a['i'] for a in parts]); order=ids.argsort()
        assert np.array_equal(ids[order],np.arange(1536))
        def read(key):
            return np.concatenate([a[key] for a in parts])[order]
        x=read('x');p=read('pair');ns=read('ns');ms=read('beam_ns')
        k=read('k').sum(1);ex=read('extra')
        assert (p[:,0]==x.argmax(1)).all() and (ms>ns).all() and (k<=2560).all() and (ex<=2304).all()
        for i,ys in enumerate(np.argsort(-x,axis=1,kind='stable')):
            for label,arr,t,b in [(name,ys[:2],ns[i],k[i]),(name+'2',p[i],ms[i],k[i]+ex[i])]:
                u,v=sorted(arr)
                rows.append(dict(i=i,policy=label+('_cpu' if cpu else ''),u=u,v=v,ns=t,tokens=b))
    write('test-'+('cpu' if cpu else 'neural')+'.csv',rows)
def read(split,files):
    output={}
    for path in files:
        for r in csv.DictReader(open(P/(split+'-'+path+'.csv'))):
            seq=output.setdefault(r['policy'],{})
            i,u,v=map(int,[r['i'],r['u'],r['v']])
            assert i not in seq and 0<=u<v<10
            seq[i]=(u,v,int(r['ns']),int(r['tokens']))
    return output
def compute(split,files):
    import scipy.stats
    output=read(split,files)
    a=np.load(P/(split+'-labels.npz'))
    y=a['gold'];n=len(y);bridge=a['bridge']
    assert n==1536
    for key,seq in output.items():
        assert set(seq)==set(range(n)),key
    rows=[];equiv=[];samples=[];features={}
    for key,seq in output.items():
        obs=np.array([seq[i] for i in range(n)])
        assert min(obs[:,2])>0
        hit=(y[:,:,None]==obs[:,None,:2]).sum((1,2))
        features[key]=(hit,obs[:,2]/1e6,obs[:,3])
    features['beam_archive']=(np.load(P/(split+'-expert.npz'))['hits'],np.full(n,np.nan),np.full(n,np.nan))
    draws=np.random.default_rng(57181).multinomial(n,np.full(n,1/n),size=5000)/n
    trial={}
    for key,(hit,t,tok) in sorted(features.items()):
        ok=(hit==2).astype(float)
        trial[key]=np.stack([ok,hit/2,t,tok],axis=1)
        for name,idx in [('all',np.ones(n,bool)),('bridge',bridge),('comparison',~bridge),('reader',np.arange(n)<384)]:
            yes=ok[idx]
            row=dict(split=split,policy=key,panel=name,n=int(idx.sum()),exact=int(yes.sum()),em=yes.mean(),
                     recall=hit[idx].mean()/2,ms=t[idx].mean(),p50=np.median(t[idx]),p95=np.quantile(t[idx],.95),tokens=tok[idx].mean())
            assert row['recall']<=(1+row['em'])/2+1e-12
            rows.append(row)
            if name=='all':print(split,key,row['exact'],round(row['recall'],4),round(row['ms'],4),round(row['tokens'],2))
    write(split+'-summary.csv',rows)
    for other in sorted(trial):
        if other=='full':continue
        diff=trial['full']-trial[other]
        wins=int((diff[:,0]>0).sum());loss=int((diff[:,0]<0).sum())
        lo,hi=np.percentile(draws@diff,[2.5,97.5],axis=0)
        flip=None if other=='beam_archive' else sum(output['full'][i][:2]!=output[other][i][:2] for i in range(n))
        row=dict(left='full',right=other,n=n,changed=flip,wins=wins,losses=loss,
                 p=scipy.stats.binomtest(wins,wins+loss).pvalue if wins+loss else 1)
        for i,key in enumerate(['em','recall','ms','tokens']):
            row[key]=diff[:,i].mean();row[key+'_lo']=lo[i];row[key+'_hi']=hi[i]
        samples.append(row)
    write(split+'-contrasts.csv',samples)
    base=trial['full'][:,0];plain=trial['pair'][:,0];join=trial['edge'][:,0];cov=trial['cover'][:,0]
    for i,vec in [('join_on_cov',base-cov),('coverage_on_join',base-join),('join_only',join-plain),('cover_only',cov-plain),
                  ('interaction',base-cov-join+plain),('linear_vs_full',trial['linear'][:,0]-base)]:
        lo,hi=np.percentile(draws@vec,[2.5,97.5]);equiv.append(dict(split=split,term=i,mean=vec.mean(),lo=lo,hi=hi))
    write(split+'-factorial.csv',equiv)
if __name__=='__main__':
    for s in sys.argv[1:]:
        if s in ('cpu','neural'):encoder(s=='cpu')
        else:
            f='plain rule doc pair edge cover full linear tilt graph neural cpu'.split()
            compute(s,[v for v in f if (P/(s+'-'+v+'.csv')).exists()])
