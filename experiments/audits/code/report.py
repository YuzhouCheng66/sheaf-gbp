"""Matched replay and timing summaries. Time excludes cross-machine network.
Example: python code/report.py panel live. No external packages beyond numpy."""
import numpy as np, csv, json, sys
from collections import defaultdict
from pathlib import Path as P
from panel import METHODS,DATA,MODELS,WORLDS,chosen,order,quality,load
def writer(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def stats(d,w):
    return {k:float(v) for k,v in zip(('d','low','high'),[d.mean(),*np.quantile(w@d,[.025,.975])])}
def boots(k):
    rng=np.random.default_rng(51892+k)
    return rng.multinomial(k,[1/k]*k,size=5000)/k
def readpanels():
    rows=[];pairs=[]
    for d in DATA:
      for b in MODELS:
        K=load(d,b);size=K['code'].shape[0]
        assert len(set(K['uid']))==size
        W=boots(size)
        for t in ([1,2] if d!='hot' else [1]):
            with open(f'results/{d}-{b}-{t}.csv') as u:table=list(csv.DictReader(u))
            grouped=defaultdict(list)
            for r in table:grouped[r['world'],r['policy']].append(r)
            for world in WORLDS:
                for name in METHODS:
                    a=grouped[world,name];h=grouped[world,'audit']
                    assert [int(v['id']) for v in a]==list(range(size))
                    data=dict(panel=d,model=b,t=t,world=world,policy=name,n=size)
                    for field in ('quality','base','raw','lexical','exact','keep','winner','faults','calls','slots','words','tokens','rounds'):
                        arr=np.array([float(v[field]) for v in a])
                        data[field]=arr.mean()
                        if field in ('quality','keep','calls','tokens'):
                            ref=np.array([float(v[field]) for v in h])
                            pairs.append(dict(panel=d,model=b,t=t,world=world,policy=name,metric=field,**stats(ref-arr,W)))
                    rows.append(data)
                    if name=='audit':assert data['exact']==1
                    if t==1 and world=='clean' and name=='audit':
                        print(d,b,'quality: lexical raw grid',np.round([data['lexical'],data['raw'],data['quality']],5),flush=True)
                    if d=='scifact' and b=='bge' and world in ('spike','cycle') and t==1:
                        print(world,name,*[round(data[f],4) for f in ['quality','exact','keep','calls','tokens']])
    writer('results/means.csv',rows);writer('results/against.csv',pairs)
def timing(gpu=False):
    source='cuda' if gpu else 'cpu'
    label='gpu' if gpu else 'live'
    K=load('scifact','mini')
    rows=[];pairs=[]
    files=sorted(P('results/live').glob(source+'-mini-scifact-*.jsonl'))
    records={}
    assert len(files)==(1 if gpu else 24)
    for f in files:
        for l in f.read_text().splitlines():
            r=json.loads(l)
            key=r['world'],r['policy'],r['i']
            assert key not in records
            records[key]=r
    N=48
    assert len(records)==N*2*len(METHODS)
    W=boots(N)
    for w in ('clean','spike'):
        for name in METHODS:
            data=[]
            for i in range(N):
                r=records[w,name,i];C=records['clean','direct',i]
                reference=np.array(C['x'])
                x=None if r['x'] is None else np.asarray(r['x'])
                quality1=0 if x is None else quality(order(x),K['relevance'][i],K['ideal'][i])
                exact=x is not None and np.ptp(x-reference)<1e-5
                agree=x is not None and chosen(order(x),25)==chosen(order(reference),25)
                mismatch=sum(reference[j]!=v for j,v in r['clean'])
                assert r['tokens']==sum(int(K['lengths'][i][j]) for j,v in r['clean'])
                assert r['slots']==sum(len(s) for wave in r['sets'] for s in wave)
                assert r['calls']==sum(len(wave) for wave in r['sets'])
                data.append([r['ns']/1.e6,r['work']/1.e6,r['tokens'],r['slots'],r['words'],r['calls'],r['waves'],quality1,exact,agree,x is None,mismatch>0,mismatch])
            a=np.array(data)
            o=dict(world=w,policy=name,n=N,**dict(zip('ms scorer tokens slots words calls waves quality exact keep fail drift diffs'.split(),a.mean(0))),median=np.median(a[:,0]),p95=np.percentile(a[:,0],95))
            rows.append(o)
            ref=np.array([records[w,'audit',i]['ns']/1.e6 for i in range(N)])
            pairs.append(dict(world=w,policy=name,**stats(ref-a[:,0],W)))
            print(w,name,'ms/med/tok/quality/exact/keep/fail/drift',*[round(o[f],4) for f in ['ms','median','tokens','quality','exact','keep','fail','drift']])
    writer('results/'+label+'.csv',rows);writer('results/'+label+'paired.csv',pairs)
if __name__=='__main__':
    if 'panel' in sys.argv:readpanels()
    if 'live' in sys.argv:timing()
    if 'gpu' in sys.argv:timing(True)
