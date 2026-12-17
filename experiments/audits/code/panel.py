"""Workload replay. No relevance oracles inside service() or cover.py."""
import numpy as np
from pathlib import Path as P
from cover import decode,relative,plane
import json,csv,time

DATA=('scifact','nfcorpus','hot')
MODELS=('mini','bge')
METHODS=('direct','gbp','huber','trim','matched','audit','top','anchor','absolute','static')
WORLDS=('clean','spike','cycle','split','random')
class Service:
    def __init__(self,x,lens,world,t,item,absolute=False):
        self.x=x
        self.lens=lens
        self.calls=self.words=self.slots=self.waves=self.tokens=0
        self.rounds=[]
        self.world=world;self.t=t;self.item=item;self.absolute=absolute
        self.target=int(np.argmin(x))
        self.hit=0
        self.order=[]
    def __call__(self,S):
        self.rounds.append([list(map(int,s)) for s in S])
        self.waves+=1
        Y=[self.x[s].copy() for s in S]
        # Each threat alters whole reports at a fixed global budget.
        # All first-round requests are available to the fault simulator.
        return self.report(S,Y)
    def report(self,S,Y):
        for s,y in zip(S,Y):
            self.slots+=len(s);self.words+=len(s)-int(not self.absolute)
            self.tokens+=int(self.lens[s].sum())
            self.calls+=1
        if self.waves==1:
            rng=np.random.default_rng(548123+self.item)
            perm=rng.permutation(len(S))
            if self.world in ('split','spike'):
                cand=[i for i in perm if self.target in S[i]]
                for i in cand[:self.t]:
                    j=list(S[i]).index(self.target)
                    Y[i][j]=6144 if self.world=='spike' else 1024+int(self.x.max())
                    self.hit+=1
            if self.world in ('cycle','random'):
                for i in perm[:self.t]:
                    if self.world=='cycle':Y[i]=np.roll(Y[i],1)
                    else:Y[i]=Y[i]+rng.integers(-1024,1025,len(Y[i]))
                    self.hit+=1
        return Y if self.absolute else [relative(y) for y in Y]

def order(x):return np.argsort(-np.round(x,7),kind='stable')
def chosen(p,k):return tuple(sorted(p[:2])) if k==10 else tuple(p[:10])
def quality(p,rel,ideal):
    if len(rel)==10:return float(rel[p[:2]].sum()==2)
    d=1./np.log2(np.arange(2,12))
    return (rel[p[:10]]@d)/(ideal@d) if ideal.sum()>0 else 0.

def load(ds,model):
    with np.load('results/'+ds+'-keys.npz',allow_pickle=False) as data:
        keys={k:data[k] for k in data.files}
    with np.load('results/'+ds+'-'+model+'.npz',allow_pickle=False) as data:
        keys.update({k:data[k] for k in data.files})
    return keys

def gather():
    for ds in DATA:
        for model in MODELS:
            rows=[]
            for j in range(24):
                d=np.load(f'private/parts/{ds}-{model}-{j}.npz')
                rows.extend((i*24+j,x,l,c) for i,(x,l,c) in enumerate(zip(d['scores'],d['lengths'],d['code'])))
            ids,s,l,c=map(np.asarray,zip(*sorted(rows)))
            assert np.all(ids==np.arange({'hot':512,'scifact':300,'nfcorpus':323}[ds]))
            assert np.array_equal(c,np.rint(s*128)) and np.max(np.abs(c))<8192
            np.savez_compressed(f'results/{ds}-{model}.npz',scores=s,lengths=l,code=c)

def run(ds,model,t):
    data=load(ds,model)
    count,k=data['code'].shape
    allrows=[]
    for i,(x,lens,rel) in enumerate(zip(data['code'],data['lengths'],data['relevance'])):
        ideal=data['ideal'][i] if k==25 else None
        def Q(p):return quality(p,rel,ideal)
        p=order(x)
        lex=np.lexsort((data['tie'][i],-data['lex'][i]))
        raw=order(data['scores'][i])
        for j in range(len(WORLDS)):
            w=WORLDS[j]
            for name in METHODS:
                obj=Service(x,lens,w,t,i,name in ('absolute','direct'))
                z=decode(name,k,t,obj)
                r=order(z)
                exact=float(np.ptp(z-x)<1e-6)
                keep=float(chosen(r,k)==chosen(p,k))
                if name in ('audit','anchor','absolute','matched','static'):assert exact,(ds,model,i,w,t,name)
                if name=='top':assert keep
                if name=='audit':assert obj.rounds==matched and obj.calls<=((t+1)*5 if k==25 else 5)+t
                if name=='matched':matched=obj.rounds
                allrows.append([i,w,name,Q(r),Q(p),Q(raw),Q(lex),exact,keep,float(r[0]==p[0]),int(obj.hit),obj.calls,obj.slots,obj.words,obj.tokens,obj.waves])
    path=f'results/{ds}-{model}-{t}.csv'
    with open(path,'w') as f:
        a=csv.writer(f)
        a.writerow('id world policy quality base raw lexical exact keep winner faults calls slots words tokens rounds'.split())
        a.writerows(allrows)
    print(path,len(allrows),flush=True)
if __name__=='__main__':
    import sys
    if 'merge' in sys.argv:gather()
    if 'eval' in sys.argv:
        for d in DATA:
            for b in MODELS:
                for t in ([1,2] if d!='hot' else [1]):run(d,b,t)
