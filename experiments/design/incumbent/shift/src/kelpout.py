from kelpstrict import Design,bounded,put,info
from kelpuci import load
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from scipy.special import expit
import numpy as np,io,csv,sys,time
from kelpgetout import array
names=['a9a','ijcnn','covtype','skin','w8a','sensor']
def data(k):
 x,y,h=array(k)
 r=info('getout')[k]
 assert h==r['h'] and len(y)==int(r['n'])
 return x.astype(float),y
def teachers(k,seed,N):
 x,y=data(k)
 rng=np.random.default_rng(731056+seed+100*k)
 perm=rng.permutation(len(x))
 assert len(perm)>=5632+N,(k,len(perm),N)
 a=np.r_[perm[:7680],perm[8704:8704+N-3072],perm[7680:8704]]
 x=x[a];y=y[a]
 lo,hi=np.percentile(x[:4096],[.5,99.5],axis=0)
 x=np.clip(x,lo,hi);x=(x-x[:4096].mean(0))/np.maximum(x[:4096].std(0),1.e-8)
 cols=[]
 for v in [-1,0,1,2]:
  I=(np.arange(x.shape[1])%3!=v)
  for model in [LogisticRegression(max_iter=300),ExtraTreesClassifier(n_estimators=48,min_samples_leaf=3,random_state=1981+seed,n_jobs=1),HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,random_state=1981+seed)]:
   model.fit(x[:4096,I],y[:4096])
   cols.append(model.predict_proba(x[4096:,I])[:,1])
 return x[4608:],y[4608:],np.stack(cols,1)
def train(X,L,seed):
 N=L.shape[1]
 # batched independent MLPs. No parameter penalty.
 rng=np.random.default_rng(731558+seed)
 S=len(L);p=X.shape[1];h=32
 W=np.repeat(rng.normal(0,1/np.sqrt(p),size=(1,p,h)),S,axis=0)
 b=np.zeros((S,1,h));V=np.repeat(rng.normal(0,1/np.sqrt(h),size=(1,h,1)),S,axis=0);c=np.zeros((S,1,1))
 cur=0.
 for epoch in range(16):
  for j in rng.permutation(N).reshape(-1,128):
   A=X[j];H=np.maximum(0,A@W+b);Z=H@V+c
   grad=(expit(Z)-L[:,j,None])/len(j)
   back=(grad@V.transpose(0,2,1))*(H>0)
   V-=.18*(H.transpose(0,2,1)@grad);c-=.18*grad.sum(1,keepdims=True)
   W-=.18*(A.T@back);b-=.18*back.sum(1,keepdims=True)
   cur=max(cur,abs(Z).max())
 log=((np.maximum(0,X[N:]@W+b)@V+c))[:,:,0]
 assert np.isfinite(log).all()
 return expit(log),np.max(abs(log),axis=1),cur
def trial(k,seed):
 N=9216
 X,y,reports=teachers(k,seed,N)
 teach=reports[512:512+N];label=teach.mean(1);held=reports[512+N:].mean(1)
 gen=np.random.default_rng(731445+k*100+seed)
 U=gen.uniform(size=(16,N))
 order=np.argsort(gen.random((16,N,12)),axis=2)
 priority=np.argsort(gen.random((16,N)),axis=1)
 means=np.take_along_axis(teach[None],order,axis=2).cumsum(2)/np.arange(1,13)
 pop=teach.var(axis=1,ddof=1).mean()
 rows=[];l=[label[None]]
 def add(name,draws,drift,cost,ms):
  assert draws.shape==(16,N)and draws.min()>=-1.e-8 and draws.max()<=1.+1e-8
  l.append(draws)
  rows.append(dict(task=names[k],seed=seed,method=name,labels=drift,mc=((draws-label)**2).mean(),calls=cost,fitms=ms))
 add('mean',means[:,:,1],pop*5/12,N*2,0.)
 add('budget',np.where(priority<6144,means[:,:,2],means[:,:,1]),pop*11/36,N*2+6144,0.)
 for T in [512,128]:
  cal=reports[:T]
  d=Design(2*cal-1);I=d.ij;raw=teach[:,I].mean(2)
  mt=time.perf_counter();m=d.assign(d.local.sum((1,2))*.25+(d.m[I].mean(1)-d.m.mean())**2)
  mt=(time.perf_counter()-mt)*1000
  p,Z,meta=bounded(d,2*cal-1,2*teach-1,4)
  for name,q,z,ms in [('match',m,raw,mt),('joint',p,(Z+1)*.5,meta['fitms'])]:
   err=z-label[:,None];drift=(err**2).mean(0)@q
   assert abs(err@q).max()<1e-7
   h=np.cumsum(q);h[-1]=1.
   idx=np.searchsorted(h,U)
   draws=z[np.arange(N)[None,:],idx]
   if T==128:
    name+='3'
    # marginally uniform third judge, chosen uniformly outside the pair.
    ok=(order!=I[idx,0,None]) & (order!=I[idx,1,None])
    who=np.take_along_axis(order,ok.argmax(2)[:,:,None],axis=2)[:,:,0]
    assert (who!=I[idx,0]).all()and (who!=I[idx,1]).all()
    extra=teach[np.arange(N)[None,:],who]
    draws=np.where(priority<4608,(2*draws+extra)/3,draws)
    u=teach-label[:,None]
    # conditional E[(2 error + third deviation)^2] / 9
    a=-2*(raw-label[:,None])/10
    b=((u**2).sum(1)[:,None]-(u[:,I]**2).sum(2))/10
    assert abs(a@q).max()<1e-8
    d3=((4*err**2+4*err*a+b)/9).mean(0)@q
    drift=(drift+d3)*.5
   add(name,draws,drift,2*N+6144,ms)
 pred,log,cur=train(X,np.concatenate(l,axis=0),seed)
 for h,row in enumerate(rows):
  s=slice(1+16*h,17+16*h)
  delta=((pred[s]-pred[0])**2).mean(1)
  row.update(student=delta.mean(),panel=((pred[s]-held)**2).mean(),truth=((pred[s]-y[N:])**2).mean(),base=((pred[0]-held)**2).mean(),basetruth=((pred[0]-y[N:])**2).mean())
  row.update({'drift'+str(j):t for j,t in enumerate(delta)})
 print(k,seed,'ok',flush=True)
 return rows
if __name__=='__main__':
 i,N=map(int,sys.argv[1:3]);out=[]
 trials=[(k,s) for s in range(4)for k,r in enumerate(info('getout'))if r['ok']=='1']
 for j in range(i,len(trials),N):out.extend(trial(*trials[j]))
 put('outer'+str(i),out)
