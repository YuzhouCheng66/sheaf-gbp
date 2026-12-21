from kelpstrict import Design,bounded,put,info
from kelpuci import load
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from scipy.special import expit
import numpy as np,io,csv,sys,time
names=['pulsar','magic','eye','grid']
def data(k):
 z,rec=load(k);assert rec['sha']==info('uci')[k]['sha']
 file=next(a for a in z.namelist()if a.lower().endswith(['htru_2.csv','magic04.data','.arff','data_for_uci_named.csv'][k]))
 b=z.read(file)
 if k==2:b=b.split(b'@DATA')[-1]if b'@DATA'in b else b.split(b'@data')[-1]
 b=b'\n'.join(s.strip() for s in b.splitlines()if s.strip())
 vals=np.loadtxt(io.BytesIO(b),dtype=str,delimiter=',',skiprows=int(k==3))
 x=vals[:,:-2 if k==3 else -1].astype(float)
 y=vals[:,-1]
 assert len(np.unique(y))==2
 y=(y==sorted(set(y))[1]).astype(float)
 assert np.isfinite(x).all()
 indices=np.unique(x,axis=0,return_index=True)[1];assert len(indices)>=8704
 return x[indices],y[indices]
def teachers(k,seed,N):
 x,y=data(k)
 rng=np.random.default_rng(777711+seed+100*k)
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
 rng=np.random.default_rng(400555+seed)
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
def trial(k,seed,N):
 X,y,reports=teachers(k,seed,N)
 teach=reports[512:512+N];label=teach.mean(1);held=reports[512+N:].mean(1)
 U=np.random.default_rng(33011+k*100+seed).uniform(size=(16,N))
 l=[label[None]];rows=[]
 rng=np.random.default_rng(301087+k*100+seed)
 order=np.argsort(rng.random((16,N,12)),axis=2)
 priority=np.argsort(rng.random((16,N)),axis=1)
 means=np.take_along_axis(teach[None],order,axis=2).cumsum(2)/np.arange(1,13)
 pop=teach.var(axis=1,ddof=1).mean()
 for T in [128,512]:
  cal=reports[:T]
  d=Design(2*cal-1);ix=d.ij;mean=teach[:,ix].mean(2)
  m=d.assign(d.local.sum((1,2))*.25+(d.m[d.ij].mean(1)-d.m.mean())**2)
  p,Z,meta=bounded(d,2*cal-1,2*teach-1,4)
  cost=2*N+12*T
  for name,q,z in [('match',m,mean),('joint',p,(Z+1)*.5),('mean',d.u,mean)]:
   err=z-label[:,None];drift=(err**2).mean(0)@q
   assert abs(err@q).max()<1e-7
   h=np.cumsum(q);h[-1]=1.
   l.append(z[np.arange(N)[None,:],np.searchsorted(h,U)])
   rows.append(dict(task=names[k],seed=seed,N=N,T=T,method=name,labels=drift,pop=pop,calls=2*N if name=='mean'else cost))
  size,spare=divmod(cost,N)
  draws=means[:,:,size-1].copy();bonus=priority<spare
  assert (bonus.sum(1)==spare).all()
  draws[bonus]=means[:,:,size][bonus];l.append(draws)
  drift=pop*((1-spare/N)/size+(spare/N)/(size+1)-1/12.)
  rows.append(dict(task=names[k],seed=seed,N=N,T=T,method='budget',labels=drift,pop=pop,calls=cost))
 pred,log,cur=train(X,np.concatenate(l,axis=0),seed)
 for h,row in enumerate(rows):
  s=slice(1+16*h,17+16*h)
  delta=((pred[s]-pred[0])**2).mean(1)
  row.update(student=delta.mean(),panel=((pred[s]-held)**2).mean(),truth=((pred[s]-y[N:])**2).mean(),base=((pred[0]-held)**2).mean())
  row.update({'drift'+str(j):t for j,t in enumerate(delta)})
 print(k,seed,N,'ok',flush=True)
 return rows
if __name__=='__main__':
 i,N=map(int,sys.argv[1:3]);out=[]
 tasks=[(k,s,n) for n in [9216,6144,3072] for k in range(3 if n>3072 else 4)for s in range(4)]
 for j in range(i,len(tasks),N):out.extend(trial(*tasks[j]))
 put('budget'+str(i),out)
