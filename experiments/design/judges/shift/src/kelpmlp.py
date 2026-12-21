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
def teachers(k,seed):
 x,y=data(k)
 rng=np.random.default_rng(777711+seed+100*k)
 a=rng.permutation(len(x))[:8704]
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
 # batched independent MLPs. No parameter penalty.
 rng=np.random.default_rng(400555+seed)
 S=len(L);p=X.shape[1];h=32
 W=np.repeat(rng.normal(0,1/np.sqrt(p),size=(1,p,h)),S,axis=0)
 b=np.zeros((S,1,h));V=np.repeat(rng.normal(0,1/np.sqrt(h),size=(1,h,1)),S,axis=0);c=np.zeros((S,1,1))
 cur=0.
 for epoch in range(16):
  for j in rng.permutation(3072).reshape(-1,128):
   A=X[j];H=np.maximum(0,A@W+b);Z=H@V+c
   grad=(expit(Z)-L[:,j,None])/len(j)
   back=(grad@V.transpose(0,2,1))*(H>0)
   V-=.18*(H.transpose(0,2,1)@grad);c-=.18*grad.sum(1,keepdims=True)
   W-=.18*(A.T@back);b-=.18*back.sum(1,keepdims=True)
   cur=max(cur,abs(Z).max())
 log=((np.maximum(0,X[3072:]@W+b)@V+c))[:,:,0]
 assert np.isfinite(log).all()
 return expit(log),np.max(abs(log),axis=1),cur
def trial(k,seed):
 X,y,reports=teachers(k,seed)
 teach=reports[512:3584];label=teach.mean(1);held=reports[3584:].mean(1)
 U=np.random.default_rng(33011+k*100+seed).uniform(size=(16,len(label)))
 l=[label[None]];rows=[]
 for T in [128,512]:
  cal=reports[:T]
  d=Design(2*cal-1);ix=d.ij;mean=teach[:,ix].mean(2)
  start=time.perf_counter()
  m=d.assign(d.local.sum((1,2))*.25+(d.m[d.ij].mean(1)-d.m.mean())**2)
  mt=1000*(time.perf_counter()-start)
  p,Z,meta=bounded(d,2*cal-1,2*teach-1,4)
  w=d.value(p)[2]
  A=cal[:,ix]-cal.mean(0)[ix];B=teach[:,ix]-cal.mean(0)[ix]
  coeff=np.linalg.solve(np.einsum('nei,nej->eij',A,A)+.25*np.eye(2),np.einsum('nei,n->ei',A,cal.mean(1)-cal.mean()))
  aff=cal.mean()+np.einsum('nei,ei->ne',B,w)
  proxy=cal.mean()+np.einsum('nei,ei->ne',B,coeff)
  for name,q,z in [('match',m,mean),('joint',p,(Z+1)*.5),('mean',d.u,mean),('same',p,mean),('affine',p,aff),('clipridge',p,proxy.clip(0,1))]:
   err=z-label[:,None]
   drift=(err**2).mean(0)@q;bias=abs(err@q).max()
   outside=((z<-1.e-8)|(z>1.+1.e-8)).mean(0)@q
   if name!='affine':assert outside==0
   if name!='clipridge':assert bias<1.e-7
   a=np.cumsum(q);a[-1]=1.
   l.append(z[np.arange(len(label))[None,:],np.searchsorted(a,U)])
   rows.append(dict(task=names[k],seed=seed,T=T,method=name,labels=drift,maxbias=bias,invalid=outside,mt=mt,jt=meta['fitms']))
 start=time.perf_counter();pred,log,cur=train(X,np.concatenate(l,axis=0),seed)
 elapsed=time.perf_counter()-start
 for h,row in enumerate(rows):
  s=slice(1+16*h,17+16*h)
  delta=((pred[s]-pred[0])**2).mean(1)
  row.update(student=delta.mean(),sd=delta.std(ddof=1),panel=((pred[s]-held)**2).mean(),truth=((pred[s]-y[3072:])**2).mean(),maxlog=log[s].max(),maxtrainall=cur,base=((pred[0]-held)**2).mean(),basetruth=((pred[0]-y[3072:])**2).mean(),studentBatchSec=elapsed)
  row.update({'drift'+str(j):t for j,t in enumerate(delta)})
 print(k,seed,'ok',elapsed,flush=True)
 return rows
if __name__=='__main__':
 i,N=map(int,sys.argv[1:3]);out=[]
 for j in range(i,16,N):out.extend(trial(j%4,j//4))
 put('mlp'+str(i),out)
