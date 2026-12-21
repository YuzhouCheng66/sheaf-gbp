from kelpdata import *
from sklearn.linear_model import LogisticRegression
bits=(np.arange(8)[:,None]>>np.arange(3))&1
u=np.stack([bits[:,list(e)]@[2,1]+4*i for i,e in enumerate(combinations(range(3),2))],axis=1)
T=np.eye(12)[u].mean(1)
Q=np.linalg.svd(T,full_matrices=True)[2][7:].T
assert Q.shape==(12,5) and abs(T@Q).max()<1.e-12
def fit(x,y):
 c=np.bincount(x,minlength=8);s=np.bincount(x,weights=y,minlength=8)
 def ratio(m,k):return np.divide(m,k,out=np.full_like(m,y.mean()),where=k>0)
 return ratio(T.T@s,T.T@c),ratio(s,c),c/len(x)
def soft(a,b,data,ix,stream=12):
 (x,y,g,_),(X,Y,G,_)=data;seed=jobid(a,b)
 held=seeds(G).astype(bool);assert 0<sum(held)<len(X)
 group=np.array(ix)
 y=(y>0).astype(float);Y=(Y[held]>0).astype(float)
 x=(x[:,ix]>0).astype(int);X=(X[:,ix]>0).astype(int)
 ids=x@[1,2,4];j=X@[1,2,4];cal=j[~held];z=j[held]
 n=len(cal);A,full,p=fit(ids,y)
 rng=np.random.default_rng(seed)
 sel=u[cal[:,None],rng.integers(0,3,(n,stream))]
 Z=np.stack([np.bincount(t,minlength=12)for t in sel.T])
 # Same arrival index sequence for every triple, with canonical local order.
 W=T[z].mean(0);target=T[z].T@Y/len(z)
 out={};err=0.
 def add(k,v):
  nonlocal err
  losses=(v*v)@W-2*v@target+Y.mean()
  out[k]=float(np.mean(losses))
  if k in ['keep','priorkeep']:
   err=max(err,float(abs((v-A)@T.T).max()),float(abs((v-A)@target).max()))
 add('fixed',A)
 for flag,l in [('',0),('prior',1000)]:
  q=np.tile((p*len(x)+1./8)/(len(x)+1),(stream,1))
  for _ in range(50):q=(q*((Z/np.maximum(1.e-20,q@T))@T.T)+l*p)/(n+l)
  counts=(q*(n+l))@T;num=(q*full*(n+l))@T
  plug=np.where(counts>1.e-10,num/np.maximum(counts,1.e-15),A)
  add(flag+'plug',plug)
  gram=Q.T@((counts+1)[:,:,None]*Q)
  F=A-(Q@np.linalg.solve(gram,(counts*A)@Q)[...,None])[...,0]
  add(flag+'keep',F)
  for gamma in [0,1,10]:
   H=(counts+1)[:,:,None]*np.eye(12)+gamma*(n+l)*((T.T*q[:,None,:])@T)
   D=np.linalg.solve(H,num-counts*A)
   add(flag+'g'+str(gamma),A+D)
 out['err']=err
 assert err<1e-8
 return dict(train=a,test=b,seed=seed,n=len(x),cal=n,eval=len(z),groups=len(set(G[held])),triple='-'.join(map(str,ix)),**out)
def bench(a,b,dat,subset=None):
 (x,y,g,_),(X,Y,G,_)=dat;held=seeds(G).astype(bool)
 y=(y>0).astype(float);Y=(Y[held]>0).astype(float);X=X[held]
 K=x.shape[1]
 if subset is None:subset=list(combinations(range(K),3))
 use={e for t in subset for e in combinations(t,2)}
 comp={}
 for e in sorted(use):
  l={}
  for name,Z,V in [('hard',(x[:,e]>0).astype(float),(X[:,e]>0).astype(float)),('orig',x[:,e],X[:,e])]:
   mu=Z.mean(0);U=Z-mu
   coef=np.linalg.solve(U.T@U+np.eye(2),U.T@(y-y.mean()))
   l[name+'ridge']=np.mean((y.mean()+(V-mu)@coef-Y)**2)
   if np.ptp(y)==0:pr=y.mean()
   else:pr=LogisticRegression(max_iter=300).fit(Z,y).predict_proba(V)[:,1]
   l[name+'logit']=np.mean((pr-Y)**2)
  l['vote']=np.mean((((X[:,e]>0).mean(1))-Y)**2)
  comp[e]=l
 for t in subset:
  z=soft(a,b,dat,t)
  z.update({k:np.mean([comp[e][k]for e in combinations(t,2)])for k in l})
  yield z
if __name__=='__main__':
 import sys
 i,n=map(int,sys.argv[1:3]);verify()
 out=[]
 for k,(a,b)in enumerate(jobs()):
  if k%n==i:out.extend(bench(a,b,pairdata(a,b)))
 put('soft'+str(i),out)
