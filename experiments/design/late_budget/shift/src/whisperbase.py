from pathlib import Path
import numpy as np,sys,csv,time
def put(name,a):
 with (Path('results/shift')/('whisper-'+name+'.csv')).open('x')as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in a for k in row)))
  w.writeheader();w.writerows(a)
def km(z,w,rng,starts=8,q=4):
 w=w/w.sum()
 if len(w)<=q:return np.arange(len(w)),z.copy()
 best=np.inf
 for _ in range(starts):
  centers=z[rng.choice(len(w),size=q,replace=False,p=w)]
  prev=None
  for i in range(45):
   ix=np.argmin((centers**2).sum(1)-2*z@centers.T,axis=1)
   if prev is not None and np.array_equal(ix,prev):break
   prev=ix
   for j in range(q):
    h=ix==j
    if h.any():centers[j]=(w[h]@z[h])/w[h].sum()
    else:centers[j]=z[rng.choice(len(w),p=w)]
  loss=w@np.sum((z-centers[ix])**2,axis=1)
  if loss<best:best=loss;ans=ix.copy(),centers.copy()
 return ans
def roots(x,p,rng,starts=8):
 groups=[np.flatnonzero(p>0)]
 pred=np.zeros((4,len(p),x.shape[1]));enc=np.zeros((4,len(p)),int)
 for k in range(4):
  out=[]
  for g in groups:
   labels,ctr=km(x[g],p[g],rng,starts)
   for j,a in enumerate(ctr):
    h=g[labels==j]
    if len(h)>0:
     pred[k,h]=a;enc[k,h]=j;out.append(h)
  groups=out
 return pred,enc
def sample(job,N=49152):
 dim=[6,16,24][job%3];lam=[.01,.025,.05,.25][job//3%4]
 rng=np.random.default_rng(991188+job)
 def gen(n):
  Y=rng.normal(size=(n,dim))*np.sqrt(lam)
  return Y[:,None]+rng.normal(size=(n,8,dim))
 X=gen(N);B=gen(12288)
 return dim,lam,X,B
def oracle(l):
 k=np.arange(1,5)
 return l*l*8*k/(k+8*l)
def key(ix):return ix.astype(int)@np.array([64,16,4,1])
def score(z,pred):
 v=np.sum((2*z-pred)*pred,axis=-1)
 return v.mean(),v.std()/len(v)**.5
