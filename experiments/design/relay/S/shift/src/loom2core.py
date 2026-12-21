"""Finite pools; one report mean per chosen group. Current example does not choose its own plan."""
import sys,time,csv,itertools,math
from pathlib import Path
import numpy as np
from loom2probe import panels
from time import perf_counter as clock
R=Path('results/shift')
def save(tag,rows):
 with (R/('loom2-'+tag+'.csv')).open('x',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
 print(tag,len(rows),flush=True)
def cases(shard=0,shards=1):
 for kind in ['prompt','tau']:
  for item in panels(kind,shard=shard,shards=shards):yield (kind,)+item
 for kind in ['five','interest','six']:
  def load(part,field='A'):
   with np.load('private/form/'+kind+'-'+part+'.npz')as z:return z[field]
  a,b=load('train'),load('eval')
  interest=kind=='interest'
  masks=load('mask','A' if interest else 'masks')
  key=np.ones(48) if interest else load('mask','key')
  p=len(key);d=4 if interest else 5;g=p//(2*d)
  def part(z,i):
   raw=z[i] if interest else z[256*i:256*(i+1)]
   x=((raw>(4 if kind=='six' else 3))==(key>0)).astype(float)
   return x[:,masks[i]].reshape(-1,g,d),x[:,~masks[i]].reshape(-1,g,d).mean(2)
  for i in range(shard,32,shards):
   tr,yt=part(a,i);te,yv=part(b,i)
   yield kind,str(i),'0',tr,te,yt,yv
def candidates(kind,g,seed):
 b=3 if kind=='prompt' else 2
 a=2 if kind=='five' else g//2
 focus=[]
 if g<=8:sub=list(itertools.combinations(range(g),a))
 else:
  rng=np.random.default_rng(seed)
  sub=sorted(set(tuple(sorted(rng.choice(g,a,replace=False)))for _ in range(128)));assert len(sub)==128
 for t in sub:
  n=np.zeros(g,int);n[list(t)]=b*g//a
  assert n.sum()==b*g
  focus.append(n)
 return np.full(g,b),focus
def vstr(a):return ' '.join(map(str,a))
class Model:
 def __init__(self,tr,y,reg=.1,correct=True):
  self.g,self.d=tr.shape[1:];self.m=y.shape[1]
  x=tr.mean(2);self.x=x.mean(0);self.y=y.mean(0)
  x=x-self.x;self.K=x.T@x/len(x)
  self.C=x.T@(y-self.y)/len(x)
  self.rho=max(1e-9,reg*np.trace(self.K)/self.g)
  self.w=tr.var(2,ddof=1).mean(0)*correct
  self.base=np.mean(self.y*(1-self.y))
 def family(self,n):
  i=np.flatnonzero(n)
  a=self.K[np.ix_(i,i)]+np.diag(self.w[i]*(1/n[i]-1/self.d)+self.rho)
  L=np.linalg.cholesky(a);c=self.C[i]
  t=np.linalg.solve(L,c)
  u,s,h=np.linalg.svd(t,full_matrices=False)
  # A @ B is the fitted source-by-output response. The reduced ridge objective drops by sum s^2.
  A=np.zeros((len(n),len(s)));A[i]=np.linalg.solve(L.T,u)
  b=s[:,None]*h
  assert np.allclose(A[i]@b,np.linalg.solve(a,c),atol=1.e-7)
  return s,A,b
 def fit(self,n,k,how='rank',seed=0):
  s,A,b=self.family(n);ii=np.flatnonzero(n)
  if how=='rank':return A[:,:k],b[:k],(s[:k]@s[:k])/self.m
  cov=self.K[np.ix_(ii,ii)]+np.diag(self.w[ii]*(1/n[ii]-1/self.d)+self.rho)
  if how=='pca':q=np.linalg.eigh(cov)[1][:,-k:]
  elif how=='rand':q=np.linalg.qr(np.random.default_rng(seed).normal(size=(len(ii),k)))[0]
  elif how=='mean':q=n[ii,None]/np.linalg.norm(n)
  else:raise ValueError(how)
  B=np.linalg.solve(q.T@cov@q,q.T@self.C[ii]);A=np.zeros((len(n),q.shape[1]));A[ii]=q
  return A,B,np.sum((A@B)*self.C)/self.m
def exact(te,y,n,F,b):
 i=np.flatnonzero(n);d=te.shape[2];obs=te[:,i,:]
 pred=obs.mean(2)@F[i]+b
 variance=obs.var(2,ddof=1)@((1/n[i]-1/d)*np.mean(F[i]**2,axis=1))
 return ((pred-y)**2+y*(1-y)).mean(1)+variance
def samples(te,seed,reps):
 ix=np.random.default_rng(seed).random((reps,)+te.shape).argsort(axis=3)
 return np.take_along_axis(te[None,:,:,:],ix,axis=3).cumsum(3)
def replay(cs,n,model,A,B,y):
 i=np.flatnonzero(n);xs=cs[:,:,i,n[i]-1]/n[i]
 assert xs.shape[1:]==(len(y),len(i)),xs.shape
 p=(xs-model.x[i])@A[i]@B+model.y
 v=y*(1-y)
 return [((np.square(q-y)+v).mean((0,2)))for q in (p,p.clip(0,1))],xs
def timed(x,model,n,A,B):
 i=np.flatnonzero(n)
 z=np.ascontiguousarray(x[0,:min(32,x.shape[1])])
 a=np.ascontiguousarray(A[i]);b=np.ascontiguousarray(B);mu=model.x[i];my=model.y
 def fn():return ((z-mu)@a)@b+my
 p=fn();assert np.allclose(p,(z-mu)@(a@b)+my)
 tm=[]
 for _ in range(9):
  t=clock();fn();tm.append(1e6*(clock()-t)/len(z))
 return float(np.median(tm)),a.nbytes+b.nbytes+mu.nbytes+my.nbytes
