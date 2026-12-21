"""Covariance-based tree regression. Inputs in rows."""
from pathlib import Path
import numpy as np, itertools, csv, sys, time
from scipy.io import loadmat
from functools import lru_cache
root=Path('private/branch');res=Path('results/shift')
def put(name,rows):
 with open(res/('branch-'+name+'.csv'),'x')as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
@lru_cache(None)
def robot(split):
 q=loadmat(root/'sarcos_inv.mat')['sarcos_inv']
 t=loadmat(root/'sarcos_inv_test.mat')['sarcos_inv_test']
 if split:t=q[int(.8*len(q)):];q=q[:int(.7*len(q))]
 keys=set(tuple(x)for x in t[:,:21]);full=set(tuple(x)for x in t)
 dupt=sum(tuple(x) in full for x in q)
 mask=np.array([tuple(x)not in keys for x in q[:,:21]])
 n=len(q);q=q[mask]
 stats=dict(initial=n,duplicate_inputs=n-len(q),duplicate_all=dupt,train=len(q),test=len(t))
 mu=q.mean(0);sd=q.std(0)
 def scale(a):
  z=(a-mu)/sd
  return z[:,:21].reshape(-1,3,7).transpose(0,2,1).copy(),z[:,21:]
 return *scale(q),*scale(t),stats
def blocks(m,b):return [np.arange(j*b,j*b+b)for j in range(m)]
def rr(R,C,b):
 if b>=min(C.shape):return np.linalg.solve(R,C)
 L=np.linalg.cholesky(R);U,s,V=np.linalg.svd(np.linalg.solve(L,C),full_matrices=False)
 return np.linalg.solve(L.T,(U[:,:b]*s[:b])@V[:b])
def basis(U,r):
 if r>=U.shape[0]:return np.eye(U.shape[0])
 return np.linalg.svd(U,full_matrices=True)[0][:,:r]
def carrier(B,groups,r):return scatter([basis(B[g],r)for g in groups],groups,len(B))
def scatter(arr,indices,N):
 A=np.zeros((N,sum(v.shape[1]for v in arr)));k=0
 for v,g in zip(arr,indices):
  A[g,k:k+v.shape[1]]=v;k+=v.shape[1]
 return A
def integer(z,scale):
 u=z/(4*scale);q=np.clip(np.rint(u*127),-127,127).astype(np.int8)
 assert q.nbytes==np.prod(q.shape)
 return (q.astype(float)*4/127)*scale,np.mean(np.abs(u)>1)
def loss(B,R,C):return np.sum(B*(R@B-2*C))
class Net:
 def __init__(self,X,Y,test,labels,arms,leaf=1,link=2,lam=.001):
  self.m,self.d=X.shape[1:];self.p=Y.shape[1];self.leaf=leaf;self.link=link
  self.X=X.reshape(len(X),-1);self.test=test.reshape(len(test),-1)
  self.Y,self.labels=Y,labels
  self.Q=self.X.T@self.X/len(X);self.R=R=self.Q+lam*np.eye(len(self.Q))
  self.C=self.X.T@Y/len(X);self.B=np.linalg.solve(R,self.C)
  self.groups=blocks(self.m,self.d);self.arms=arms
  self.zarms=[np.concatenate([self.groups[i]for i in u])for u in arms]
  self.gram=[R[np.ix_(g,g)]for g in self.groups]
  self.D=scatter([np.linalg.cholesky(g)for g in self.gram],self.groups,len(R))
  self.inv=np.linalg.inv(R)
  H=np.linalg.inv(self.D);self.eigs=np.linalg.eigvalsh(H@R@H.T)
 def fit(self,cols,it=12,forbid=(),mode='fit'):
  C=self.C[:,cols];B=self.B[:,cols].copy()
  S=self.D.T@B
  for g in self.groups:S[g]=rr(np.eye(len(g)),S[g],self.leaf)
  for g in self.zarms:S[g]=rr(np.eye(len(g)),S[g],self.link)
  B=np.linalg.solve(self.D.T,S)
  if mode=='local':
   for j,g in enumerate(self.groups):B[g]=rr(self.gram[j],C[g],self.leaf)
   for g in self.zarms:B[g]=rr(np.eye(len(g)),B[g],self.link)
  for i in forbid:B[self.groups[i]]=0
  R=self.R;prev=loss(B,R,C)
  for epoch in range(it):
   if self.arms:
    for arm,g in zip(self.arms,self.zarms):
     f=R[np.ix_(g,g)]
     T=C[g]-R[g]@B+f@B[g]
     E=carrier(B[g],blocks(len(arm),self.d),self.leaf)
     for l,j in enumerate(arm):
      if j in forbid:E[l*self.d:(l+1)*self.d]=0
     E=E[:,np.linalg.norm(E,axis=0)>1e-12]
     if E.shape[1]==0:continue
     B[g]=E@rr(E.T@f@E,E.T@T,self.link)
     V=basis(B[g].T,self.link)
     for j in arm:
      if j in forbid:continue
      h=self.groups[j];rhs=(C[h]-R[h]@B+self.gram[j]@B[h])@V
      B[h]=rr(self.gram[j],rhs,self.leaf)@V.T
   else:
    for j,h in enumerate(self.groups):
     if j in forbid:continue
     B[h]=rr(self.gram[j],C[h]-R[h]@B+self.gram[j]@B[h],self.leaf)
   val=loss(B,R,C)
   assert val-prev<2e-8,(val,prev)
   if prev-val<1e-9:break
   prev=val
  return B
 def codec(self,B,cols,freeze=None,typ='fit',forbid=()):
  C=self.C[:,cols]
  if typ=='pca':E=scatter([np.linalg.eigh(v)[1][:,::-1][:,:self.leaf]for v in self.gram],self.groups,len(B))
  elif typ=='axis':
   E=scatter([np.eye(len(v))[:,np.argsort(-(C[g]**2).sum(1)/np.diag(v))[:self.leaf]]for v,g in zip(self.gram,self.groups)],self.groups,len(B))
  elif freeze is not None:E=freeze.copy()
  else:E=carrier(B,self.groups,self.leaf)
  for j in forbid:E[self.groups[j]]=0
  P=E.T@self.R@E
  if self.arms:
   w=E.shape[1]//self.m
   paths=[np.concatenate([np.arange(j*w,(j+1)*w)for j in u])for u in self.arms]
   B1=E.T@B
   if freeze is not None or typ in ['pca','axis']:B1=np.linalg.pinv(P)@E.T@C
   F=carrier(B1,paths,self.link)
  else:F=np.eye(len(P))
  A=E@F
  O=np.linalg.pinv(A.T@self.R@A)@A.T@C
  return E,F,O
 def apply(self,maps):
  E,F,O=maps
  s=np.sqrt(np.maximum(np.diag(E.T@self.Q@E),1e-12))
  z,b1=integer(self.test@E,s);b2=0.
  if self.arms:
   ef=E@F;r=np.sqrt(np.maximum(np.diag(ef.T@self.Q@ef),1e-12))
   z,b2=integer(z@F,r)
  else:z=z@F
  return z@O,self.test@(E@F@O),b1,b2
 def timers(self,maps):
  E,F,O=maps
  s=4*np.sqrt(np.maximum(np.diag(E.T@self.Q@E),1e-12))/127
  v=E@F;r=4*np.sqrt(np.maximum(np.diag(v.T@self.Q@v),1e-12))/127
  x=self.test[0];y=O[:,0].copy();ts=[]
  for rep in range(4):
   tic=time.perf_counter()
   for _ in range(200):
    a=np.rint(x@E/s).clip(-127,127).astype(np.int8).tobytes()
    h=np.frombuffer(a,np.int8)*s
    if self.arms:
     a=np.rint(h@F/r).clip(-127,127).astype(np.int8).tobytes()
     h=np.frombuffer(a,np.int8)*r
    pred=h@y
   ts.append((time.perf_counter()-tic)*5000)
  return np.median(ts[1:])
def task(mask,p):return [j for j in range(p)if mask>>j&1]
def fitted(P,cols,it=12,forbid=(),mode='fit',freeze=None):
 best=None
 for m in (['fit','local'] if mode=='fit' and it>=10 else [mode]):
  B=P.fit(cols,it,forbid,m)
  E,F,O=P.codec(B,cols,freeze,mode,forbid)
  val=loss(E@F@O,P.R,P.C[:,cols])
  if best is None or val<best[0]:best=val,(E,F,O)
 return best
def splitfit(P,it=12):
 N=2**P.p-1
 f={m:fitted(P,task(m,P.p),it)for m in range(1,N+1)}
 m=min(range(1,(N+1)//2),key=lambda m:f[m][0]+f[N-m][0])
 return f,m
