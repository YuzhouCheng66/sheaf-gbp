"""Separated channel estimation. Uses training data only."""
from portcore import *
import portclassic as classic
def shrink(X,Y,labels=None):
 n,g=X.shape
 H=X.T@Y/n;H[np.diag_indices(g)]=0.
 J=(X**2).T@(Y**2)
 J[np.diag_indices(g)]=0.;tot=J.sum()
 avg=np.zeros_like(H)
 if labels is not None:
  Q=np.eye(int(max(labels))+1)[labels];N=Q.sum(0);count=np.outer(N,N)-np.diag(N)
  W=X@Q;A=W[:,:,None]*W[:,None,:];j=np.arange(len(N));A[:,j,j]-=X**2@Q
  tot-=(np.sum(A**2,0)/count.clip(1)).sum()
  avg=Q@((Q.T@H@Q)/count.clip(1))@Q.T;avg[np.diag_indices(g)]=0.
 E=H-avg;s=np.sum(E*E)
 noise=max(0.,(tot-n*s)/(n*(n-1)))
 return avg,E,s,noise
def build(Y,key,kind):
 pooled=kind=='pool'
 mu,a,d,_=local(Y,key,kind=='flat');n,p=Y.shape;m=p//G
 V=(a/d).reshape(G,m,1);drop=abs(key.reshape(G,m).sum(1))==m
 axis=np.ones((G,m))
 if kind=='simple':V=key.reshape(G,m,1)
 if kind=='random':axis=np.random.default_rng(1199901).normal(size=(G,m))
 if kind=='pca':
  # PCA after removing the key in locally whitened coordinates.
  aa=a.reshape(G,m)
  L0=np.linalg.cholesky(aa[:,:,None]*aa[:,None,:]+np.eye(m)*d.reshape(G,1,m))
  u=L0.transpose(0,2,1)@V;u/=np.linalg.norm(u,axis=1,keepdims=True)
  P0=np.eye(m)-u@u.transpose(0,2,1)
  R0=P0@np.linalg.inv(L0)
  X0=R0@(Y-Y.mean(0)).reshape(n,G,m).transpose(1,2,0)
  Q=np.linalg.eigh(X0@X0.transpose(0,2,1))[1][:,:,-1:]
  axis=(R0.transpose(0,2,1)@Q)[:,:,0]
  axis*=np.where(axis.sum(1)<0,-1.,1.)[:,None]
  axis[np.linalg.norm(axis,axis=1)<1e-8]=1.
 if kind=='randaxis':
  rng=np.random.default_rng(60643+p)
  # Random signs, not proportional to the key.
  for g in range(G):
   if drop[g]:continue
   while True:
    axis[g]=rng.choice([-1.,1.],size=m)
    if abs(axis[g]@key[g*m:g*m+m])<m:break
 V=np.concatenate((V,axis[:,:,None]),axis=2);V[drop,:,1]=0.
 t=a.reshape(G,m,1)
 def apply(V):return d.reshape(G,m,1)*V+t*(t.transpose(0,2,1)@V)
 H=V.transpose(0,2,1)@apply(V);H[drop,1,1]=1.
 W=V@np.linalg.inv(np.linalg.cholesky(H)).transpose(0,2,1)
 B=apply(W).reshape(p,2)
 Z=(Y-Y.mean(0))@block(W.reshape(p,2));L=normblock(Z,2,1e-4).T;Z=Z@L;transform=block(W.reshape(p,2))@L
 cls=np.arange(G)//4
 if kind=='shuffle':cls=np.random.default_rng(805706).permutation(cls)
 X=Z[:,::2];U=Z[:,1::2];good=~drop
 F1,E1,s1,n1=shrink(X,X,None if kind=="untied" else cls)
 V=U[:,good];F2,E2,s2,n2=shrink(V,V,None if kind=="untied" else np.zeros(good.sum(),int))
 _,E3,s3,n3=shrink(X,U)
 s=np.array([s1,s2,2*s3]);noise=np.array([n1,n2,2*n3])
 weights=(np.full(3,1-noise.sum()/max(1.e-14,s.sum())) if pooled else 1-noise/s.clip(1e-14)).clip(0,1)
 if kind=='split0':weights[2]=0.
 A=np.eye(G)+F1+weights[0]*E1
 D=np.eye(G);D[np.ix_(good,good)]+=F2+weights[1]*E2
 R=weights[2]*E3
 r=np.linalg.solve(np.linalg.cholesky(A),R)
 r=np.linalg.solve(np.linalg.cholesky(D),r.T)
 cap=1/max(1.,np.linalg.norm(r,2))
 C=np.empty((2*G,2*G))
 C[::2,::2]=A;C[1::2,1::2]=D;C[::2,1::2]=cap*R;C[1::2,::2]=cap*R.T
 return mu,(a,d,B,.98*(C-np.eye(2*G))),(transform,good,E1,E2,E3,s,noise,weights,cap)
def fullmodel(Y,key):
 mu,a,d,_=local(Y,key)
 # Four coordinates; sign alignment, average cross-facet blocks and keep local stars.
 L=np.linalg.cholesky(a.reshape(G,4,1)*a.reshape(G,1,4)+np.eye(4)*d.reshape(G,1,4))
 H=block((np.linalg.inv(L).transpose(0,2,1)*key.reshape(G,1,4)).reshape(-1,4))
 B=block((L*key.reshape(G,1,4)).reshape(-1,4))
 Z=(Y-Y.mean(0))@H;Z=Z@normblock(Z,4,1e-4).T
 avg,E,_,_,w=estimate(Z,np.arange(G)//4,4)
 return mu,B@(np.eye(len(key))+.98*(avg+w*E))@B.T
def gaussian(Y,key,kind):
 if kind in ('corr','first','oas2'):
  mu,I,_,_=shared(Y,key,kind)
  return mu,I,None
 if kind in ('equal','one','dense','full'):
  if kind=='full':
   mu,K=fullmodel(Y,key);return mu,K,None
  mu,a,d,_=local(Y,key,kind=='equal')
  if kind=='equal':return mu,(a,d),None
  if kind=='dense':return mu,oas(Y)[0]+np.eye(len(key))*1e-7,None
  n=len(Y);X=Y-Y.mean(0);H=X.T@X/n;V=X**2;g=np.arange(len(key))//4;mask=g[:,None]!=g
  noise=((V.T@V/n-H**2).clip(0)[mask]).sum()/n
  w=np.clip(1.-noise/max(1e-12,(H[mask]**2).sum()),0,.99)
  F=block(a[:,None])
  return mu,(1-w)*(np.diag(d)+F@F.T)+w*H,None
 return build(Y,key,kind)
def select(M,C,T,k=24):
 mu,K,_=M
 if type(K) is tuple:
  if len(K)==2:
   a,d=K;return classic.select_star(a,d+a*a,C,T,k)
  return smallseq(K,C,T,k)[0]
 return fullseq(K,C,T,k)[0]
def readout(M,A,T):
 mu,K,_=M
 if type(K) is tuple:
  if len(K)==2:
   a,d=K;s=np.bincount(A//4,weights=(a*a/d)[A],minlength=G)
   B=np.outer((a/d)[A],a[T]/(1+s[T//4]))*(A[:,None]//4==T//4)
  else:B=compressed(K,A,T)
  return B,mu[T]-mu[A]@B
 return dense(K,mu,A,T)
