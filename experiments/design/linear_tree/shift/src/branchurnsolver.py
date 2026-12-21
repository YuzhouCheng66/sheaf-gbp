"""Spectral construction and independently bounded convex objective."""
import numpy as np
from scipy.optimize import minimize, linprog
from time import perf_counter
def slopes(w,r):
 w=np.sort(w)[::-1].copy()
 r=min(len(w),r)
 w[r-1]=sum(w[r-1:])
 runs=[]
 for u in w[:r]:
  runs.append((u,1))
  while len(runs)>1 and runs[-1][0]*runs[-2][1]>runs[-2][0]*runs[-1][1]:
   a,b=runs.pop();c,d=runs.pop()
   runs.append((a+c,b+d))
 return np.array([s/n for s,n in runs for i in range(n)])
class Node:
 def __init__(self,cap,children=(),idx=None,tau=None):
  self.cap=cap;self.children=children;self.idx=idx
  if children:
   self.weights=np.concatenate([v.mass for v in children])
   self.mass=slopes(self.weights,cap)
  else:self.mass=np.array([tau])
def fit(w0,lam):
 t0=perf_counter()
 B=w0.sum(); w=w0/B;n=len(w);l=lam[:n]
 L=np.tril(np.ones((n,n))); l2=l*l*B
 def gain(x):return np.cumsum(l2*x/(1+l*B*x))
 def grad(x):return L*(l2/(1+l*B*x)**2)
 def repair(x):
  x=np.maximum(0,x)
  f=np.maximum(np.cumsum(np.sort(x)[::-1]/x.sum()),np.cumsum(w))
  f[-1]=1.
  return np.sort(np.maximum(0,np.diff(np.r_[0.,f])))[::-1]
 def solve(k,x,C=None):
  robust=C is not None
  p=n+int(robust)
  A=np.pad(L,((0,0),(0,int(robust))))
  cons=[dict(type='eq',fun=lambda z:z[:n].sum()-1,jac=lambda z:A[-1])]
  if n>1:cons.append(dict(type='ineq',fun=lambda z:A[:-1]@z-np.cumsum(w)[:-1],jac=lambda z:A[:-1]))
  if robust:
   cons.append(dict(type='ineq',fun=lambda z:gain(z[:n])/C-z[-1],jac=lambda z:np.c_[grad(z[:n])/C[:,None],-np.ones(n)]))
   x=np.r_[x,min(gain(x)/C)]
   f=lambda z:-z[-1];j=lambda z:-np.eye(1,n+1,n)[0]
  else:
   a=gain(w)[k]
   f=lambda z:-gain(z)[k]/a;j=lambda z:-grad(z)[k]/a
  z=minimize(f,x,method='SLSQP',jac=j,constraints=cons,bounds=[(0.,1.)]*p,options={'ftol':2e-13,'maxiter':600})
  return repair(z.x[:n])
 def lin(g):return np.maximum.accumulate(g)@w
 X=[solve(k,w)for k in range(n)]
 C=np.array([gain(x)[k]for k,x in enumerate(X)])
 U=np.array([gain(x)[k]+lin(grad(x)[k])-grad(x)[k]@x for k,x in enumerate(X)])
 r=solve(-1,w,C);A=grad(r)/C[:,None]; val=gain(r)/C
 v=np.eye(n);ineq=np.vstack([np.c_[A.T,-v],np.c_[np.zeros((n-1,n)),v[:-1]-v[1:]]])
 lp=linprog(np.r_[val-A@r,w],A_ub=ineq,b_ub=np.zeros(2*n-1),A_eq=np.array([np.r_[np.ones(n),np.zeros(n)]]),b_eq=[1.],method='highs')
 assert lp.success,lp.message
 pi=np.maximum(lp.x[:n],0);pi/=pi.sum()
 lb=min(gain(r)/U);ub=pi@(val-A@r)+lin(pi@A)
 assert ub+1e-8>=lb and lb>=.69481 and max(abs(C-U)/C)<.005
 info=dict(sec=perf_counter()-t0,lower=lb,upper=ub,gap=ub-lb,ogap=max(abs(C-U)/C),
           full=C[-1],robust=gain(r)[-1],full_worst=min(gain(X[-1])/U),min_equal=min(gain(w)/U),balanced_gain=gain(w)[-1],
           first=C[0],first_robust=gain(r)[0],constant=l[0]**2*B/(1+l[0]*B))
 for name,v0 in zip(('mass','spectrum','oracle','oracle_up','dual','informed','prior'),(w0,r*B,C,U,pi,X[-1]*B,l)):
  info[name]=' '.join('%.16g'%e for e in v0)
 return info,r*B,np.stack(X)*B
def schur(V,w):
 # V V' must have spectrum majorizing w. Rotate its orthogonal columns.
 U,a,_=np.linalg.svd(V,full_matrices=False);m=len(w)
 T=np.pad(U*a,((0,0),(0,m-len(a))))
 out=np.empty_like(T);perm=np.argsort(-w)
 for j in perm[:-1]:
  d=(T*T).sum(0);k=min(max(sum(d>=w[j])-1,0),len(d)-2)
  assert d[k]+1e-8>=w[j]>=d[k+1]-1e-8,(d,w[j])
  t=np.clip((w[j]-d[k+1])/max(1e-28,d[k]-d[k+1]),0,1)
  c=np.sqrt(t);s=np.sqrt(1-t)
  out[:,j]=c*T[:,k]+s*T[:,k+1]
  T[:,k]=-s*T[:,k]+c*T[:,k+1];T=np.delete(T,k+1,axis=1)
 out[:,perm[-1]]=T[:,0]
 assert np.max(abs((out*out).sum(0)-w))<1e-7
 return out
def realize(e,V,out):
 if not e.children:out[:,e.idx]=V[:,0];return
 M=schur(V,e.weights)
 j=0
 for c in e.children:
  realize(c,M[:,j:j+len(c.mass)],out)
  j+=len(c.mass)
def encode(e,F,X,root=False):
 if not e.children:
  v=F[:,e.idx,None];U=v/np.linalg.norm(v)
  return U,v.T@X[e.idx],v
 ch=[encode(c,F,X)for c in e.children]
 A=np.concatenate([v for _,_,v in ch],axis=1)
 U,a,_=np.linalg.svd(A,full_matrices=False)
 assert len(a)<=e.cap or a[e.cap]<1e-7
 U=np.eye(len(A))if root else U[:,:e.cap]
 return U,sum(U.T@V@m for V,m,_ in ch),A
def dominate(e,d,rng):
 # J of an arbitrary linear compressor from child packets with covariance I given Y.
 if not e.children:
  u=rng.normal(size=d);u*=np.sqrt(e.mass[0])/np.linalg.norm(u)
  return u[None],u[:,None],e.mass
 ch=[dominate(c,d,rng)for c in e.children]
 W=np.vstack([a for a,_,_ in ch]);Q=np.linalg.qr(rng.normal(size=(len(W),min(e.cap,len(W)))))[0]
 W=Q.T@W;u,s,_=np.linalg.svd(W.T,full_matrices=False)
 U=u[:,s>1e-11]
 T=np.concatenate([b for _,b,_ in ch],axis=1)
 t=np.concatenate([a for _,_,a in ch])
 T=U@(U.T@T);T*=np.sqrt(t)/np.linalg.norm(T,axis=0)
 assert np.linalg.eigvalsh(T@T.T-W.T@W)[0]>-1e-8
 return W,T,t
