from kelpdata import *
from scipy.optimize import linear_sum_assignment,minimize_scalar
import time
class Design:
 def __init__(self,x,ridge=.02,w=None):
  self.m=x.mean(0);n=self.n=x.shape[1]
  self.w=np.full(n,1./n)if w is None else w
  self.ij=np.array(list(combinations(range(n),2)))
  self.u=np.full(len(self.ij),1./len(self.ij))
  self.B=np.eye(n)[self.ij];self.inc=self.B.sum(1)
  self.C=np.cov(x.T,bias=True)+ridge*np.eye(n)
  self.local=self.B@self.C@self.B.transpose(0,2,1)
  self.inv=np.linalg.inv(self.local)
  self.Bi=self.inv@self.B
  self.M=(self.B.transpose(0,2,1)@self.Bi).reshape(len(self.u),n*n)
 def value(self,p):
  A=(p@self.M).reshape(self.n,self.n)
  t=np.linalg.solve(A,self.w)
  d=t[self.ij];beta=self.Bi@t
  return self.w@t,(beta*d).sum(1),beta
 def assign(self,loss):
  mat=np.full((self.n,self.n),np.inf)
  i,j=self.ij.T;mat[i,j]=mat[j,i]=loss
  r,c=linear_sum_assignment(mat);V=np.zeros_like(mat);V[r,c]=1./self.n
  return V[i,j]+V[j,i]
 def solve(self,free=False,steps=120):
  # Away-step Frank-Wolfe, maintain a convex combination of feasible schedules.
  P=[self.u];weights=np.array([1.]);best=None
  for step in range(steps+1):
   mat=np.array(P);p=weights@mat
   v,d,coef=self.value(p)
   if free:
    s=np.zeros_like(p);s[d.argmax()]=1.
   else:s=self.assign(-d)
   gap=d@(s-p)
   if best is None or gap<best[0]:best=(gap,p.copy(),coef.copy(),v,step)
   if gap<2.e-8 or step==steps:break
   m=(mat@d).argmin()
   away=d@(p-mat[m])>gap and weights[m]<1.-1.e-10
   diff=p-mat[m]if away else s-p
   high=weights[m]/(1.-weights[m])if away else 1.
   def f(t):
    H=((p+t*diff)@self.M).reshape(self.n,self.n)
    return self.w@np.linalg.solve(H,self.w)
   r=minimize_scalar(f,bounds=(0,high),method='bounded',options={'xatol':1.e-10})
   t=r.x
   if not free and f(high)<=r.fun+1.e-14:t=high
   if away:
    weights*=(1+t);weights[m]-=t
   else:
    weights*=1-t
    k=next((i for i,a in enumerate(P)if np.array_equal(a,s)),None)
    if k is None:P.append(s);weights=np.append(weights,t)
    else:weights[k]+=t
   keep=weights>1.e-13;P=[z for i,z in enumerate(P)if keep[i]];weights=weights[keep];weights/=weights.sum()
  return best
 def compress(self,p,b):
  z=p.copy()
  A=np.column_stack([self.inc,np.einsum('ei,eij->ej',b,self.B)]).T
  # Conic Caratheodory elimination, keeping exposure and exact coefficient constraints.
  while (z>1.e-14).sum()>2*self.n:
   k=np.flatnonzero(z>1.e-14)[:2*self.n+1]
   v=np.linalg.svd(A[:,k],full_matrices=True)[2][-1]
   if v.min()>=0:v=-v
   z[k]+=min(-z[k][v<0]/v[v<0])*v
   z[abs(z)<1.e-14]=0
  assert abs(A@(p-z)).max()<1e-9
  return z
 def make(self):
  tic=time.perf_counter();n=self.n
  u=self.u;U=np.full_like(self.ij,.5,dtype=float)
  if not np.allclose(self.w,1./n):U=self.w[self.ij]*(n/2)
  def cost(beta):return np.einsum('ni,nij,nj->n',beta,self.local,beta)
  c=cost(U);m=self.assign(c)
  mean_time=time.perf_counter()-tic
  tic=time.perf_counter();um=self.value(u)[2];mm=self.value(m)[2]
  fit_time=time.perf_counter()-tic
  tic=time.perf_counter();gap,p,b,v,it=self.solve()
  cp=self.compress(p,b)
  jt=time.perf_counter()-tic
  fg,fp,fb,fv,fi=self.solve(True)
  keys=[('uniform',u,U),('uniformCenter',u,U),('uniformFit',u,um),('match',m,U),('matchFit',m,mm),('joint',p,b),('compressed',cp,b),('jointSimple',p,U),('free',fp,fb)]
  for name,r,k in keys:
   coeff=np.einsum('e,ei,eij->j',r,k,self.B)
   err=np.max(abs(coeff-self.w));ex=abs(r@self.inc-2./n).max()
   assert err<1e-8 and abs(r.sum()-1)<1.e-8 and r.min()>-1.e-12
   if name!='free':assert ex<1.e-8
   h=cost(k);base=r@c;obj=r@h
   if name in ['joint','compressed']:assert abs(obj-v)<1.e-8
   # Local variance discrepancy identity. Covers weighted baselines too.
   db=np.einsum('eij,ej->ei',self.local,U)
   s=(r@self.inc)
   vbar=np.einsum('e,ei,eij->j',r,db,self.B)/np.maximum(1.e-18,s)
   V=(r@((db-vbar[self.ij])**2).sum(1))
   eig=np.linalg.eigvalsh(self.local)
   if name in ['joint','matchFit','uniformFit','compressed']:
    assert V/eig.max()-1e-8<=base-obj<=V/eig.min()+1e-8
    assert abs((base-obj)-r@cost(U-k))<1.e-8
   info=dict(trainobj=obj,init=base,matchobj=m@c,correction=base-obj,variation=V,lower=V/eig.max(),upper=V/eig.min(),err=err,exposure=ex,degree=int((r>1.e-12).sum()),gap=fg if name=='free'else gap,it=fi if name=='free'else it,matchms=mean_time*1.e3,fitms=fit_time*1.e3,jointms=jt*1.e3)
   mu=np.zeros_like(self.m)if name=='uniform'else self.m
   intercept=mu@self.w-(k*mu[self.ij]).sum(1)
   yield name,r,k,intercept,info
