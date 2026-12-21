"""Deterministic cost and risk audits. All report columns are probabilities."""
from fernbase import *
import clarabel as cb,scipy.sparse as sp
from itertools import combinations
from scipy.optimize import linprog,linear_sum_assignment
from time import perf_counter
from functools import lru_cache
@lru_cache(None)
def sets(n,k=2):return np.array(list(combinations(range(n),k)))
def meta(n,k,law):
 c=3 if law=='views'else 4
 I=sets(n,k)
 ok=(np.diff(np.sort(I//c,axis=1))!=0).all(1)&(np.diff(np.sort(I%c,axis=1))!=0).all(1)
 return ok/ok.sum()
def incidence(I):
 return np.eye(I.max()+1)[I].sum(1)
def assign(loss,n=12):
 I=sets(n);i,j=I.T
 A=np.full((n,n),np.inf);A[i,j]=A[j,i]=loss
 u,v=linear_sum_assignment(A);A[:]=0;A[u,v]=1/n
 return A[i,j]+A[j,i]
def triple(train):
 n=train.shape[1];I=sets(n,3)
 loss=((train[:,I].mean(2)-train.mean(1)[:,None])**2).mean(0)
 res=linprog(loss,A_eq=incidence(I).T,b_eq=np.full(n,3/n),bounds=(0,None),method='highs-ds',options={'threads':1})
 assert res.success
 return np.maximum(res.x,0)
def hat(x,K=4):return np.maximum(0.,1.-abs(x[...,None]*K-np.arange(1,K+1)))
def plain(p,K=4):
 return (p,np.broadcast_to(0.5*np.arange(1,K+1)/K,(len(p),2,K)))
def knoter(p,h):
 n=12;K=h.shape[-1];I=sets(n)
 l=np.zeros((n,K));np.add.at(l,I[:,0],p[:,None]*h[:,0]);np.add.at(l,I[:,1],p[:,None]*h[:,1])
 er=max(abs(l-np.arange(1,K+1)/(n*K)).max(),abs(p@incidence(I)-2/n).max(),abs(p.sum()-1),-p.min(),-h.min(),(h-h[:,:,-1:]).max(),abs(h[:,:,-1].sum(1)-1).max())
 assert er<5.e-7,er
 return er
def predict(x,rule):
 p,h=rule;I=sets(x.shape[1])
 z=hat(x,h.shape[2]);a,b=I.T
 return np.einsum('nei,ei->ne',z[:,a],h[:,0])+np.einsum('nei,ei->ne',z[:,b],h[:,1])
def evaluate(x,rule):
 p,h=rule
 F=predict(x,rule)
 m=x.mean(1)
 assert abs(F@p-m).max()<1e-6 and F.min()>-1.e-6 and F.max()<1.+1.e-6
 return (F-m[:,None])**2@p
def draw(x,rule,u):
 p,h=rule;idx=np.searchsorted(np.r_[np.cumsum(p)[:-1],1.],u)
 I=sets(x.shape[1])[idx]
 X=x[np.arange(len(x))[None,:,None],I]
 return (hat(X,h.shape[-1])*h[idx]).sum((2,3))
def tripledraw(x,p,u):
 I=sets(x.shape[1],3)[np.searchsorted(np.r_[np.cumsum(p)[:-1],1.],u)]
 return x[np.arange(len(x))[None,:,None],I].mean(2)
# Construct pairwise conditional moment data with no full-mean access.
def moments(z,K=4):
 # z indexed by observation,2
 a,b=z.T
 v=hat(z,K)
 H=v.reshape(len(a),-1)
 g=(v*np.stack((b-a,a-b),axis=1)[:,:,None]).reshape(len(a),-1)
 return np.column_stack((-.25*(a-b)**2,g,(H[:,:,None]*H[:,None,:]).reshape(len(a),-1)))
def statistics(x,K=4):
 I=sets(x.shape[1])
 return np.stack([moments(x[:,e],K).mean(0)for e in I])
@lru_cache(None)
def makecone(K):
 n=12;I=sets(n);m=len(I);q=2*K+1;d=q*m
 eye=np.eye(q);p=eye[0];t=eye[1];l=eye[-1]
 grid=np.arange(1,K+1)/K
 B=np.stack([np.vstack([eye[2:K+1],t]),np.vstack([eye[K+1:2*K],p-t])])
 C=B-.5*grid[:,None]*p
 C=C.reshape(2*K,q)
 eq=sp.lil_matrix((n*(K+1),d))
 rhs=np.tile(np.r_[2.,grid]/n,n)
 for i,e in enumerate(I):
  for j,a in enumerate(e):eq[(K+1)*a:(K+1)*(a+1),q*i:q*(i+1)]=np.vstack([p,B[j]])
 cond=np.vstack([p,t,p-t,B[0,:-1],t-B[0,:-1],B[1,:-1],p-t-B[1,:-1]])
 eq=eq.tocsc()[:-1];r=rhs[:-1];rhspos=np.zeros((m,len(cond)))
 mat=sp.vstack([eq,-sp.kron(sp.eye(m),cond)],format='csc')
 return m,q,d,B,C,mat,r,rhspos,l,p
def solve(mom,K=4,alpha=.02,floor=.001):
 m,q,d,B,C,mat,r,rhspos,l,p=makecone(K)
 V=mom[:,2*K+1:].reshape(m,2*K,2*K)+np.eye(2*K)*alpha
 values,vectors=np.linalg.eigh(V)
 root=(vectors*np.sqrt(np.maximum(values,0))[:,None,:]).transpose(0,2,1)@C
 first=np.broadcast_to(np.stack([p+l,p-l]),(m,2,q))
 blocks=np.concatenate([first,2*root],axis=1)
 A=sp.vstack([mat,-sp.block_diag(blocks)],format='csc')
 right=rhspos.copy();right[:,0]=floor/m
 y=np.r_[r,-right.ravel(),np.zeros(m*(2*K+2))]
 weight=mom[:,0:1]*p+mom[:,1:1+2*K]@C+l
 cone=[cb.ZeroConeT(len(r)),cb.NonnegativeConeT(right.size)]+[cb.SecondOrderConeT(2*K+2)for _ in range(m)]
 s=cb.DefaultSettings();s.verbose=False;s.max_iter=200
 s.tol_gap_abs=s.tol_feas=s.tol_gap_rel=1.e-9
 if hasattr(s,'max_threads'):s.max_threads=1
 ans=cb.DefaultSolver(sp.csc_matrix((d,d)),weight.ravel(),A,y,cone,s).solve()
 if str(ans.status)not in ['Solved','AlmostSolved']:raise ValueError(str(ans.status))
 z=np.array(ans.x).reshape(m,q);probs=z[:,0];assert probs.min()>0
 h=np.einsum('ei,abi->eab',z,B)/probs[:,None,None]
 violation=max(0,-h.min(),(h-h[:,:,-1:]).max())
 rho=max(.0001,4*K*violation);assert rho<.1
 h=(1-rho)*h+rho*plain(probs,K)[1];err=knoter(probs,h)
 return (probs,h),dict(err=err,mix=rho,gap=abs(ans.obj_val-ans.obj_val_dual),obj=ans.obj_val)
def pilot(x):
 t=perf_counter()
 I=sets(x.shape[1])
 match=assign(-((x[:,I[:,0]]-x[:,I[:,1]])**2).mean(0));tm=perf_counter()-t
 t=perf_counter();tri=triple(x);tt=perf_counter()-t
 t=perf_counter();sol,info=solve(statistics(x));tj=perf_counter()-t
 assert abs(tri@incidence(sets(x.shape[1],3))-.25).max()<1e-8
 v=evaluate(x,sol).mean()-x.var(1).mean()
 pen=.02*(sol[0]@((sol[1]-plain(sol[0])[1])**2).sum((1,2)))
 assert abs(v+pen-info['obj'])<1.e-5,(v,pen,info['obj'])
 return plain(match),sol,tri,dict(mt=tm*1.e3,tt=tt*1.e3,jt=tj*1.e3,**info)
def factor(x,c,k):
 X=x.reshape(len(x),-1,c);m=X.mean((1,2))[:,None,None]
 r=X.mean(2,keepdims=True)-m;s=X.mean(1,keepdims=True)-m;u=X-m-r-s
 V=lambda t:(t*t).mean((1,2))
 g=X.shape[1]
 return ((1-(k-1)/(g-1))*V(r)+(1-(k-1)/(c-1))*V(s)+(1+(k-1)/((g-1)*(c-1)))*V(u))/k
def eval3(x,p):
 I=sets(x.shape[1],3);return ((x[:,I].mean(2)-x.mean(1)[:,None])**2)@p
def audit(j):
 _,_,P=fetch(j);x=P[512:-1024];n=x.shape[1];N=len(x);l=identity(j)
 c=3 if j<24 else 4
 r2=evaluate(x,plain(meta(n,2,l['law'])));r3=eval3(x,meta(n,3,l['law']))
 assert max(abs(r2-factor(x,c,2)).max(),abs(r3-factor(x,c,3)).max())<1e-11
 out=[]
 for T in (32,128,256,512):
  train=x[:T];z=x[T:]
  m,o,t,rec=pilot(train);v=eval3(z,t)
  f=(24576-12*T-2*len(z))/len(z)
  assert 0<=f<=1
  for method,rule in [('match',m),('joint',o),('same',plain(o[0]))]:
   e=evaluate(z,rule)
   out.append(dict(**l,T=T,method=method,p2=e.mean(),p3=v.mean(),budget=((1-f)*e.mean()+f*v.mean())*len(z)/N,frac=f,uniform=x.var(1).mean()*5/11,meta=r2.mean(),metab=(r2+2*r3).mean()/3,**rec))
 return out
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3])
 put('audit'+str(i),[r for j in range(i,48,n)for r in audit(j)])
