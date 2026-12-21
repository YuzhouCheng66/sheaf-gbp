"""Exact conditional simulation of noisy reports with the template or slot index hidden."""
from prismcore import *
from prismtree import spins
from functools import lru_cache
@lru_cache(None)
def setup(d):
 z=spins(d)
 terms=[j for k in range(d+1)for j in itertools.combinations(range(d),k)]
 F=np.stack([z[:,I].prod(1)for I in terms],1)
 return z,F,np.array(list(map(len,terms)))
def raw(X,C,T):
 d=len(C);n=len(X);z,F,lens=setup(d)
 idx=(X[:,C].transpose(0,2,1)@(2**np.arange(d-1,-1,-1))).astype(int)
 y=2*X[:,T].mean(2)-1
 M=np.zeros((len(z),1+len(T)))
 np.add.at(M,idx.ravel(),np.c_[np.ones(n),y].repeat(d,axis=0))
 return M/(n*d)
def smooth(M,e):
 d=int(np.log2(len(M)));z,F,lens=setup(d)
 B=F@((F.T@M)*(e**lens)[:,None])/len(M)
 p=B[:,0];assert min(p)>0 and abs(p.sum()-1)<1.e-9
 y=B[:,1:]/p[:,None]
 assert abs(y).max()<=1+1.e-7
 return p,y
def fitpop(M):
 d=int(np.log2(len(M)));z,F,lens=setup(d)
 p=M[:,0];mu=p@z;v=z-mu;s=M[:,1:].sum(0);H=M[:,1:]-p[:,None]*s
 V=v.T@H;S=v.T@(p[:,None]*v)
 A=[]
 for k in [2,3]:
  vals=[]
  for I in itertools.combinations(range(d),k):
   a=v[:,I].prod(1)@H
   if k==3:
    i,j,l=I;a-=V[i]*S[j,l]+V[j]*S[i,l]+V[l]*S[i,j]
   vals.append(a)
  A.append(F[:,lens==k]@np.array(vals))
 def predict(e):
  p,y=smooth(M,e)
  Z=z-e*mu
  K=np.linalg.inv((1-e*e)*np.eye(d)+e*e*S)
  g=s+Z@(e*K@V)
  def orth(H):
   return H-p@H-Z@(K@(Z.T@(p[:,None]*H)))
  q=g+e**2*orth(A[0]);c=q+e**3*orth(A[1])
  assert abs(p@(y-g)).max()<1.e-8 and abs(Z.T@(p[:,None]*(y-g))).max()<1.e-8
  return p,y,g,q,c
 return predict
def run(z,X,C,T,j,seed):
 d=len(C);r=mass(X);K=shape(X);_,v=moments(X);H=K[np.ix_(C,C)]+np.diag(v[C]*(1.-1./d))
 Z=setup(d)[0];u=fitpop(raw(X,C,T));trained={}
 for e in [.1,.25,.5,.75,.95]:
  p,b,g,q,c=u(e)
  S=4*e*e*H+np.eye(d)*(1-e*e)
  sh=2*r[T]-1+(Z-e*(2*r[C]-1))@np.linalg.solve(S,4*e*K[np.ix_(C,T)])
  trained[e]=dict(gauss=g,full=b,quad=q,cubic=c,structured=sh,prior=2*r[T]-1+np.zeros_like(g))
 E=load(z,'eval')[0];t=fitpop(raw(E,C,T));n=len(E)
 idx=(E[:,C].transpose(0,2,1)@(2**np.arange(d-1,-1,-1))).astype(int)
 truth=2*E[:,T].mean(2)-1;out=[];diag=[]
 for e,models in trained.items():
  p,y,g,q,c=t(e);err=lambda a:float(p@np.mean((y-a)**2,1)/4)
  diag.append(dict(tag=z['tag'],rep=z['rep'],fold=j,eps=e,mean=err(p@y),gauss=err(g),quad=err(q),cubic=err(c)))
  _,F,lens=setup(d)
  def noise(M):return F@((F.T@M)*(e**lens)[:,None])/len(F)
  def risks(U):
   B=noise(np.c_[U,(U*U).mean(1)])[idx].mean(1)
   return (1+B[:,-1]-2*(B[:,:-1]*truth).mean(1))/4
  for method,pred0 in models.items():
   pred=pred0.clip(-1,1);L=risks(pred);a=risks(pred0)
   assert abs(L.mean()-(err(pred)+(1-p@np.square(y).mean(1))/4))<1.e-9
   if z['tag']=='llm':L=[L.mean()];a=[a.mean()]
   for i,(l,r0)in enumerate(zip(L,a)):out.append(dict(tag=z['tag'],rep=z['rep'],fold=j,task=i,eps=e,method=method,loss=l,raw=r0))
 return [out,diag]
if __name__=='__main__':dispatch(run,['probe','oracle'])
