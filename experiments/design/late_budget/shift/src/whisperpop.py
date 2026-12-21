from whisperbase import *
from scipy.special import ndtr,roots_hermitenorm
from itertools import combinations,product
from functools import lru_cache
def one(x,p,q=4):
 # Exact weighted monotone segmentation on a line.
 order=np.argsort(x);n=len(x);q=min(n,q)
 y=x[order];a=p[order]
 P=np.r_[0.,np.cumsum(a)];V=np.r_[0.,np.cumsum(a*y)]
 num=V[None,:]-V[:,None];den=P[None,:]-P[:,None]
 vals=num*num/np.maximum(den,1e-300)
 vals[np.tril_indices(n+1)]=-np.inf
 back=[];t=np.full(n+1,-np.inf);t[0]=0
 for j in range(q):
  cost=t[:,None]+vals
  back.append(cost.argmax(0));t=cost.max(0)
 labels=np.zeros(n,int);h=n
 for j in reversed(range(q)):
  i=back[j][h];labels[order[i:h]]=j;h=i
 assert h==0
 return labels
def serial(x,p):
 idx=np.flatnonzero(p>1e-18)
 if x.shape[1]==1:lab=one(x[idx,0],p[idx])
 else:lab,_=km(x[idx],p[idx],np.random.default_rng(241),24)
 M=np.zeros(len(x),int);M[idx]=lab
 return M
def root(x,p,seed):
 groups=[np.flatnonzero(p>1e-20)];digits=np.zeros((len(p),4),int);pred=np.zeros((4,len(p),x.shape[1]))
 rng=np.random.default_rng(seed)
 for k in range(4):
  out=[]
  for g in groups:
   lab=one(x[g,0],p[g]) if x.shape[1]==1 else km(x[g],p[g],rng,12 if not k else 4)[0]
   digits[g,k]=lab
   for j in np.unique(lab):
    u=g[lab==j];pred[k,u]=p[u]@x[u]/p[u].sum();out.append(u)
  groups=out
 return digits,pred
@lru_cache(None)
def gauss(L,t,N):
 # For L=0 return the null scores through a separate exact Gaussian derivative.
 z,w=roots_hermitenorm(N);w/=w.sum();v=z*np.sqrt(L)
 edges=np.array([-np.inf,-t,0,t,np.inf])
 leaf=np.diff(ndtr(edges-v[:,None]),axis=1)
 phi=np.exp(-edges**2*.5)/np.sqrt(2*np.pi)
 score=-np.diff(phi)/leaf[N//2]
 probs=(leaf[:,:,None]*leaf[:,None,:]).reshape(N,16)
 per=(score[:,None]+score[None,:]).ravel()
 pairp=w@probs
 pairx=(w*v)@probs/pairp if L else per
 return w,v,probs,pairp,pairx
def dists(L,t,N,table):
 w,v,prob,p,x=gauss(L,t,N);E=np.eye(4)[table]
 h=prob@E;u=p@E
 return w,v,h,((p*x)@E)/np.maximum(u,1e-15)
def group(L,t,N,table,count):
 w,v,h,u=dists(L,t,N,table)
 H=h;T=u
 for j in range(count-1):
  H=(H[:,:,None]*h[:,None,:]).reshape(len(w),-1)
  T=(T[:,None]+u[None,:]).ravel()
 p=w@H;x=(w*v)@H/np.maximum(p,1e-300) if L else T
 return p,x
def laws(L,t,N,table,groups):
 p=np.ones(1);x=np.empty((1,0))
 for a in groups:
  u,v=group(L,t,N,table,a)
  x=np.column_stack([np.repeat(x,len(v),axis=0),np.tile(v,len(p))])
  p=np.kron(p,u)
 assert len(p)==256 and abs(p.sum()-1)<1e-10
 return p,x
def gain(p,x,pred):
 return np.sum((2*x-pred)*pred*p[None,:,None],axis=(1,2))
def design(L,t,N,table,groups,seed=241):
 p,x=laws(L,t,N,table,groups)
 digits,pred=root(x,p,seed)
 return gain(p,x,pred),digits,pred
def local(L,t,N):
 w,v,prob,p,x=gauss(L,t,N)
 return one(x,p)
def deploy(v,t,table,groups,pred):
 ids=np.repeat(np.arange(len(groups)),2*np.array(groups))
 x=v[:,np.arange(8),ids]
 leaf=np.searchsorted([-t,0,t],x)
 a=table[4*leaf[:,::2]+leaf[:,1::2]]
 return pred[:,key(a)]
