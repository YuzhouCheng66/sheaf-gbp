"""Learn and use tied cross-facet correlations. No test data here."""
from formmodels import *
import ctypes as ct
P=Path('private/facet')
G=24
lib=ct.CDLL(str(P/'plan.so'))
def invoke(fn,args,arrays,k):
 ans=np.empty(k,np.int32);gains=np.empty(k)
 ar=[np.ascontiguousarray(a,dtype='i4' if i<2 else 'f8') for i,a in enumerate(arrays)]
 assert fn(*args,*[ct.c_void_p(x.ctypes.data) for x in [*ar,ans,gains]])==0
 return ans,gains
def fullseq(K,C,T,k):
 return invoke(lib.direct,[len(K),len(C),len(T),k],[C,T,K],k)
def smallseq(info,C,T,k):
 a,d,B,M=info;r=B.shape[1]
 assert len(C)==len(T)==len(a)//2 and M.shape==(G*r,G*r)
 return invoke(lib.reduced,[G,len(a)//G,r,k],[C,T,a,d,B,M],k)
def location(Y):
 n=len(Y)
 if Y.max()<=1:
  mu=(Y.sum(0)+1)/(n+2);return mu,mu*(1-mu)
 mu=(Y.sum(0)+6)/(n+2)
 return mu,(np.square(Y).sum(0)+22)/(n+2)-mu**2
def local(Y,key,equal=False):
 n,p=Y.shape;m=p//G;mu,v=location(Y)
 X=(Y-Y.mean(0))*key
 X/=np.maximum(1.e-8,np.linalg.norm(X,axis=0))
 X=X.reshape(n,G,m).transpose(1,2,0)
 H=X@X.transpose(0,2,1)
 M=(H.sum(2)-np.diagonal(H,axis1=1,axis2=2))/(m-1)
 r=M.mean(1,keepdims=True).clip(.02,.75)
 a=np.sqrt(r);u=(a+(m-1)/(m-2)*(M-r)/a).clip(.05,.94)
 t=0. if equal else n/(n+128.)
 b=((1-t)*a+t*u).ravel()
 a=key*np.sqrt(v)*b
 return mu,a,v-a*a,M.ravel()
def block(B):
 r=B.shape[1];D=np.zeros((len(B),G*r))
 D.reshape(G,-1,G,r)[np.arange(G),:,np.arange(G),:]=B.reshape(G,-1,r)
 return D
def materialize(info):
 a,d,B,M=info;L=block(B);F=block(a[:,None])
 return np.diag(d)+F@F.T+L@M@L.T
def compressed(info,A,T):
 a,d,B,M=info;F=block(a[:,None]);L=block(B)
 X=F[A]/d[A,None];X/=1+(X*F[A]).sum(0)
 Z=L[A]/d[A,None]-X@(F[A].T@(L[A]/d[A,None]))
 H=np.linalg.solve(np.eye(len(M))+M@(L[A].T@Z),M)
 return X@F[T].T+Z@H@(L[T]-F[T]@(X.T@L[A])).T
def normblock(Z,r,ridge):
 H=Z.T@Z/len(Z)+np.eye(G*r)*ridge
 W=np.linalg.inv(np.linalg.cholesky(H.reshape(G,r,G,r)[np.arange(G),:,np.arange(G),:]))
 return block(W.reshape(G*r,r))
def estimate(V,cls,r):
 n,dim=V.shape
 v=(cls[:,None]*r+np.arange(r)).ravel()
 allowed=np.arange(dim)[:,None]//r!=np.arange(dim)//r
 ix=(v[:,None]*dim+v[None,:])[allowed]
 ix=np.unique(ix,return_inverse=True)[1].ravel()
 def project(H):
  U=np.zeros_like(H);U[allowed]=(np.bincount(ix,H[allowed])/np.bincount(ix))[ix]
  return U
 H=(V.T@V/n)*allowed;avg=project(H);E=H-avg;s=(E*E).sum()
 # Exact sum of squared residual norms without an n x R x R tensor.
 X=V*V;tot=((X.T@X)*allowed).sum()
 F=np.eye(dim)[v].T;D=V@F.T
 S=V.reshape(n,G,r);intra=np.einsum('ngi,ngj->ngij',S,S).reshape(n,G,r*r)
 groups=np.eye(int(cls.max())+1)[cls]
 within=(intra.transpose(0,2,1)@groups).transpose(0,2,1).reshape(n,-1,r,r)
 # Pair sums within each class pair and channel pair.
 U=D[:,:within.shape[1]*r]
 A=U[:,:,None]*U[:,None,:]
 for i in range(within.shape[1]):
  sl=slice(r*i,(i+1)*r);A[:,sl,sl]-=within[:,i]
 weight=F@allowed.astype(float)@F.T;weight=weight[:A.shape[1],:A.shape[1]]
 proj=((A*A).sum(0)/weight.clip(1)).sum()
 noise=max(0.,(tot-proj-n*s)/(n*(n-1)))
 w=float(np.clip(1-noise/max(1.e-14,s),0,1))
 return avg,E,s,noise,w
def shared(Y,key,kind):
 mu,a,d,_=local(Y,key,kind=='uniform')
 n,p=Y.shape;m=p//G
 r=1 if kind in ('first','corr','glue') else 2
 V=(a/d).reshape(G,m,1)
 drop=np.zeros(G,bool)
 if r==2:
  drop=abs(key.reshape(G,m).sum(1))==m
  if kind=='oldtwo':
   drop[:]=False
  V=np.concatenate((V,np.ones_like(V)),axis=2)
  V[drop,:,1]=0.
 def apply(V):
  t=a.reshape(G,m,1)
  return d.reshape(G,m,1)*V+t*(t.transpose(0,2,1)@V)
 if kind=='oldtwo':V[np.linalg.cond(V)>1e5,:,1]=np.arange(m)%2
 D=V.transpose(0,2,1)@apply(V)
 if r==2:D[drop,1,1]=1.
 W=V@np.linalg.inv(np.linalg.cholesky(D)).transpose(0,2,1)
 B=apply(W).reshape(p,r);U=block(W.reshape(p,r));I=np.eye(G*r)
 Z=(Y-Y.mean(0))@U
 stats=dict(w=0.,energy=0.,noise=0.,ports=G*r-int(drop.sum()))
 if kind in ('corr','glue','oldtwo','oas2'):
  Z/=Z.std(0).clip(1e-8)
  C,h=oas(Z);C+=I*1e-7
  W=block(np.linalg.inv(np.linalg.cholesky(C.reshape(G,r,G,r)[np.arange(G),:,np.arange(G),:])).reshape(G*r,r))
  M=W@C@W.T-I
  if kind=='corr':B=a[:,None]
  stats['w']=h
  return mu,(a,d,B,M),stats,None
 L=normblock(Z,r,1.e-4);Uhat=U@L.T;V=Z@L.T
 cls=np.arange(G)//4
 if kind=='random':cls=np.random.default_rng(805706).permutation(cls)
 if kind!='padded' and r==2:cls=np.unique(2*cls+drop,return_inverse=True)[1]
 avg,E,s,noise,w=estimate(V,cls,r)
 if kind=='priorart':w=np.clip(1.-(n-1)*noise/(n*max(1e-14,s)),0.,1.)
 if kind=='thornton':
  # Keep individual diagonal block variability in the projection variance.
  F=V.reshape(n,G,r);D=np.einsum('ngi,ngj->ngij',F,F)
  groups=np.eye(int(cls.max())+1)[cls]
  Q=np.eye(G)-(groups/groups.sum(0))@groups.T
  Z=np.einsum('gh,nhij->ngij',Q,D)
  extra=np.sum((Z-Z.mean(0))**2)
  w=np.clip(1.-(n*(n-1)*noise+extra)/(n*n*max(1.e-14,s)),0.,1.)
 if kind=='common':w=0.
 if kind=='raw':w=1.
 M=.98*(avg+w*E)
 if kind=='decouple':M*=np.arange(G*r)[:,None]%r==np.arange(G*r)%r
 stats.update(w=w,energy=s,noise=noise)
 return mu,(a,d,B,M),stats,(Uhat,Y.mean(0),E,V,cls)
