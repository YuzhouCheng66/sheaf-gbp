"""Prospective panel estimators. Only training observations and an item mask enter this module."""
import numpy as np, time, itertools
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
from sklearn.covariance import oas
from numpy.polynomial.hermite import hermgauss
from pathlib import Path
clock=time.perf_counter
P=Path('private/form')
R=Path('results/shift')
def star(Y,key):
 n,p=Y.shape;g=p//10
 mu=(Y.sum(0)+1)/(n+2);v=mu*(1-mu);sd=np.sqrt(v)
 X=(Y-Y.mean(0))*key
 X/=np.maximum(1.e-8,np.linalg.norm(X,axis=0))
 X=X.reshape(n,g,10).transpose(1,2,0)
 C=X@X.transpose(0,2,1)
 M=(C.sum(2)-np.diagonal(C,axis1=1,axis2=2))/9
 r=M.mean(1,keepdims=True).clip(.02,.75)
 a=np.sqrt(r);u=(a+1.125*(M-r)/a).clip(.05,.94)
 t=n/(n+128.)
 b=((1-t)*a+t*u).ravel()
 return mu,v,key*sd*b,key*sd*np.repeat(a[:,0],10),M.ravel()
def cov(a,v):
 groups=np.arange(len(a))//10
 return (groups[:,None]==groups)*np.outer(a,a)+np.diag(v-a*a)
def information(a,v):
 return a*a/(v-a*a)
def select_star(a,v,C,T,limit,mode='trace'):
 # Sort within each group. Concavity gives globally decreasing marginal values per group.
 g=len(C)//5;q=information(a,v);ids=C.reshape(g,5);zz=a[T].reshape(g,5)
 ids=np.take_along_axis(ids,np.argsort(-q[ids],axis=1,kind='stable'),axis=1)
 s=q[ids].cumsum(1);f=s/(1+s)
 u=(zz**2).sum(1)[:,None]*f if mode=='trace' else abs(zz).sum(1)[:,None]*np.sqrt(f)
 delta=np.diff(u,axis=1,prepend=np.zeros((g,1)))
 assert np.max(np.diff(delta,axis=1))<1e-10
 order=np.lexsort((ids.ravel(),-delta.ravel()))
 return ids.ravel()[order[:limit]]
def lin(a,v,mu,A,T):
 q=information(a,v);g=len(a)//10
 s=np.bincount(A//10,weights=q[A],minlength=g)
 # The column of a query applies to its own group only.
 B=np.outer((a/(v-a*a))[A],a[T]/(1+s[T//10]))*(A[:,None]//10==T//10)
 return B,mu[T]-mu[A]@B
def dense(C,mu,A,T):
 B=np.linalg.solve(C[np.ix_(A,A)],C[np.ix_(A,T)])
 return B,mu[T]-mu[A]@B
def design(K,C,T,limit):
 # Target-weighted A-optimality via rank-one conditional covariance downdate.
 H=K.copy();used=np.zeros(len(C),bool);seq=[]
 for _ in range(limit):
  score=np.square(H[np.ix_(C,T)]).sum(1)/np.maximum(H[C,C],1.e-14)
  score[used]=-np.inf;j=int(score.argmax());used[j]=True;i=C[j];seq.append(i)
  H-=np.outer(H[:,i],H[:,i])/H[i,i]
 return np.array(seq)
def ppca(Y,g):
 U=Y-Y.mean(0);s,e=np.linalg.eigh(U.T@U/len(Y))
 noise=max(.001,s[:-g].mean())
 W=e[:,-g:]*np.sqrt((s[-g:]-noise).clip(0))
 return W,noise,W@W.T+np.eye(Y.shape[1])*noise
def active(W,d,C,limit,mode):
 K=np.eye(W.shape[1]);used=np.zeros(len(C),bool);seq=[]
 for _ in range(limit):
  V=W[C]@K;norm=(W[C]*V).sum(1)
  value=(V*V).sum(1)/(d+norm) if mode=='a' else norm.copy()
  value[used]=-np.inf;j=int(value.argmax());used[j]=True;seq.append(C[j])
  K-=np.outer(V[j],V[j])/(d+norm[j])
 return np.array(seq)
def pooled(Y,key,A,T):
 # Domain mean with an independently fitted slope and intercept per target.
 mu=Y.mean(0);D=(A[:,None]//10==T//10)*key[A,None]
 D/=np.maximum(1.,abs(D).sum(0))
 H=(Y[:,A]-mu[A])@D
 gain=(H*(Y[:,T]-mu[T])).sum(0)/np.maximum((H*H).sum(0),1e-10)
 B=D*gain
 return B,mu[T]-mu[A]@B
def ridge(X,Y,A,T):
 U=X[:,A];mu=U.mean(0);s=U.std(0).clip(.01);U=(U-mu)/s
 B=np.linalg.solve(U.T@U+max(4.,len(U)*.1)*np.eye(len(A)),U.T@(Y[:,T]-Y[:,T].mean(0)))/s[:,None]
 return B,Y[:,T].mean(0)-mu@B
def logistic(Y,A,T):
 X=Y[:,A];m=X.mean(0);X=np.column_stack([X-m,np.ones(len(Y))]);D=Y[:,T].copy()
 def cost(z):
  B=z.reshape(X.shape[1],-1);V=X@B;reg=B.copy();reg[-1]*=.1
  return np.sum(np.logaddexp(0,V)-D*V)+np.sum(B*reg), (X.T@(expit(V)-D)+2*reg).ravel()
 fit=minimize(cost,np.zeros(X.shape[1]*len(T)),jac=True,method='L-BFGS-B',options={'maxiter':200,'ftol':1.e-9})
 assert fit.success,fit.message
 B=fit.x.reshape(X.shape[1],-1)
 return B[:-1],B[-1]-m@B[:-1]
def irt(Y,key):
 # Independent 2PL per ten-item group. Compress identical responses without changing the likelihood.
 x,w=hermgauss(25);x*=np.sqrt(2);w/=np.sqrt(np.pi);lw=np.log(w)
 probs=[];status=[]
 for start in range(0,Y.shape[1],10):
  end=start+10;d=key[start:end]
  data,num=np.unique(Y[:,start:end],axis=0,return_counts=True)
  mu=(Y[:,start:end].sum(0)+1)/(len(Y)+2)
  def f(t):
   V=x[:,None]*(d*t[:10])+t[10:]
   L=data@V.T-np.logaddexp(0.,V).sum(1)+lw
   a=logsumexp(L,axis=1)
   W=np.exp(L-a[:,None])*num[:,None]
   G=expit(V)*W.sum(0)[:,None]-W.T@data
   reg=np.r_[(t[:10]-1)/.65,t[10:]/2.5]
   grad=np.r_[d*(x@G)+(t[:10]-1)/(.65**2),G.sum(0)+t[10:]/6.25]
   return -a@num+.5*(reg@reg),grad
  init=np.r_[np.ones(10),np.log(mu/(1-mu))]
  fit=minimize(f,init,jac=True,bounds=[(.05,4.)]*10+[(None,None)]*10,method='L-BFGS-B',options={'maxiter':300,'ftol':1.e-11,'maxls':60})
  assert fit.success,(start,fit.message)
  probs.append(expit(x[:,None]*(d*fit.x[:10])+fit.x[10:]))
  status.append(fit.nit)
 return np.hstack(probs),w,max(status)
def irtpost(prob,w,A,T):
 v=np.arange(2**len(A))[:,None];states=(v>>np.arange(len(A)))&1
 P=prob[:,A].clip(1e-14,1-1e-14)
 W=np.exp(states@np.log(P).T+(1-states)@np.log1p(-P).T)*w
 mass=W.sum(1);pred=(W@prob[:,T])/mass[:,None]
 assert abs(mass.sum()-1.)<1.e-10
 return pred,float(mass@((pred-w@prob[:,T])**2).sum(1))
def irtdesign(prob,w,C,T,limit):
 D={0:(0.,())}
 for ids,tg in zip(C.reshape(-1,5),T.reshape(-1,5)):
  sub=[]
  for k in range(6):
   options=[(irtpost(prob,w,list(S),tg)[1],S) for S in itertools.combinations(ids,k)]
   sub.append(max(options,key=lambda z:z[0]))
  new={}
  for old,(val,A) in D.items():
   for k,(inc,S) in enumerate(sub):
    if old+k<=limit and (old+k not in new or val+inc>new[old+k][0]):new[old+k]=(val+inc,A+S)
  D=new
 return {k:np.array(v[1],dtype=int) for k,v in D.items()}
def lut(prob,w,A,T):
 g=len(T)//5;table=np.zeros((g,32,5));B=np.zeros((len(A),g))
 for h,tg in enumerate(T.reshape(-1,5)):
  js=np.flatnonzero(A//10==h);B[js,h]=2**np.arange(len(js))
  pp,_=irtpost(prob,w,A[js],tg);table[h,:len(pp)]=pp
 return B,table
def infer(method,X,B,b):
 if method=='irt':
  J=(X@B).astype('i4')
  return b[np.arange(len(b)),J].reshape(len(X),-1)
 A=X@B+b
 return expit(A) if method=='logit' else A
def groupsort(q,C):
 ids=C.reshape(-1,5)
 return np.take_along_axis(ids,np.argsort(-q[ids],axis=1,kind='stable'),axis=1).T.ravel()
def hybrid(S,A,Y):
 # shrink toward the fitted keyed star. Estimate intensity from the off-group sample scatter.
 n,p=Y.shape;U=Y-Y.mean(0);B=U*U
 mask=np.arange(p)[:,None]//10!=np.arange(p)//10
 var=(B.T@B/n-S*S).clip(0.)
 contrast=(S[mask]**2).sum()
 weight=np.clip(1.-var[mask].sum()/(n*max(contrast,1.e-12)),0.,.99)
 return (1.-weight)*A+weight*S,weight
