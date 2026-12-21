"""Predictors trained before accessing the current panel test block."""
from prismcore import *
from sklearn.covariance import oas
from scipy.special import expit,logsumexp,logit,softmax
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss
import time
from glassreg import cv
def encodefit(X,C,T,d,m):
 return X[:,C,:].mean(2),X[:,T,:].mean(2)
def logistic2(X):
 n,g,d=X.shape
 a,w=hermgauss(25);a=np.sqrt(2)*a[:,None];p0=mass(X);s=X.sum(2)
 def fn(t):
  v=a*t[:g]+t[g:]
  L=s@v.T-d*np.logaddexp(0.,v).sum(1)+np.log(w)
  z=logsumexp(L,1);q=np.exp(L-z[:,None])
  grad=expit(v)*(d*q.sum(0)[:,None])-q.T@s
  r=np.r_[(t[:g]-1)/.65,t[g:]/2.5]
  return -z.sum()+.5*r@r,np.r_[(a*grad).sum(0)+(t[:g]-1)/.65**2,grad.sum(0)+t[g:]/2.5**2]
 sol=minimize(fn,np.r_[np.ones(g),logit(p0)],jac=True,method='L-BFGS-B',bounds=[(.05,4.)]*g+[(None,None)]*g,options=dict(maxiter=450))
 assert sol.success,sol.message
 p=expit(a*sol.x[:g]+sol.x[g:]).clip(1.e-12,1.-1.e-12)
 return p,w/w.sum()
def armirt(p,w,C,T,m):
 A=logit(p[:,C]).T*m[:,None];b=np.log(w)+np.log1p(-p[:,C])@m;V=p[:,T].copy()
 return lambda x:softmax(x@A+b,axis=1)@V,A.nbytes+b.nbytes+V.nbytes
def irtdesign(p,w,C,T,L,d):
 q=w@p;K=(p-q).T@(w[:,None]*(p-q))
 return greedy(K,w@(p*(1-p)),C,T,L,d,True)
def greedy(K,v,C,T,L,d,infinite=False):
 # Prediction gain of each next trial in a moment model, retaining previous trials.
 D=K.copy() if infinite else K-np.diag(v/d)
 m=np.zeros(len(C),int)
 for j in range(L):
  w=(D[C][:,T]**2).sum(1)/(D[C,C]+v[C]).clip(1.e-12)
  l=np.where(m<d,w,-np.inf).argmax();g=C[l];m[l]+=1
  D-=np.outer(D[:,g],D[g])/(D[g,g]+v[g]+1.e-12)
 return m
def amort(X,C,T,m):
 # Form of E squared loss after independent randomized probes; no clipping.
 A=X[:,C].mean(2);B=X[:,T].mean(2);s=X[:,C].var(2,ddof=1)
 return A,B,s*(1/m-1/X.shape[2])
def af(W,b,clip=True):
 return (lambda x:(x@W+b).clip(0,1))if clip else (lambda x:x@W+b)
def augridge(X,C,T,m,rng):
 n,g,d=X.shape
 I=rng.random((n,16,len(C),d)).argsort(3).argsort(3)<m[None,None,:,None]
 a=(I*X[:,None,C,:]).sum(3)/m
 a=a.transpose(1,0,2).reshape(16*n,-1);b=np.tile(X[:,T].mean(2),(16,1))
 # Four folds by original question, retaining all augmentations.
 cvx=np.tile(np.arange(n)%4,16)
 loss=[];preds=[]
 for j in range(5):
  tr=cvx!=j;v=~tr
  u=a[tr].mean(0);z=b[tr].mean(0);s=a[tr].std(0).clip(.05)
  Q=(a[tr]-u)/s;I=np.eye(Q.shape[1])
  h=Q.T@Q/tr.sum();t=Q.T@(b[tr]-z)/tr.sum()
  W=np.stack([np.linalg.solve(h+lam*I,t)/s[:,None]for lam in 10.**np.arange(-4,3)])
  if j==4:break
  loss.append(np.square((((a[v]-u)@W)+z).clip(0,1)-b[v]).sum((1,2)))
 V=W[np.sum(loss,0).argmin()];return af(V,z-u@V),V.nbytes+z.nbytes
def level(X,C,T,m):
 x,y,n=amort(X,C,T,m);a=x.mean(1);v=a-a.mean()
 w=(v@y)/(v@v+n.sum()/len(C)**2+1.e-12)
 b=y.mean(0)-a.mean()*w
 return lambda x:(x.mean(1,keepdims=True)*w+b).clip(0,1),w.nbytes+b.nbytes
def pmf(X,C,T,m):
 # Isotropic low-rank Gaussian estimator on group rates. Select the penalty on inner folds.
 d=X.shape[2];trials=np.arange(len(X))%4;loss=[]
 for j in range(5):
  V=X[trials!=j];Y=X[trials==j]
  mu=mass(V);_,s=moments(V)
  a=V.mean(2);u,b,v=np.linalg.svd(a-a.mean(0),full_matrices=False)
  scale=np.sqrt(((a-a.mean(0))**2).mean())*(np.sqrt(len(a))+np.sqrt(a.shape[1]))
  grid=[];L=[]
  for lam in [.05,.125,.25,.5,.75,1.,1.25]:
   r=max(1.e-7,lam*scale);K=((v[:8].T*(b[:8]-r).clip(0))@v[:8]+r*np.eye(a.shape[1]))/np.sqrt(len(a))
   # Align the low-rank covariance trace to the empirical one in rate units.
   K*=max(1.e-7,a.var(0).sum())/np.trace(K)
   grid.append(K)
   if j!=4:
    W=pred(K,s,C,T,d,m)
    x,y,n=amort(Y,C,T,m)
    L.append(np.sum(((x-mu[C])@W+mu[T]-y)**2)+np.sum(n@(W*W)))
  if j!=4:loss.append(L)
 return grid[np.sum(loss,0).argmin()]
def fact(X,K,v,C,T,mu,m):
 d=X.shape[2];W=pred(K,v,C,T,d,m);b=mu[T]-mu[C]@W
 keep=m>0;J=C[keep]
 x,y,n=amort(X,J,T,m[keep]);x=x.mean(1);y=y.mean(1)
 a=(x-x.mean())@(y-y.mean())/(((x-x.mean())**2).sum()+n.sum()/len(J)**2+1.e-12)
 shift=y.mean()-a*x.mean()
 def fn(x):
  z=(x@W+b).clip(0,1)
  return (z+(a*x[:,keep].mean(1,keepdims=True)+shift).clip(0,1)-z.mean(1,keepdims=True)).clip(0,1)
 return fn,W.nbytes+b.nbytes+16
def est(X,C,T,h,rng):
 G=len(C);d=X.shape[2];mu=h['mu'];v=h['v'];M=h['m']
 S=np.full(G,M);L=sum(S);out={}
 start=time.perf_counter
 def mk(n,m,fn,ms):
  f,b=fn;out[n]=(m.copy(),f,b,ms)
 def compute(n,m,fun):
  t=start();fn=fun();mk(n,m,fn,start()-t)
 def simple(K,m):
  W=pred(K,v,C,T,d,m);b=mu[T]-mu[C]@W
  return af(W,b),W.nbytes+b.nbytes
 def fixed(W):
  b=mu[T]-mu[C]@W
  return af(W,b),W.nbytes+b.nbytes
 compute('focus',S,lambda:simple(shape(X),S))
 compute('bounded',S,lambda:fixed(h['W']))
 compute('gauss',S,lambda:simple(moments(X)[0],S))
 compute('oas',S,lambda:simple(oas(X.mean(2))[0],S))
 compute('total',S,lambda:level(X,C,T,S))
 compute('ridge',S,lambda:augridge(X,C,T,S,rng))
 t=start();K=pmf(X,C,T,S);fn=fact(X,K,v,C,T,mu,S);dt=start()-t
 mk('pmf',S,fn,dt)
 t=start();m=greedy(K,v,C,T,L,d);fn=fact(X,K,v,C,T,mu,m)
 mk('pmffree',m,fn,dt+start()-t)
 t=start();p,w=logistic2(X);fn=armirt(p,w,C,T,S);dt=start()-t
 mk('irt',S,fn,dt)
 t=start();m=irtdesign(p,w,C,T,L,d);fn=armirt(p,w,C,T,m)
 mk('irtfree',m,fn,dt+start()-t)
 for tag,K in [('focusfree',h['K']),('gaussfree',moments(X)[0]),('oasfree',oas(X.mean(2))[0])]:
  t=start();m=greedy(K,v,C,T,L,d);fn=simple(K,m);mk(tag,m,fn,start()-t)
 def select(k):
  # Same total observation count as independent spread.
  best=-1
  for sub in itertools.combinations(range(G),k):
   u=np.zeros(G,int);u[list(sub)]=L//k
   W=pred(h['K'],v,C,T,d,u)
   val=np.sum(h['K'][C][:,T]*W)
   if val>best:best=val;m=u
  return m
 m=select(G//2);compute('concentrate',m,lambda:simple(h['K'],m))
 pr=h['pr'];rev=h['rev']
 for n,m in [('bal',np.full(G,3)),('train',pr),('reverse',rev)]:
  compute(n,m,lambda:simple(h['K'],m))
  compute(n+'fixed',m,lambda:fixed(h['U']))
 return out
