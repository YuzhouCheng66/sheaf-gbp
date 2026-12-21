from branchbase import sys,put
from branchspectral import *
from scipy.optimize import brentq
rows=[]
for d in [4,16,64,256,1024,4096,65536,1048576]:
 t=d**(-.5);q=1+t*np.arange(d+1)
 delta=1/(q[1:]*q[:-1])
 f=lambda a:t*np.sum(a*delta/(1-a*delta))-1
 a=brentq(f,.6,.999999999,xtol=1e-14);u=a*delta;x=t*u/(1-u)
 G=np.cumsum(x/(t+x));ref=np.arange(1,d+1)/q[1:]
 assert abs(x.sum()-1)<1e-9 and max(abs(G/ref-a))<1e-9
 err=mc=sd=gap=np.nan
 if d<=256:
  F=schur(np.diag(np.sqrt(x)),np.ones(d)/d)
  err=np.linalg.norm(F@F.T-np.diag(x))
  rng=np.random.default_rng(94756+d);N=8192
  Y=rng.normal(size=(d,N))/np.sqrt(t)
  h=F@(F.T@Y+rng.normal(size=(d,N)))
  pred=h/(t+x[:,None])
  gains=np.cumsum((2*Y-pred)*pred,axis=0)*t/ref[:,None]
  mc=np.max(abs(gains.mean(1)-a));sd=np.max(abs(gains.mean(1)-a)*np.sqrt(N)/gains.std(1))
  if d<=16:
   z,_=fit(np.ones(d)/d,np.repeat(1/t,d))
   assert z['lower']<a+1e-7 and z['upper']>a-1e-7
   gap=z['upper']-z['lower']
 rows.append(dict(d=d,frac=a,full=(1+t)/(1+d*t),err=err,simulation=mc,z=sd,gap=gap))
put('limit0',rows)
