from loom2image import *
from scipy.optimize import brentq,minimize,minimize_scalar
def minimax(lam,v,B):
 N=min(B,len(lam));a=v/lam[:N]
 U=np.r_[B,B+np.cumsum(a)[:-1]]-np.arange(N)*a
 m=int((U>1.e-10*B).sum());a=a[:m]
 e=np.cumsum(1/a)-np.arange(1,m+1)**2/(B+np.cumsum(a))
 # minimum-energy way to achieve each specified prefix guarantee
 def blocks(alpha,ret=False):
  start=0;lev=np.zeros(m);groups=0
  while start<m:
   h=a[start:]
   want=alpha*(e[start:]-(e[start-1]if start else 0))
   t0=0;last=0
   for j,y in enumerate(want):
    b=h[:j+1];cost=np.cumsum(1/b)-y
    T=np.min(np.where(cost>0,np.arange(1,len(b)+1)/np.maximum(cost,1.e-20),np.inf))
    if T>=t0:t0=T;last=j
   lev[start:start+last+1]=t0
   start+=last+1;groups+=1
  x=np.maximum(lev-a,0)
  if ret:return np.pad(x,(0,N-m)),np.pad((lev/lev[0])**2,(0,N-m)),groups
  return float(x.sum()-B)
 alpha=1. if blocks(1)<1.e-9 else brentq(blocks,.66,1.,xtol=2.e-13)
 x,w,groups=blocks(alpha,True)
 assert np.min(-np.diff(x),initial=0)>-1.e-7 and alpha>=.69481653
 assert abs(x.sum()-B)<1.e-6
 H=energy(lam,v,B,w)
 pr=np.r_[w[:-1]-w[1:],w[-1]]
 assert min(pr)>-1.e-8
 G=lam[:N]**2*x/(v+lam[:N]*x)
 D=np.pad(e*v,(0,N-m),mode='edge')
 delta=max(abs(value(lam,v,H,w)/(D@pr)-alpha),abs(np.min(G.cumsum()/D)-alpha))
 assert delta<1.e-6,(delta,alpha)
 return x,w,D,dict(alpha=alpha,groups=groups,m=m,residual=delta)
def check():
 rng=np.random.default_rng(77283);rows=[]
 for n in [2,3,5,8,12,16,32,64,128,256,512,1024]:
  def root(t):
   j=np.arange(1,n+1)
   return brentq(lambda d:np.sum(t*d/((1+(j-1)*t)*(1+j*t)-d))-1,0.,1.)
  res=minimize_scalar(lambda x:root(np.exp(x)),bounds=(-12,5),method='bounded')
  t=np.exp(res.x)
  for ix in range(15 if n<=64 else 1):
   lam=np.ones(n)/(n*t)if not ix else np.sort(np.exp(rng.uniform(-ix/3,ix/3,n)))[::-1]
   if n>64:
    j=np.arange(1,n+1)
    x=n*t*res.fun/((1+(j-1)*t)*(1+j*t)-res.fun)
    w=((n*t+x)/(n*t+x[0]))**2
    D=j*n/(n*t*(j*n*t+n))
    p=np.r_[w[:-1]-w[1:],w[-1]]
    residual=abs(value(lam,1.,energy(lam,1.,n,w),w)/(p@D)-res.fun)
    assert residual<1.e-7
    info=dict(alpha=res.fun,groups=n,m=n,residual=residual)
   else:x,w,D,info=minimax(lam,1.,n)
   cmp=np.nan
   if n<=16:
    def slack(u):return np.cumsum((lam*lam*u[:-1])/(1+lam*u[:-1]))/D-u[-1]
    z=minimize(lambda u:-u[-1],np.r_[np.ones(n),.2],method='SLSQP',constraints=[
      {'type':'ineq','fun':slack},{'type':'eq','fun':lambda u:u[:-1].sum()-n}],bounds=[(0.,n)]*n+[(0.,1.)],
      options=dict(ftol=1.e-11,maxiter=1000))
    cmp=-z.fun
    assert abs(cmp-info['alpha'])<1.e-5,(z.message,n,ix,cmp,info)
   assert info['alpha']>=res.fun-2.e-7
   rows.append(dict(dim=n,index=ix,isotropic=res.fun,t=t,convex=cmp,**info))
 return rows
if __name__=='__main__':save('opticcert',check())
