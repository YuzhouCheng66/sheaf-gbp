"""Finite sample checks for a training-independent population, Gaussian digital tests and delay costs."""
from loom2validate2 import *
def intervals(tag):
 te,mu,l,U=data(tag);D=len(mu);B=64;n=len(te);v=l[0];a=l[:64]
 X=te-mu;Y=(X@U[:,:64])**2
 eps=0.05/(4*(2*64+1));z=np.log(1/eps)/n
 estimate=X.mean(0)
 bias=(np.linalg.norm(estimate)/np.sqrt(D)+(0.5+np.sqrt(np.log(1/eps)/2))/np.sqrt(n))**2
 M=X.T@X/n;evals=np.linalg.eigvalsh(M)[::-1][:64]
 x,w,E,cert=minimax(l,v,B)
 raw=(1-(v/(v+a*x))**2)
 signal=(Y*raw).cumsum(1)/D;expected=(a*raw).cumsum()/D
 noise=np.cumsum(v*x*(a/(v+a*x))**2)/D
 H=-np.maximum(1.e-6,expected*3)
 ll=H+np.exp(np.log(signal-H).mean(0)-z)
 den=np.array([value(evals,v,energy(evals,v,64,(np.arange(64)<=j).astype(float)),(np.arange(64)<=j).astype(float))/D for j in range(64)])
 denom=(np.sqrt(z)+np.sqrt(z+den))**2
 lower=ll-noise-bias
 assert np.all(np.isfinite(lower))
 # independent conditional lower certificate, and analytic bound for Gaussian test at any transmitted rate
 rows=[]
 for j in range(64):
  rows.append(dict(kind=tag,k=j+1,trainfrac=cert['alpha'],sample=signal[:,j].mean()-noise[j]-np.mean(estimate**2),signal=ll[j],pen=noise[j],bias=bias,LB=lower[j],
    ref=den[j],UB=denom[j],ratio=lower[j]/denom[j] if lower[j]>0 else np.nan,delta=eps))
 return rows
def digital():
 # Gaussian mean interpretation, exact binary sign on each of r coordinates,
 # exact Shannon value by reverse filling, compared against a numerical continuous optimum.
 from scipy.optimize import minimize
 out=[]
 for i in [2,4,8,16]:
  for label,lam in [('flat',np.ones(i)),('decay',1/np.arange(1,i+1)**.5),('step',np.r_[np.full(i//2,1.),np.full(i//2,.08)])]:
   B=i;v=np.sqrt(i);h,_,E,cert=minimax(lam,v,B)
   reward=lambda x:lam*lam*x/(v+lam*x)
   g=reward(h)
   for r in [1,i//2,i]:
    factor=2/np.pi
    out.append(dict(dim=i,shape=label,law='signs',bits=r,value=factor*g[:r].sum(),ref=factor*E[r-1],relative=g[:r].sum()/E[r-1],alpha=cert['alpha']))
   # exact 1-bit Gaussian value also attained by the first sign
   for b in [1.,4.,16.,64.]:
    def gain(z):
     s=np.sort(z[z>1.e-13])[::-1]
     a=np.exp((np.log(s).cumsum()-2*b*np.log(2))/np.arange(1,len(s)+1))
     j=np.where(a<=s)[0][-1]
     return np.maximum(z-a[j],0).sum()
    candidates=[]
    for k in range(1,i+1):
     design=energy(lam,v,B,(np.arange(i)<k).astype(float))
     r=minimize(lambda z:-gain(reward(z)),design,method='SLSQP',bounds=[(0,B)]*i,constraints=[dict(type='eq',fun=lambda z:z.sum()-B)],options={'ftol':1e-11,'maxiter':500})
     if r.success:candidates.append(-r.fun)
     candidates+=[gain(reward(design))]
    best=max([gain(g)]+candidates)
    assert gain(g)>=best*cert['alpha']-1.e-6
    out.append(dict(dim=i,shape=label,law='shannon_search',bits=b,value=gain(g),ref=best,relative=gain(g)/best,alpha=cert['alpha']))
 return out
if __name__=='__main__':
 i=int(sys.argv[1]);save('conf'+str(i),intervals(['mnist','fashion','kmnist','cifar'][i]))
 if i==0:save('digital',digital())
