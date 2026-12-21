from scipy.special import gammaln,logsumexp
from crownfit import save
import itertools,numpy as np
def run(m,ratio):
 n=m//2;t=np.array([1.,ratio])/np.sqrt(n*(1+ratio**2));r=t*t
 u=n*r.sum();v=1+n*np.sum(r/(1-r))
 B=1+3*u+1.5*u*u+u**3/6
 a=np.prod(1-r)**(n/2)
 e3=(u**3-3*u*n*(r*r).sum()+2*n*(r**3).sum())/6
 lo=4*e3/B/v**2;hi=4*(m+1)*max(r)**3/a/v**2
 h=np.array([-1.,1.]);p=(1+t*h[:,None])/2
 i=np.indices((n+1,n+1)).reshape(2,-1).T
 log=(gammaln(n+1)-gammaln(i+1)-gammaln(n-i+1)).sum(1)[:,None]+i@np.log(p.T)+(n-i)@np.log1p(-p.T)-np.log(2)
 w=logsumexp(log,axis=1);q=np.exp(w);q/=q.sum()
 f=np.exp(log-w[:,None])@h
 x=2*i-n;g=x@(t/(1-r))/v
 R=f-g;total=q@(R**2)
 def score(beta):
  M=x@beta;H=(M**3-3*n*(beta*beta).sum()*M+2*x@(beta**3))/6
  y=H-x@np.linalg.solve((x.T*q)@x,(x.T*q)@H)
  return ((q*R)@y)**2/(q@(y*y))
 good=score(t);naive=score(np.ones(2)/np.sqrt(m))
 assert good>=lo-1.e-9 and total>=good-1.e-9 and abs(u-1)<1.e-10 and max(r)<.5
 return dict(m=m,ratio=ratio,total=total,affine=q@(g*g),weighted=good,naive=naive,lower=lo,sparsemax=hi,fraction=good/total,upper=hi/total)
if __name__=='__main__':
 save('grow',[run(2**k,t)for k,t in itertools.product(range(3,11),[1,2,4])])
