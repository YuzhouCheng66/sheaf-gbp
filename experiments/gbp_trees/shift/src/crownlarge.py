"""Two-copy product bound for an exchangeable star. Production bound receives no count array."""
from crownfit import save
import numpy as np,math,time
from scipy.special import gammaln,logsumexp
hubs=np.array([-1.,1.]);coef=np.array([[math.comb(a,b) for b in range(7)]for a in range(7)])
idx=np.arange(4);gram=idx[:,None]+idx[None,:]
def moments(n,v):
 # Moments of S/sqrt(n) by raw moment recursion for iid ±1 summands
 # with weights v (row-sums need not be one).
 step=(v@(hubs[:,None]/np.sqrt(n))**np.arange(7))
 a,b=np.indices((7,7));mat=coef[None]*step[:,np.maximum(0,a-b)]
 u=np.zeros((len(v),7,1));u[:,0,0]=1.
 for j in range(n):u=mat@u
 return u[:,:,0]
def calc(m,mu,e):
 a=.7*e;p=(1+mu*hubs)/2
 v=(1+a*hubs[:,None]*hubs[None,:])/2
 s=moments(m,v);G=(p@s)[gram];b=((p*hubs)@s)[:4]
 f=np.linalg.solve(G,b);g=np.r_[np.linalg.solve(G[:2,:2],b[:2]),0.,0.]
 energy=(f-g)@G@(f-g)
 ell=math.sqrt(1-e*e)*np.exp(np.arctanh(e)*.7*mu*hubs)
 both=(2*v[:,None,:]*v[None,:,:]/ell).reshape(4,2)
 r=moments(m,both)
 poly=np.array([np.convolve(f-i*np.eye(4)[0],f-j*np.eye(4)[0]) for i in hubs for j in hubs])
 U=(p[:,None]*p[None,:]).reshape(4)@(r*poly).sum(1)
 return f,g,energy,U
def check(m,mu,e,f,g):
 k=np.arange(m+1);s=(2*k-m)/np.sqrt(m);x=s[:,None]**idx
 pri=(1+mu*hubs)/2;t=(1+.7*e*hubs)/2
 L=(gammaln(m+1)-gammaln(k+1)-gammaln(m-k+1))[:,None]+np.log(pri)+k[:,None]*np.log(t)+(m-k)[:,None]*np.log1p(-t)
 p=logsumexp(L,axis=1);u=np.exp(L-p[:,None])@hubs
 prob=np.exp(p);prob/=prob.sum()
 err=lambda v:prob@(u-x@v)**2
 return err(f),err(g)
def main():
 out=[]
 for m in [4,8,16,32,64,128,256,512,1024]:
  for mu in [0.,.3]:
   for reg,e in [('tenth',.1),('quarter',.25),('root',1./np.sqrt(m)),('double',2./np.sqrt(m))]:
    if e>=1:continue
    clock=time.perf_counter_ns;t=clock()
    f,g,S,U=calc(m,mu,e)
    t1=clock()
    R,K=check(m,mu,e,f,g)
    t2=clock()
    out.append(dict(m=m,mu=mu,regime=reg,e=e,k=1,claimed=U/(S+U),true=R/K,U=U,tail=R,affine=K,energy=S,err=abs((K-R)-S)/K,excess=(R-U)/K,brier=K/4,bound_ms=(t1-t)/1.e6,truth_ms=(t2-t1)/1.e6))
 save('large',out)
if __name__=='__main__':main()
