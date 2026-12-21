"""Prior conditional count experiments. All tests computed by population sums."""
from crownfit import save
from scipy.special import gammaln,logsumexp
import numpy as np, itertools,time
def run(m,e):
 n=m//2
 i=np.arange(n+1)
 z=np.array(list(itertools.product(i,i)))
 j=(2*z-n)/np.sqrt(n)
 sign=np.array([-1.,1.])
 P=(1+sign[:,None]*np.array([.6,.8])*e)/2
 log=(gammaln(n+1)-gammaln(z+1)-gammaln(n-z+1)).sum(1)[:,None]-np.log(2)+z@np.log(P.T)+(n-z)@np.log1p(-P.T)
 w=logsumexp(log,axis=1);p=np.exp(w);p/=p.sum()
 f=np.exp(log-w[:,None])@sign
 x,y=j.T;B=np.stack([x,y,x**3,x*x*y,x*y*y,y**3],1)
 r=np.sqrt(p);Q=np.linalg.qr(B*r[:,None],mode='reduced')[0]/r[:,None]
 g=Q[:,:2]@(Q[:,:2].T@(p*f));R=f-g
 H=Q[:,2:]@(Q[:,2:].T@(p*R));T=R-H
 a=min(1.,.95/np.max(abs(g)+abs(H)+abs(T)))
 g=a*g;H=a*H;R=a*R;T=a*T
 assert np.max(abs(B.T@(p*T)))<1.e-10 and abs(p@T)<1.e-10
 risk=lambda u:(u*u)@p/4.
 d=risk(T)
 F=np.stack([H,T],1);F=F/np.sqrt(p@(F*F))
 clock=time.perf_counter_ns
 for sv,tv in itertools.product([-1,1],[1,0,-1]):
  mu=g+sv*(H+tv*T)
  assert abs(mu).max()<.951
  oracle=risk(g+sv*R-mu);other=risk(g+sv*H-mu)
  assert abs(oracle-(1-tv)**2*d)<1.e-13 and abs(other-tv**2*d)<1.e-13
  for N in [256,4096,65536,1048576]:
   rep=128
   rng=np.random.default_rng([74101,m,int(100*e),N,sv+1,tv+1])
   W=rng.multinomial(N//4,(p[:,None]*(1+mu[:,None]*sign)/2).ravel(),size=(rep,4)).reshape(rep,4,len(p),2)
   M=W.sum(3);Y=W@sign-M*g
   Z=Y.sum(1)/N
   time0=clock()
   pred={}
   def push(tag,C):
    nonlocal time0
    u=(clock()-time0)/rep/1000;v=risk(C+g-mu);c=risk((g+C).clip(-1,1)-mu)
    pred[tag]=(np.broadcast_to(v,(rep,)),np.broadcast_to(c,(rep,)),u)
    time0=clock()
   push('affine',0);push('reference',R)
   def fitted(A):return np.clip(Z@A/(p@(A*A)),-1,1)[:,None]*A
   push('exact',fitted(R));push('cubic',fitted(H));push('two',fitted(H)+fitted(T))
   push('all',(Z@Q)@Q.T);push('four',(Z@Q[:,2:])@Q[:,2:].T)
   grid=np.array([.0001,.01,.1,1.,10.,100.])
   V=Y@F;G=np.einsum('bfn,ni,nj->bfij',M,F,F,optimize=True)
   def solve(G,V,n0):
    return np.linalg.solve(G[:,:,None]+np.eye(2)[None,None,None]*grid[None,None,:,None,None]*n0,V[:,:,None,:,None])[...,0]
   G0=G.sum(1,keepdims=True);V0=V.sum(1,keepdims=True)
   L=solve(G0-G,V0-V,N*.75)
   scores=(((L[...,None,:]@G[:,:,None])[...,0,:]-2*V[:,:,None])*L).sum((1,3))
   ix=np.argmin(np.c_[scores,np.zeros(rep)],1)
   base=solve(G0,V0,N)[:,0]
   fit=np.concatenate([base,np.zeros((rep,1,2))],1)[np.arange(rep),ix]
   push('ridge',fit@F.T)
   for k,(v,c,u)in pred.items():
    delta=v-pred['cubic'][0]
    yield dict(m=m,e=e,s=sv,t=tv,n=N,method=k,a=a,tail=d,oracle=oracle,oracleC=other,excess=v.mean(),clip=c.mean(),diff=delta.mean(),se=delta.std(ddof=1)/rep**.5,us=u)
if __name__=='__main__':
 save('tail',[v for m,e in itertools.product([20,40],[.1,.25,.5])for v in run(m,e)])
