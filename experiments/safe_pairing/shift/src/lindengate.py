from lindenrun import *
from scipy.stats import binom
from fractions import Fraction as F
eps=[.01,.001,.0001]
@lru_cache(None)
def threshold(n,e):
 z=np.linspace(0,2/3,4097)
 def worst(k):return max(z[1:]*binom.sf(k-1,n,(1-z[:-1])/2))
 low,high=0,n+1
 while high-low>1:
  k=(high+low)//2
  if worst(k)<=e:high=k
  else:low=k
 return high,worst(high),worst(high-1)
def trial(j,t,X,S,h,ix):
 # Only the two reports of the sampled edge enter each pilot update.
 N=len(X);m=N//3;g=np.random.default_rng(136000000+1000*j+h);rep=64
 ij=np.array([[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]])
 I=ij.reshape(-1,2)
 a,b=I.T
 means=np.stack([((X[:,a]-X[:,b])**2).mean(0),1-abs(S[:,a]-S[:,b]).mean(0)],1).reshape(3,2,2).mean(1)
 gains=means-means.mean(0)
 R=g.integers(N,size=(rep,2*m));edge=g.integers(6,size=R.shape);arm=edge//2
 A,B=I[edge].transpose(2,0,1);Y=np.stack([(X[R,A]-X[R,B])**2,1-abs(S[R,A]-S[R,B])],2)
 H=np.eye(3)[arm[:,:m]];score=(H.transpose(0,2,1)@Y[:,:m]+1)/(2+H.sum(1)[:,:,None])
 target=(score-score.mean(1,keepdims=True)).min(2).argmax(1)
 p=np.where((arm[:,m:]==target[:,None])[:,:,None],Y[:,m:],.75-.5*Y[:,m:])
 counts=(g.random(p.shape)<p).sum(1)
 out=[]
 for e in [1.]+eps:
  k,bound,prev=threshold(m,e) if e<1 else (0,0,0)
  ok=counts.min(1)>=k
  z=gains[target]*ok[:,None]
  out.append(dict(j=j,task=t,T=N,n=m,eps=e,h=h,subset='-'.join(map(str,ix)),draws=rep,cut=k,bound=bound,prev=prev,accepted=int(ok.sum()),mse=(N-2*m)/N*z[:,0].mean()/4,delay=(N-2*m)/N*z[:,1].mean()/2))
 return out
def synthetic():
 A=[]
 for n in range(1,33):
  d=F(1,n+1);tau=d/2*((1-d)/2)**n
  A.append(dict(n=n,eps=float(tau),num=tau.numerator,den=tau.denominator,adverse=float((1+d)/2)))
 return A
if __name__=='__main__':
 k=int(sys.argv[1]);out=[]
 for j,t,N,X,C,desc in group('route'):
  if j!=k:continue
  S=np.minimum(C[0]/10,1)
  for h,ix in enumerate(combinations(range(12),4)):
   out+=trial(j,t,X[:,ix],S[:,ix],h,ix)
 assert len(out)==1980
 save('gate'+str(k),out)
 if k==0:save('aligned0',synthetic())
 print(k,len(out),flush=True)
