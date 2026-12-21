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
 score-=score.mean(1,keepdims=True)
 select=np.zeros((rep,6,3))
 select[:,:3]=np.eye(3)
 for f,(i,k) in enumerate(combinations(range(3),2)):
  D=score[:,:,0]-score[:,:,1];v=np.full(rep,.5)
  np.divide(D[:,k],D[:,k]-D[:,i],out=v,where=D[:,k]!=D[:,i])
  v=v.clip(0,1)
  select[:,3+f,i]=v;select[:,3+f,k]=1-v
 w=(select@score).min(2)
 choice=select[np.arange(rep),w.argmax(1)]
 mixed=(choice.max(1)<1-1e-10)
 assert w.max(1).min()>=-1e-12
 kappa=choice[np.arange(rep)[:,None],arm[:,m:]][:,:,None]
 p=.5+(3*kappa-1)*.5*(Y[:,m:]-.5)
 counts=(g.random(p.shape)<p).sum(1)
 out=[]
 for e in [1.]+eps:
  k,bound,prev=threshold(m,e) if e<1 else (0,0,0)
  ok=counts.min(1)>=k
  z=(choice@gains)*ok[:,None]
  out.append(dict(j=j,task=t,T=N,n=m,eps=e,h=h,subset='-'.join(map(str,ix)),draws=rep,cut=k,bound=bound,prev=prev,accepted=int(ok.sum()),mixed=int(mixed.sum()),acceptedmix=int((ok&mixed).sum()),mse=(N-2*m)/N*z[:,0].mean()/4,delay=(N-2*m)/N*z[:,1].mean()/2))
 return out

libx=ct.CDLL(os.environ['LINDEN_SO'])
arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
libx.testlong.argtypes=[ct.c_int]*3+[arr]*3;libx.testlong.restype=None
def go(j,t,X,S,h,ix):
 N=len(X);i,k=np.array([(0,1),(2,3),(0,2),(1,3),(0,3),(1,2)]).T
 R=np.ascontiguousarray(np.stack([(X[:,i]-X[:,k])**2,1-abs(S[:,i]-S[:,k])],axis=2))
 a=np.ascontiguousarray(R.mean(0).reshape(3,2,2).mean(axis=1))
 V=(a-a.mean(0))*2/3
 sig=np.linalg.svd(V,compute_uv=False);det=float(sig.prod()**2)
 z=sig[-1]/(sig[-1]+(2/3)/np.sqrt(6))
 result=[]
 for b in [1,4]:
  d=np.zeros((64,5));libx.testlong(N,182000000+1000000*j+100*h,b,R,a,d)
  q,w,m,raw,rawdelay=d.mean(0)
  assert 0<m<=1/3 and q>=0 and w>=q
  result.append(dict(j=j,task=t,N=N,h=h,subset='-'.join(map(str,ix)),b=b,det=det,sigma=sig[-1],
      a4_5=min(1,40*z*z),a4_10=min(1,180*z*z),a4_last=min(1,2*N*(N-1)*z*z),draws=64,
      coeff=q,finalcoeff=w,minimum=m,mse=q*det/4,delay=q*det/2,lastmse=w*det/4,lastdelay=w*det/2,
      semse=d[:,0].std(ddof=1)*det/32,raw=raw,rawdelay=rawdelay,seraw=d[:,3].std(ddof=1)/8))
 return result
if __name__=='__main__':
 k=int(sys.argv[1]);g=[];v=[]
 for j,t,N,X,C,desc in group('route'):
  if j!=k:continue
  S=np.minimum(C[0]/10,1)
  for h,ix in enumerate(combinations(range(12),4)):
   g+=trial(j,t,X[:,ix],S[:,ix],h,ix)
   v+=go(j,t,X[:,ix],S[:,ix],h,ix)
 assert len(v)==990 and len(g)==1980
 save('mixed'+str(k),g);save('long'+str(k),v)
 print(k,len(g),len(v),flush=True)
