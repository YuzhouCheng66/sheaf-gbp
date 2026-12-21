"""Independently rebuild covariance from exact pixel cross products and compare optimized risk."""
from loom2validate2 import *
from scipy.linalg.blas import dsyrk
import scipy.linalg as la
def centered(a,c):
 y=np.rint(c*a)
 assert np.max(abs(y-c*a))<1.e-8 and len(y)*c*c<2**53
 t=y.sum(0)
 tri=dsyrk(1.,np.asfortranarray(y.T))
 assert np.all(np.isfinite(tri)) and np.array_equal(tri,np.rint(tri))
 sec=tri+np.triu(tri,1).T
 for j in range(0,len(t),37):
  i=(j*137+27)%len(t)
  assert sec[i,j]==np.sum(y[:,i].astype(np.int64)*y[:,j].astype(np.int64))
 return (sec-np.outer(t,t)/len(y))/(len(y)*c*c),t/len(y)/c
def runcheck(tag):
 c=765 if tag=='cifar'else 255
 M,m=centered(loadimg(tag,'train'),c)
 te=loadimg(tag,'t10k');S,t=centered(te,c)
 l,U=la.eigh(M,subset_by_index=(len(m)-64,len(m)-1),driver='evr')
 l=l[::-1];v=l[0];U=U[:,::-1];D=len(m);L=la.eigvalsh(S,subset_by_index=(D-64,D-1),driver='evr')[::-1]
 assert np.isfinite(l).all() and np.max(abs(M@U-U*l))<2.e-9
 X=S+np.outer(t-m,t-m)
 out=[];idx={'mnist':0,'fashion':1,'kmnist':2,'cifar':3}[tag]
 rows=list(csv.DictReader((R/('loom2-cost'+str(idx)+'.csv')).open()))
 for label,b in [('endpoints',64),('plus',65),('early',64)]:
  row=next(r for r in rows if r['policy']==('endpoints'if label=='early'else label))
  rr=[];pp=[];sample=[]
  for k in (1,32):
   weights=np.zeros(64);weights[:32]=.5;weights[0]=1
   if label=='early':weights=(np.arange(64)<k).astype(float)
   def design(s):
    z=np.sqrt(weights)
    tau=brentq(lambda a:np.maximum(a*z-v/s,0).sum()-b,0.,b+v/s[0]+1.)
    return np.maximum(z*tau-v/s,0)
   h=design(l);A=unit(h,b)@U.T
   G=A@M@A.T+v*np.eye(b);T=A@M
   # Dense ridge solution projected onto the best empirical output span.
   W=la.solve(G,T,assume_a='pos');J=W@U[:,:k]
   P=J@U[:,:k].T
   estimate=(np.trace(X)-2*np.sum(P*(A@X))+np.sum(P*((A@X@A.T+v*np.eye(b))@P)))/D
   rr.append(estimate)
   alt=design(L)
   pp.append((np.trace(S)-(L[:k]**2*alt[:k]/(v+L[:k]*alt[:k])).sum())/D)
   # physical projections with paired test noise, no approximate analytic eval
   rng=np.random.default_rng(41120+k)
   x=te-m;noiseless=x@A.T
   clean=x@U[:,:k];tail=np.sum(x**2)-np.sum(clean**2)
   noisy=[]
   scale=0.
   for rep in range(32):
    z=(noiseless+rng.standard_normal(noiseless.shape)*np.sqrt(v))@J
    risk=lambda w:(np.sum((clean-w)**2)+tail)/len(x)/D
    noisy.append(risk(z));scale=max(scale,abs(risk(z)-risk(z.astype(np.float32))))
   sample.append((np.mean(noisy),np.std(noisy,ddof=1)/np.sqrt(len(noisy)),scale))
  ref=float(row['early'if label=='early'else 'static'])
  err=abs(np.mean(rr)-ref)
  oracleerr=abs(np.mean(pp)-float(row['post1'if b>64 else 'post']))if label!='early'else 0
  assert err<1.e-10 and oracleerr<1.e-10
  out.append(dict(kind=tag,policy=label,pixelscale=c,mse=np.mean(rr),error=err,oracleerror=oracleerr,
  montecarlo=np.mean(sample,0)[0],se=np.linalg.norm(np.array(sample)[:,1])/2,maxfloat=np.max(sample,0)[2]))
 return out
if __name__=='__main__':
 i=int(sys.argv[1]);save('covcheck'+str(i),runcheck(['mnist','fashion','kmnist','cifar'][i]))
