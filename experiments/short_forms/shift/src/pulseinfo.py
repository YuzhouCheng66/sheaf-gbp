"""Post hoc rearrangement bounds, at fixed (counts, targets) empirical measure."""
from pulsefixed import *
import itertools
def rho(a):return np.square(a.clip(0,1))
def need(G,t):
 low=G.mean();cap=G.max(1).mean()
 if t<=low+1.e-13:return 'free',0.
 if t>cap+1.e-13:return 'impossible',''
 H=G-G.max(1)[:,None]
 if cap-t<=1.e-13:return 'limit',-np.log((H>=-1.e-13).mean(1)).mean()
 def tilted(a):
  L=np.exp(a*H);V=L/L.sum(1,keepdims=True)
  return (V*H).sum(1).mean()+cap
 l,u=0.,1.
 while tilted(u)<t:u*=2.
 for j in range(64):
  v=(l+u)*.5
  if tilted(v)<t:l=v
  else:u=v
 assert abs(tilted(u)-t)<1.e-10
 kl=u*(t-cap)-np.log(np.exp(u*H).mean(1)).mean()
 assert -1.e-10<kl<np.log(G.shape[1])+1.e-10
 return 'finite',kl
def run(tag,b,n):
 Y,h=query(tag,b,n);F=plans()[tag,b,n];Z=test(tag,b)
 M,J,p=getfit(Y,h);x=Z[:,p['J']];y=Z[:,p['I']]
 W=path(p,False)[int(F['r'])];D=W-projected(p,W);Q=p['Q']
 g=raw(p,projected(p,W),x)-p['m']@D
 s=1-2*y;A=(g-y)*s
 const=rho(A).mean(1)
 cc=loss(y,raw(p,path(p,True)[int(F['c'])],x))-const.mean()
 uu=loss(y,raw(p,W-D,x))-const.mean()
 a=min(cc,uu);G=const-rho(A+s*(x@D)).mean(1)
 assert abs(G.mean()-(const.mean()-loss(y,raw(p,W,x))))<1.e-10
 I=[np.flatnonzero(v) for v in Q.T]
 K=[x[:,j].sum(1).astype(int) for j in I]
 H=A.copy();V=np.zeros_like(A)
 for j,k in zip(I,K):
  m=len(j)
  for sign in (-1,1):
   r=np.r_[np.zeros((1,y.shape[1])),np.cumsum(np.sort(sign*D[j],axis=0)[::-1],axis=0)]
   H+=np.where(s==sign,r[k],0)
  if m>1:V+=np.outer(k*(m-k)/(m*(m-1)),np.square(D[j]).sum(0))
 assert abs(V.mean()-noise(p,W,x).mean())<1.e-9
 z=np.where(H>1,1/(H.clip(1)+np.sqrt((H*H-1).clip(0))),1.)
 point=(x@Q/Q.sum(0))@Q.T
 lower=np.zeros(len(y));achieved=G.copy()
 for it in range(32):
  T=A+s*(point@D);u=np.minimum(z,T.clip(0))
  slope=(2*u*s)@D.T
  corner=np.empty_like(point)
  for j,k in zip(I,K):corner[:,j]=(np.argsort(np.argsort(slope[:,j],axis=1),axis=1)<k[:,None])
  assert np.array_equal(corner@Q,x@Q)
  val=(2*u*(A+s*(corner@D))-u*u).mean(1)
  lower=np.maximum(lower,val)
  achieved=np.maximum(achieved,const-rho(A+s*(corner@D)).mean(1))
  if it==0:first=(const-lower).mean()
  point+=(2./(it+2))*(corner-point)
 upper=const-lower
 assert (upper-achieved).min()>-1.e-10 and first+1.e-10>=upper.mean()
 extras=dict(exact='',pi='',var='',kl='',status='',klc='',statusc='')
 if tag=='en':
  L=[j for j in I if len(j)>1]
  assert list(map(len,L))==[3]*3
  prob=[];square=[]
  for moves in itertools.product(range(3),repeat=3):
   xx=x.copy()
   for j,step in zip(L,moves):xx[:,j]=np.roll(x[:,j],step,axis=1)
   E=xx@D
   prob.append(const-rho(A+s*E).mean(1));square.append(E**2)
  E=np.stack(prob,1);best=E.max(1)
  assert np.abs(E[:,0]-G).max()<1.e-10 and (best-achieved).min()>-1.e-10 and (upper-best).min()>-1.e-10
  assert abs(np.mean(square,0)-V).max()<1.e-10
  status,kl=need(E,.001-a);statusc,klc=need(E,.001-cc)
  extras=dict(exact=best.mean(),pi=E.mean(),var=V.mean(),kl=kl,status=status,klc=klc,statusc=statusc)
 return [dict(tag=tag,rep=b,n=n,c=cc,u=uu,a=a,nonzero=int(np.linalg.norm(D)>1.e-9),actual=G.mean(),first=first,lower=achieved.mean(),upper=upper.mean(),**extras)]
if __name__=='__main__':launch('info',run,True)
