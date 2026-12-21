from branchwindows import *
from loom2probe import _records,_load
sh,n=map(int,sys.argv[1:])
def panels():
 if sh<3:
  t,v,_=read(sh);mu,sd,W,Q,l,mn=params(t)
  z,D=moments(((v-mu)/sd)@(W@Q))
  yield ['HAR','04','08'][sh],str(sh),z,D,l
 for kind in ['prompt','tau']:
  for i,row in enumerate(_records(kind)):
   if i%n!=sh:continue
   a,c,_,ids=_load(row,'fit');b,cc,_,ii=_load(row,'eval')
   if kind=='prompt':a=a[:,c,:];b=b[:,c,:]
   Y=a.mean(2);p=b.mean(2);s=np.maximum(.01,(Y*(1-Y)).mean(0))**.5
   mu=Y.mean(0);z=(Y-mu)/s
   t,Q=np.linalg.eigh(z.T@z/len(z));P=Q[:,::-1]/s[:,None];l=np.maximum(.001,t[::-1])
   yield kind,row['name'],(p-mu)@P,P.T@np.diag((p*(1-p)).mean(0))@P,l
rows=[]
for kind,item,z,D,l in panels():
 gs=[2]*4;d=len(l);info,S=basis_model(l,gs);x=S[0][1];M,U,a,c,h,f=codec(l,gs,x)
 r=z-z.mean(0);K=r.T@r/len(r)
 u,V=np.linalg.eigh(D)
 def oracle(A,scale):
  v=np.linalg.eigvalsh(A)[::-1]
  if min(v)<1e-9:v=np.maximum(v,1e-9)
  i,_=basis_model(v/scale,gs)
  return scale*np.fromstring(i['oracle_up'],sep=' ')
 t=0 if u[0]<1.e-9 else u[0]
 upper=np.cumsum(np.linalg.eigvalsh(K)[::-1])[:4]
 if t>0:
  upper=np.minimum(upper,oracle(K,t))
  W=V/np.sqrt(u);R=W@W.T
  opt=oracle(W.T@K@W,1)
 else:R=np.zeros_like(D);opt=np.repeat(np.nan,4)
 for k in range(1,5):
  A=np.zeros((8,d,d));A[:,:,:k]=M.T[:,:,None]*(M[:k].T*f[:k])[:,None,:]
  e=z@A.sum(0)-z;C=e.T@e/len(z)+sum(g.T@D@g for g in A)
  gain=np.trace(K-C)
  rows.append(dict(kind=kind,item=item,k=k,n=len(z),low=u[0],high=u[-1],gain=gain/d,upper=upper[k-1]/d,tn_gain=np.trace(R@(K-C))/d if t>0 else np.nan,tn_upper=opt[k-1]/d,err=np.trace(C)/d,shift=np.mean(z.mean(0)**2)))
  assert gain<upper[k-1]+1e-7
  if t>0:assert np.trace(R@(K-C))<opt[k-1]+1.e-7
put('shift'+str(sh),rows)
