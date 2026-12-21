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

 u=np.linalg.eigvalsh(D);a=np.linalg.eigvalsh(K/np.sqrt(np.outer(l,l)))
 lo=max(0,min(1.,a.min()));hi=max(1.,a.max());C=max(1.,u.max());c=max(0.,min(1.,u.min()))
 factor=(lo/hi)**2*(c/C)
 b0=.6948165380537*factor;offset=np.sum(z.mean(0)**2)
 # Bias penalty in gain units relative to the true constant. The best one-axis
 # protocol along the leading eigenvector gives a positive oracle denominator.
 top=np.linalg.eigvalsh(K)[-1];v=8*top**2/(C+8*top)
 signed=b0-offset/v
 rows.append(dict(kind=kind,item=item,ell=lo,u=hi,c=c,C=C,factor=factor,bound=b0,bias=offset/v,adjusted=signed,nominal=(2*lo-C)*.6948165380537*c/hi**2-offset/v if 2*lo>=C else np.nan))
put('radii'+str(sh),rows)
