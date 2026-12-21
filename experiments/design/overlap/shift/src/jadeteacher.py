from jadebase import *
from jadeprior import prior
from jadetrial import opsd
from jadewear import data
def studies(j,n,lib):
 if j in [0,1]:
  train,evaluation=opsd()if not j else data()
  fn=encode(lib,train);mdl=model(fn(train))
  for ix,(name,p,seq)in enumerate(evaluation):
   yield dict(domain=name,unit=p,h='primary',seed=147001+100*j+ix),mdl,fn(seq)
 for desc,tr,ev,seed in prior(j,n):yield desc,model(tr),ev
def teacher_caps(a):
 out=[]
 for j in [0,1]:
  mx=0.
  for i in range(2<<j,4<<j):
   base=np.array([i,*range(i<<(2-j),(i+1)<<(2-j))])
   # Every baseline and deeper adapted output belongs to this set or to a descendant initial table.
   later=np.arange(2*i,2*(i+1))if j==0 else np.array([],dtype=int)
   ids=np.unique(np.r_[base,later])
   z=a[:,ids,:];mx=max(mx,sq(z[:,:,None,:]-z[:,None,:,:]).max())
  out.append(mx*((2-j)/(3-j))**2)
 return np.array(out)
def gain(lib,desc,mdl,seq,anchor,reps=12):
 a=mdl[anchor]
 assert len(a)==16
 cap=teacher_caps(a);n=sum(len(x)-1 for x,y in seq)
 o=np.zeros((reps,len(NAMES),5));dr=0.
 rng=np.random.default_rng(int(desc['seed'])+391807)
 for w,y in seq:
  w=np.ascontiguousarray(w,dtype=np.int32);y=np.ascontiguousarray(y,dtype=float);T,d=y.shape
  K=rng.integers(1,4,(reps,T),dtype=np.int32);ep=(w[None,:]+8)>>(3-K)
  check=np.zeros_like(y);proxy=np.zeros_like(y)
  for r,k in enumerate(K):
   call(lib.trial,T,d,a,cap,k,w,y,o[r],check)
   if r==0:
    call(lib.online,T,d,a,cap,k,ep[r],proxy)
    dr=max(dr,abs(check-proxy).max())
 assert dr<1.e-10
 o/=n;raw=o[:,0,:3].mean(1)
 for m,name in enumerate(NAMES):
  mat=o[:,m];err=max(abs(mat[:,:3].mean(1)-raw-mat[:,4]))
  if name!='imitate':assert err<1e-8
  rep=mat[:,:3].mean(1);saving=raw-rep
  yield dict(**desc,anchor=anchor,method='supervised'if name=='imitate'else name,n=n,base=raw.mean(),loss=rep.mean(),saved=saving.mean(),mc=saving.std(ddof=1)/np.sqrt(reps),real=mat[:,3].mean(),d1=mat[:,0].mean(),d2=mat[:,1].mean(),d3=mat[:,2].mean(),energyerr=err,replay=dr)
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3]);out=[]
 for desc,mdl,ev in studies(j,n,lib):
  for anchor in ['base']:
   out.extend(gain(lib,desc,mdl,ev,anchor))
 putj('teacher'+str(j),out)
