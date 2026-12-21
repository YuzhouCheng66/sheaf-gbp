from jadebase import *
from scipy.linalg import solveh_banded
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
lib=ct.CDLL(sys.argv[1]);lib.chain.argtypes=[ct.c_int]+[ct.c_void_p]*4;lib.chain.restype=None
rng=np.random.default_rng(902376)
def one(m):
 n=m-1
 counts=rng.poisson(8.,(m,2,2)).astype(float)
 obs=rng.uniform(-1.,1.,(m,2,2))
 diag=1+counts[:-1].sum(1)+counts[1:].sum(2)
 off=-counts[1:-1];g=counts*obs
 h=np.ascontiguousarray(g[:-1].sum(1)-g[1:].sum(2));q=2*n
 band=np.zeros((4,q));band[0]=diag.ravel()
 for l in range(2):
  for r in range(2):band[2+r-l,l:2*n-2:2]=off[:,l,r]
 rr=[];cc=[];dd=[]
 for i in range(m):
  for l in (0,1):
   for r in (0,1):
    if i:rr.append(i*4+2*l+r);cc.append(2*i-2+l);dd.append(1.)
    if i<n:rr.append(i*4+2*l+r);cc.append(2*i+r);dd.append(-1.)
 X=coo_matrix((dd,(rr,cc)),shape=(4*m,q)).tocsr()
 H=(X.T@X.multiply(counts.ravel()[:,None])).tocsc();H.setdiag(H.diagonal()+1)
 rhs=-X.T@g.ravel();assert np.max(abs(h.ravel()-rhs))<1.e-9
 def bp():
  z=np.zeros_like(h)
  lib.chain(n,*(ct.c_void_p(x.ctypes.data)for x in (diag,off,h,z)))
  return z.ravel()
 alg={'gbp':bp,'band':lambda:solveh_banded(band,h.ravel(),lower=True,check_finite=False),'sparse':lambda:spsolve(H,rhs)}
 if m<=256:
  mat=H.toarray();alg['dense']=lambda:np.linalg.solve(mat,rhs)
 ref=alg['sparse']();res={}
 for name,fn in alg.items():
  run=fn();assert abs(run-ref).max()<1.e-9
  times=[]
  reps=max(1,min(50,512//m))
  for j in range(7):
   t=time.perf_counter()
   for _ in range(reps):fn()
   times.append((time.perf_counter()-t)/reps)
  res[name]=np.median(times)*1.e6
 r=bp()
 return dict(m=m,dim=q,gbp=res['gbp'],band=res['band'],sparse=res['sparse'],dense=res.get('dense',''),diff=max(abs(r-ref)),residual=max(abs(H@r-rhs)),vectors=6*n,nonzeros=H.nnz)
putj('path0',[one(m)for m in [3,8,16,32,64,128,256,512,1024,2048,4096,8192,16384]])
