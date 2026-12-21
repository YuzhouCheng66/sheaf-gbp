from lindenrun import *
from statistics import median
def timing(tag,j,t,X,C,lam):
 z=lib();T=len(X)
 z.batched.argtypes=z.learner.argtypes;z.batched.restype=ct.c_double
 S=np.minimum(C[0]/10,1)if C else np.zeros_like(X)
 seed={'prompt':123,'route':124,'tab':122,'vote':122}[tag]*1000000+1000*j
 g=np.random.default_rng(seed);ix=g.integers(0,T,T)
 x=np.ascontiguousarray(X[ix]);s=np.ascontiguousarray(S[ix]);U=g.random((T,3))
 def run(method,mode):
  h=np.empty((T,48));i=np.empty(T,np.int32);logs=np.empty((T,2))
  dt=method(s,lam,x,T,I,U,mode,h,i,logs)
  assert dt>0 and np.isfinite(h).all() and h.min()>0 and abs(h@A-1/6).max()<1e-8
  return dt,h,i,logs
 rows=[]
 for m in [0,7,8,9,10]:
  old=[];new=[];diff=0.;counts=0;drift=0.
  for k in range(3):
   methods=[z.batched,z.learner]if k==1 else [z.learner,z.batched]
   a0,b0=[run(v,m)for v in methods]
   if k==1:a0,b0=b0,a0
   old.append(a0[0]);new.append(b0[0])
   counts=max(counts,int(sum(a0[2]!=b0[2])));diff=max(diff,float(abs(a0[1]-b0[1]).max()))
   drift=max(drift,float(abs(a0[3]-b0[3]).max()))
  rows.append(dict(group=tag,j=j,task=t,lam=lam,T=T,mode=m,old=median(old),new=median(new),changed=counts,max_q=diff,max_log=drift,**{'old%d'%l:old[l]for l in range(3)},**{'new%d'%l:new[l]for l in range(3)}))
 return rows
if __name__=='__main__':
 k,n=map(int,sys.argv[1:]);rows=[]
 for tag in ['tab','prompt','route']:
  for j,t,N,X,C,desc in group(tag,k,n):
   if j%n!=k or tag=='tab' and len(X)<100:continue
   for lam in ([0.,.25,1.]if tag=='route'else [0.]):rows+=timing(tag,j,t,X,C,lam)
   if tag=='tab':rows+=timing('vote',j,t,(X>=.5).astype(float),None,0.)
 print(k,len(rows),max(r['changed']for r in rows),max(r['max_q']for r in rows))
 save('fast'+str(k),rows)
