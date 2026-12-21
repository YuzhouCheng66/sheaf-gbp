from jaderecheck import *
def bench(lib,desc,tr,seq):
 x=np.concatenate([w for w,y in tr]);p=np.bincount(x,minlength=8)/len(x)
 A=np.ascontiguousarray(tables_seq(tr))
 rng=np.random.default_rng(desc['seed'])
 ns=[];weights=[];n=0
 for w,y in seq:
  cut=len(w)//2
  if not cut:continue
  u=lookup12[w[:cut,None],rng.integers(0,3,(cut,32))]
  Z=np.array([np.bincount(r,minlength=12)for r in u.T])
  q=np.tile((p*len(x)+1./8)/(len(x)+1),(32,1))
  for _ in range(50):q=q*((Z/np.maximum(1.e-20,q@T))@T.T)/cut
  ns.append((q*cut)@T);weights.append(T[w[cut:]].sum(0));n+=len(w)-cut
 Z=np.ascontiguousarray(np.vstack(ns));W=np.repeat(weights,32,axis=0);N,d=len(Z),A.shape[1]
 def dense():
  M=Q.T@((Z+1)[:,:,None]*Q)
  return A-Q@np.linalg.solve(M,Q.T@(Z[:,:,None]*A))
 def block(b):
  F=np.empty((N,12,d))
  assert lib.solve(N,d,q,b,*(ct.c_void_p(x.ctypes.data)for x in (A,Z,X,F)))==0
  return F
 for i,k in enumerate(['omit0','omit1','omit2','all']):
  Q=D[k];q=Q.shape[1]
  X=np.ascontiguousarray(make([e for j,e in enumerate(edges)if j!=i])[:,:q])
  assert np.linalg.matrix_rank(X)==q and abs(T@X).max()<1e-10
  fns=[dense,lambda:block(0),lambda:block(1)]
  F,G,H=[f()for f in fns]
  err=max(abs(F-H).max(),abs(G-H).max(),abs(T@(H-A)).max())
  assert err<1.e-9
  value=((sq(A)-sq(H))*W).sum()/32/n
  times=np.zeros((3,9))
  for rep in range(9):
   for t in rng.permutation(3):
    fn=fns[t];start=time.perf_counter()
    for _ in range(8):fn()
    times[t,rep]=(time.perf_counter()-start)*1.e6/(8*N)
  a,b,c=np.median(times,axis=1)
  yield dict(**desc,graph=k,batch=N,dim=q,d=d,err=err,saving=value,numpy=a,chol=b,block=c)
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3]);lib.solve.argtypes=[ct.c_int]*4+[ct.c_void_p]*4
 names=['DE FR IT ES NL BE','DK NO SE FI EE LV','AT CH CZ PL HU SK','PT SI HR LT RO BG'][j]
 spikes,train,evaluation=panel(names)
 fn=encode(lib,train);tr=fn(train);rows=[]
 for i,(month,seq) in enumerate(evaluation):
  seed=780193+100*j+i
  if sum(len(w)for w,y in seq)<336:continue
  desc=dict(panel=names,month=month,seed=seed,extra=int(i>=11))
  rows.extend(bench(lib,desc,tr,fn(seq)))
 putj('bp'+str(j),rows)
