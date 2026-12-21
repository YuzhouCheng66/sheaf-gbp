from jadedual import *
def complete(lib):
 lib.transitions.argtypes=[ct.c_int]*2+[ct.c_void_p]*8
 lib.quick.argtypes=lib.fixed.argtypes=lib.online.argtypes
 return lib
def control(lib,desc,mdl,seq):
 a=mdl['base'];cap=caps(a);seed=int(desc['seed'])
 rng=np.random.default_rng(seed+783405)
 n=sum(len(w)-1 for w,_ in seq)
 scores=np.zeros((2,12,4));times=np.zeros(3)
 sample,obs=max(seq,key=lambda q:len(q[0]))
 for w,y in seq:
  x=w[1:].astype(np.int32);X=w[:-1].astype(np.int32);Y=y[1:];d=Y.shape[1];T=len(x)
  for i in range(12):
   K=rng.integers(1,4,(2,T),dtype=np.int32)
   h=(X+8)>>(3-K[0]);current=(x+8)>>(3-K[1])
   for j,idx in enumerate([np.arange(T),rng.permutation(T)]):
    call(lib.transitions,T,d,a,cap,K[1][idx],h[idx],current[idx],x[idx],Y[idx],scores[j,i])
 scores/=n
 assert abs(scores[0,:,0]-scores[1,:,0]).max()<1.e-8
 assert abs(scores[:,:,1]-scores[:,:,2]).max()<1.e-8
 sample=np.tile(sample,max(1,4000//len(sample))).astype(np.int32)
 T=len(sample);k=rng.integers(1,4,T,dtype=np.int32);p=np.zeros((T,d));nodes=(sample+8)>>(3-k)
 measure=np.zeros((3,7))
 for i in range(7):
  for ix in rng.permutation(3):
   func=[lib.fixed,lib.quick,lib.online][ix]
   t=time.perf_counter();call(func,T,d,a,cap,k,nodes,p)
   measure[ix,i]=(time.perf_counter()-t)*1e6/(T-1)
 tm=np.median(measure[:,1:],axis=1)
 return dict(**desc,n=n,base=scores[0,:,0].mean(),chron=scores[0,:,1].mean(),perm=scores[1,:,1].mean(),extra=(scores[0,:,1]-scores[1,:,1]).mean(),se=(scores[0,:,1]-scores[1,:,1]).std(ddof=1)/np.sqrt(12),real=scores[0,:,3].mean(),randreal=scores[1,:,3].mean(),fixed=tm[0],imitate=tm[1],bank=tm[2],bytes=lib.memory())
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=complete(dll(sys.argv[3]))
 putj('order'+str(j),[control(lib,desc,mdl,ev)for desc,mdl,ev in studies(j,n,lib)])
