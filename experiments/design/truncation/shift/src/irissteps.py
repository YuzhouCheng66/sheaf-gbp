import iristransfer as ta
from iristransfer import *
def candidates(x,y):
 # Bit F=3 returns the complement of the first and F=5 the complement of the second.
 # With ranked workers, fixed pairing puts a strong and weak report together.
 t=time.perf_counter();Y=np.zeros((len(y),7));Y[:,0]=y-y.mean()+2
 T=sufficient(1-x,Y);B,C=relaybook('low')
 packed=np.concatenate([markers(T,p,B)for p in P],axis=0)
 raw=np.array(list(it.product(range(2),repeat=6)))
 def key(q):return q@(1<<np.arange(q.shape[1]-1,-1,-1))
 rank=key(raw[:,:3]);fix=P.index(((0,3),(1,4),(2,5)))
 f=[q[2]for q in C];unary=[i for i,c in enumerate(f)if c in [3,5,10,12]]
 assert len(unary)==2
 same=fix*343+np.arange(343)
 private=fix*343+np.ravel_multi_index(np.array(list(it.product(unary,repeat=3))).T,(7,7,7))
 total=np.ravel_multi_index(np.array(list(it.product(unary,repeat=3))).T,(7,7,7))
 chosen=private[[all(np.array(f)[np.array(np.unravel_index(i%343,(7,)*3))]==3) for i in private]]
 assert len(chosen)==1
 common=time.perf_counter()-t
 yield 'rank',rank,1,0.,0.
 for name,indices in [('recode',chosen),('one',private),('any',(343*np.arange(15)[:,None]+total).ravel()),('paired',same),('joint',np.arange(len(packed)))]:
  t=time.perf_counter();R=np.ascontiguousarray(packed[indices]);D=np.zeros(3);I=np.full((3,9),-1,np.int32);S=np.zeros((3,3))
  for mode in [0,1]:
   assert lib.design(len(indices),ptr(R),ptr(D),ptr(I),ptr(S),mode,0)==0
  j=I[1];u=int(indices[j[0]]);_,L=lookup(u,j[1:],'low')
  if name=='recode':
   _,U=lookup(u,list(range(8)),'low');assert (U==7-rank).all()
  yield name,L,len(indices),time.perf_counter()-t,common
def study(sample):
 tag,task,seed,x,z,y,v,K,a,b=sample
 def key(q):return q@(1<<np.arange(q.shape[1]-1,-1,-1))
 p=x.mean(0);h=x.T@(y-y.mean())/len(y)
 top=np.argsort(-h*h/np.maximum(p*(1-p),1e-20),kind='stable')[:6]
 x=x[:,top];z=z[:,top]
 ix=key(x);iz=key(z);mu=y.mean();yy=y-mu
 seen={}
 for method,L,n,sec,common in candidates(x,y):
  u=L[ix];w=L[iz];T=tables(u,yy[:,None])
  train=regress(u,yy[:,None],T);test=regress(w,(v-mu)[:,None],T)
  adj=[]
  for k,A in enumerate(T):
   h=u>>(2-k);m=w>>(2-k)
   r=np.bincount(h,minlength=len(A))[m];est=mu+A[m,0]*r/(r+5.)
   adj.append(np.mean((v-est)**2))
  seen[method]=train.mean()
  yield dict(tag=tag,task=task,seed=seed,method=method,n=n,sec=sec,common=common,train=train.mean(),test=test.mean(),smooth=np.mean(adj),first=test[0],second=test[1],third=test[2])
 for order in [('rank','recode','one','any','joint'),('one','paired','joint')]:
  assert max(np.diff([seen[k]for k in order]))<1.e-8
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3]);lib=ta.lib=bind(sys.argv[3])
 puti('steps'+str(j),[r for sample in samples(j,N)for r in study(sample)])
