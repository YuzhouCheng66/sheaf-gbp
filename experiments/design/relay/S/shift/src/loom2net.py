from loom2price import *
from loom2fresh import digest

@lru_cache(None)
def stream(d):
 src=Path('private/loom2/office.gz')
 assert digest(src)==next(csv.DictReader((R/'loom2-office.csv').open()))['sha256']
 times=np.loadtxt(src,usecols=0,dtype=int)//20
 days=[]
 for day in np.unique(times//4320):
  t=times[times//4320==day]
  K=(1+np.bincount(t-t.min())).clip(max=d)
  if len(K)>1:days.append(np.histogram2d(K[:-1],K[1:],bins=[np.arange(d+1)+.5]*2)[0])
 assert len(days)>=4
 j=len(days)//2
 return np.sum(days[:j],axis=0),np.sum(days[j:],axis=0),len(days)

def evaluate(T,R,tag,unit,w):
 d=T.shape[1];fit,test,days=stream(d)
 fit=fit/fit.sum();test=test/test.sum()
 def cases():
  yield 'static',fit.sum(0)[None],test.sum(0)[None]
  yield 'flag',np.stack([fit[0],fit[1:].sum(0)]),np.stack([test[0],test[1:].sum(0)])
  yield 'lag',fit,test
  yield 'perfect',np.diag(fit.sum(0)),np.diag(test.sum(0))
  pair=np.diag([.5]+[0]*(d-2)+[.5])
  yield 'dualfix',pair.sum(0)[None],pair.sum(0)[None]
  yield 'dualpreview',pair,pair
  yield 'common',np.eye(d)[:1],np.eye(d)[:1]
  yield 'wide',np.eye(d)[-1:],np.eye(d)[-1:]
 met=[]
 for name,p,q in cases():
  ids=(p@T.T).argmax(1)
  if name=='perfect':ids=T.argmax(0)
  else:ids[p.sum(1)==0]=(p.sum(0)@T.T).argmax()
  b=q.sum(0)@np.minimum.outer(np.arange(1,d+1),np.arange(1,d+1))
  U=(q@np.minimum.outer(np.arange(1,d+1),np.arange(1,d+1))/b).max(1).sum()
  row=dict(kind=tag,unit=unit,policy=name,days=days,width=q.sum(0)@np.arange(1,d+1),cap=U,
    loss=np.sum(q*R[ids]),train=np.sum(p*T[ids]),used=len(np.unique(ids[q.sum(1)>0])),menu=len(T))
  for key,idx in w.items():row[key]=q.sum(0)@R[idx]
  met.append(row)
 return met
def roads(key,shard,shards):
 from jobase import load
 a,e=load(key)
 y=a[:,:,0].astype(float).reshape(-1,288,a.shape[1])
 y=y-y[:32].mean(0)
 y=y/np.maximum(1.e-6,y[:32].std(axis=(0,1)))
 adj=[set()for i in range(y.shape[2])]
 for i,j in e:adj[i].add(j);adj[j].add(i)
 combos=np.array(list(itertools.combinations(range(12),6)))
 for i in range(shard,24,shards):
  rng=np.random.default_rng(60802+int(key)*100+i);dest=[];cand=[];seen=set()
  for j in rng.permutation(len(adj)):
   free=sorted(adj[j]-seen)
   if j not in seen and len(free)>=2:
    pair=list(rng.choice(free,2,replace=False))
    seen.update([j]+pair);dest.append(j);cand+=pair
    if len(dest)==6:break
  assert len(seen)==18
  x=y[:32,:,cand].reshape(-1,12);z=y[:32,:,dest].reshape(-1,6)
  X=y[32:,:,cand].reshape(-1,12);Z=y[32:,:,dest].reshape(-1,6)
  def gram(x,z):return x.T@x/len(x),x.T@z/len(x)
  K,C=gram(x,z);U,Q=gram(X,Z)
  def sub(H):return H[combos[:,:,None],combos[:,None,:]]
  A=sub(K)+np.eye(6)*np.trace(K)*.1/12
  W=np.linalg.solve(A,C[combos])
  e,V=np.linalg.eigh(C[combos].transpose(0,2,1)@W)
  T=e[:,::-1].clip(min=0).cumsum(1)/6;V=V[:,:,::-1]
  P=W@V
  H=P.transpose(0,2,1)@(2*Q[combos]@V-sub(U)@P)
  loss=np.mean(Z**2)-np.diagonal(H,axis1=1,axis2=2).cumsum(1)/6
  for j in [0,5]:
   ix=T[:,j].argmax()
   pred=X[:,combos[ix]]@P[ix,:,:j+1]@V[ix,:,:j+1].T
   assert abs(np.mean((Z-pred)**2)-loss[ix,j])<2.e-9
  coverage=np.where((combos==np.arange(0,12,2)).all(1))[0][0]
  volume=np.linalg.slogdet(A)[1].argmax()
  aopt=np.trace(np.linalg.solve(A,sub(K@K)),axis1=1,axis2=2).argmax()
  yield evaluate(T,loss,'road'+key,i,dict(coverage=coverage,volume=volume,projection=aopt,full=T[:,-1].argmax(),one=T[:,0].argmax(),postfixed=(loss@stream(6)[1].sum(0)).argmin()))
if __name__=='__main__':
 ix,size=map(int,sys.argv[1:]);rows=[]
 for key in ['04','08']:
  for rr in roads(key,ix,size):rows+=rr
 for kind,u,f,tr,te,yt,yv in fresh(ix,size):
  M=Model(tr,yt);N=integer(M.g,2*M.g,M.d,1)
  T,L,_,_=scored(M,N,te,yv)
  rows+=evaluate(T,L,kind,u,dict(coverage=np.where((N==2).all(1))[0][0],full=T[:,-1].argmax(),one=T[:,0].argmax()))
 if ix==0:
  s=[]
  for d in [5,6]:
   a,b,days=stream(d)
   for i,j in np.ndindex(a.shape):s.append(dict(d=d,days=days,previous=i+1,width=j+1,train=int(a[i,j]),test=int(b[i,j])))
  save('transition',s)
 save('net'+str(ix),rows)
