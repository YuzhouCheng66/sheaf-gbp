from iristransfer import *
def replay(desc,train,w,y,v):
 a=dec(train,(y-y.mean())[:,None]);V=v-y.mean()
 n=len(w);rng=np.random.default_rng(1248100+int(desc['seed']))
 K=rng.integers(1,4,(12,n),dtype=np.int32);out=np.zeros(n)
 for condition,idx in [('original',np.arange(n)),('shuffle',rng.permutation(n))]:
  node=(8+w[idx].astype(np.int32))>>(3-K);score=np.zeros((9,12,2))
  for r in range(12):
   for j in [0,1,3,5,6,7,8]:
    assert lib.replay(j,1,n,ptr(a),ptr(K[r]),ptr(node[r]),ptr(out))==0
    score[j,r]=np.mean((out-V[idx])**2),np.mean((out+V[idx])**2)
  for j,name in [(0,'base'),(1,'gbp'),(3,'complete32'),(5,'fast'),(6,'mix'),(7,'teacher'),(8,'teacherfast')]:
   saved=score[0]-score[j]
   yield dict(**desc,condition=condition,method=name,loss=score[j,:,0].mean(),saved=saved[:,0].mean(),flip=saved[:,1].mean(),sd=saved[:,0].std(ddof=1))
def study(sample):
 tag,task,seed,x,z,y,v,K,a,b=sample
 def key(q):return q@(1<<np.arange(q.shape[1]-1,-1,-1))
 p=x.mean(0);h=x.T@(y-y.mean())/len(y)
 top=np.argsort(-h*h/np.maximum(p*(1-p),1e-20),kind='stable')[:6]
 x=x[:,top];z=z[:,top];L,*_=coder(lib,x,(y-y.mean()+2)[:,None])
 for code,A,B in [('top',key(x[:,:3]),key(z[:,:3])),('joint',L[key(x)],L[key(z)])]:
  yield from replay(dict(tag=tag,task=task,seed=seed,code=code),A,B,y,v)
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3]);lib=loads(sys.argv[3])
 lib.replay.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
 puti('extend'+str(j),[r for sample in samples(j,N)for r in study(sample)])
