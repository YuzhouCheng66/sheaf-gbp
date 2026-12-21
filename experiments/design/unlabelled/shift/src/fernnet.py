from fernstream import *
from scipy.special import expit
def train(X,L,seed,net):
 N=L.shape[1]
 # batched independent MLPs. No parameter penalty.
 rng=np.random.default_rng(731558+seed)
 S=len(L);p=X.shape[1];h=32 if net=='relu'else 24
 W=np.repeat(rng.normal(0,1/np.sqrt(p),size=(1,p,h)),S,axis=0)
 b=np.zeros((S,1,h));V=np.repeat(rng.normal(0,1/np.sqrt(h),size=(1,h,1)),S,axis=0);c=np.zeros((S,1,1))
 cur=0.
 for epoch in range(16):
  for j in rng.permutation(N).reshape(-1,128):
   A=X[j];H=np.maximum(0,A@W+b)if net=='relu'else np.tanh(A@W+b);Z=H@V+c
   grad=(expit(Z)-L[:,j,None])/len(j)
   back=(grad@V.transpose(0,2,1))*((H>0)if net=='relu'else (1-H**2))
   V-=.18*(H.transpose(0,2,1)@grad);c-=.18*grad.sum(1,keepdims=True)
   W-=.18*(A.T@back);b-=.18*back.sum(1,keepdims=True)
   cur=max(cur,abs(Z).max())
 log=(((np.maximum(0,X[N:]@W+b)if net=="relu"else np.tanh(X[N:]@W+b))@V+c))[:,:,0]
 assert np.isfinite(log).all()
 return expit(log),np.max(abs(log),axis=1),cur

def policies(x,j,withonline=True):
 N=len(x);label=x.mean(1);law=identity(j)['law'];rep=8
 rng=np.random.default_rng(991732+j)
 u=rng.random((rep,N));v=rng.random((rep,N))
 priority=np.argsort(rng.random((rep,N)),axis=1)
 p2=meta(12,2,law);p3=meta(12,3,law)
 a=draw(x,plain(p2),u)
 yield 'meta',a,18432
 yield 'uniform',draw(x,plain(np.ones(66)/66),u),18432
 yield 'metaCost',np.where(priority<6144,tripledraw(x,p3,v),a),24576
 yield 'uniformCost',np.where(priority<6144,tripledraw(x,np.ones(220)/220,v),draw(x,plain(np.ones(66)/66),u)),24576
 for T in (32,128):
  start=label[:T]
  m,o,t,rec=pilot(x[:T]);S=6144-10*T
  pri=priority[:,T:].argsort(1).argsort(1)<S
  assert np.all(pri.sum(1)==S)
  more=tripledraw(x[T:],t,v[:,T:])
  for name,rule in [('match',m),('joint',o),('same',plain(o[0]))]:
   draws=draw(x[T:],rule,u[:,T:])
   yield name+str(T),np.column_stack((np.broadcast_to(start,(rep,T)),np.where(pri,more,draws))),24576
 if not withonline:return
 for mode in ['adapt','adaptMean','strat','stratMean']:
  ys=[];same=[]
  for w in u:
   y,L,rec=stream(x,law,w,mode,track=True)
   ys.append(y)
   if not mode.endswith('Mean'):
    same.append(np.concatenate([draw(x[l:h],plain(p),w[l:h][None,:])[0]for l,h,p,_ in L]))
  yield mode,np.array(ys),18432
  if same:yield mode+'Raw',np.array(same),18432
def result(j):
 X,y,Z=fetch(j)
 x=Z[512:-1024];labels=x.mean(1);hold=Z[-1024:].mean(1)
 files=[labels[None,:]];keys=[]
 for m,g,c in policies(x,j):
  assert g.shape==(8,9216)and g.min()>=-1.e-6 and g.max()<=1.+1.e-6
  files.append(g)
  keys.append(dict(**identity(j),method=m,cost=c,label=((g-labels)**2).mean()))
  print(j,m,flush=True)
 raw=np.concatenate(files,axis=0)
 rows=[]
 for net in ['relu','tanh']:
  start=perf_counter()
  pred,log,top=train(X,raw,identity(j)['seed'],net)
  independent=train(X,raw[:1],identity(j)['seed']+2048,net)[0][0]
  for h,k in enumerate(keys):
   a=pred[1+8*h:9+8*h];delta=((a-pred[0])**2).mean(1)
   rows.append(dict(**k,net=net,student=delta.mean(),truth=((a-y[-1024:])**2).mean(),panel=((a-hold)**2).mean(),base=((pred[0]-hold)**2).mean(),basetruth=((pred[0]-y[-1024:])**2).mean(),independent=((independent-pred[0])**2).mean(),batchsec=perf_counter()-start,maxtrain=top,**{'d'+str(j):t for j,t in enumerate(delta)}))
  print(j,net,'ok',flush=True)
 return rows
if __name__=='__main__':
 i,n=map(int,sys.argv[1:3]);offset=int(sys.argv[3]);tag=sys.argv[4]
 put(tag+str(i),[r for j in range(offset+i,offset+24,n)for r in result(j)])
