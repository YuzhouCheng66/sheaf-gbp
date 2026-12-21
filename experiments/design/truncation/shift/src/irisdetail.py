from iristransfer import *
def one(desc,train,w,y,v,seed):
 rng=np.random.default_rng(391807+int(seed));d=y.shape[1]
 a=dec(train,y);I=np.arange(8,16)
 def ix(x):return (x[:,None]+8)>>np.arange(2,-1,-1)
 A=a[ix(np.arange(8))]
 # Summarize training transitions by preceding received packet.
 z=np.zeros((16,8,d));P=np.zeros((16,8))
 for j in (0,1,2):
  key=((train[:-1]+8)>>j,train[1:])
  np.add.at(P,key,1./3);np.add.at(z,key,y[1:]/3)
 H=[];teacher=[];sup=[];aff=[]
 ids=np.arange(16);bits=np.array([[((i>>(int(i).bit_length()-2-j))&1)if i>=(2<<j)else 0 for j in range(3)]for i in ids])
 widths=(ids[:,None]>=(2<<np.arange(3))).astype(float)
 for j in [0,1,2]:
  Q=np.eye(2<<j)[np.arange(8)>>(2-j)]
  n=(P@Q)[:,:,None];inv=1./np.maximum(n,1e-16)
  def proj(arr):return Q@(arr*inv)
  fallback=(Q@n<1.e-10)
  if j<2:
   val=(A[:,j+1:].sum(1)-(2-j)*A[:,j])/(3.-j)
   H.append(proj(np.einsum('hw,wi,wd->hid',P,Q,val)))
   teacher.append(np.where(fallback,A[None,:,j,:],proj(np.einsum('hw,wi,wd->hid',P,Q,A[:,2]))))
  else:teacher.append(np.broadcast_to(A[None,:,j,:],(16,8,d)))
  sup.append(np.where(fallback,A[None,:,j,:],proj(np.einsum('hwd,wi->hid',z,Q))))
  # Linear estimator with observed bit indicators (previous width capped at 3).
  X=np.concatenate([np.repeat(np.column_stack((np.ones(16),bits,widths[:,1:])),8,axis=0),np.tile(bits[8:,:j+1],(16,1))],axis=1)
  reg=np.eye(X.shape[1]);reg[0,0]=0
  beta=np.linalg.solve((X.T*P.ravel())@X+reg,X.T@z.reshape(-1,d))
  aff.append((X@beta).reshape(16,8,d))
 f,g=H
 delta=np.stack([f,g-.5*f,-g-.5*f],axis=2)
 teacher=np.stack(teacher,axis=2);sup=np.stack(sup,axis=2);aff=np.stack(aff,axis=2)
 assert np.max(abs(delta.sum(2)))<1.e-10
 # Each prediction is indexed by past endpoint and observed prefix only.
 for arr in [teacher,sup,aff,delta]:
  for j in [0,1]:
   assert np.max(abs(arr[:,:,j]-arr[:,(np.arange(8)>>(2-j))<<(2-j),j]))<1.e-10
 def sq(q):return (q*q).sum(-1)
 n=len(w);K=rng.integers(1,4,(12,n),dtype=np.int32)
 order=np.arange(n);mid=n//2
 B2=max(sq(A).max(),sq(A[None]+delta).max())
 upper=3*(1+2*B2*np.log1p(4*B2*(n-1)/3))/(n-1)
 for condition,r in [('time',order)]:
  x=w[r];idx=x[1:];target=v[r[1:],None,:]
  old=A[idx];loss=sq(old-target);times=np.arange(n-1)
  O=np.zeros((6,12,12))
  for rep,k in enumerate(K):
   h=(x[:-1]+8)>>(3-k[:-1]);seen=k[1:]-1;full=(seen==2)
   dd=delta[h,idx]
   R=sq(dd).mean(1)*full;C=(old*dd).sum(2).mean(1)*full
   def before(q):return np.r_[0.,q.cumsum()[:-1]]
   def gate(period):
    start=times//period*period
    b=before(C);a=before(R)
    return np.clip((b[start]-b)/(1.+a-a[start]),0.,1.)
   glob=gate(n);reset=gate(128)
   for m,pred in enumerate([old+dd,old+glob[:,None,None]*dd,old+reset[:,None,None]*dd,teacher[h,idx],sup[h,idx],aff[h,idx]]):
    diff=loss-sq(pred-target);real=diff[times,seen]
    alt=sq(old+target)-sq(pred+target)
    if m<3:assert abs((diff-alt).mean(1)).max()<1e-8
    wt=[np.ones(n-1),glob,reset][m]if m<3 else np.zeros(n-1)
    O[m,rep]=[diff.mean(),real.mean(),alt.mean(),diff[mid:].mean(),wt.mean(),wt[mid:].mean(),loss.mean(),abs((diff-alt).mean(1)).max(),abs(diff-alt).max(),*list(diff.mean(0))]
  for m,title in enumerate(['lag','blend','restart','teacher','supervised','affine']):
   yield dict(**desc,records=n-1,B2=B2,bound=upper,condition=condition,method=title,**dict(zip(['saving','real','flipped','second','weight','endweight','base','err_average','err_single','d1','d2','d3'],O[m].mean(0))),mc=O[m,:,0].std(ddof=1))
def other(sample):
 tag,task,seed,x,z,y,v,K,a,b=sample
 p=x.mean(0);h=x.T@(y-y.mean())/len(y)
 top=np.argsort(-h*h/np.maximum(p*(1-p),1e-20),kind='stable')[:3]
 fn=lambda X:X[:,top]@np.array([4,2,1])
 yield from one(dict(tag=tag,task=task,unit=seed,seed=seed),fn(x),fn(z),y[:,None],v[:,None],seed)
if __name__=='__main__':
 j,N=map(int,sys.argv[1:3]);rows=[]
 for desc,s,u,t,y,z,v,order in feed(j,N,['added','road']):
  rows.extend(one(dict(tag='sensor',task=desc['panel'],unit=desc['unit'],seed=desc['seed']),order[s[:,0]],order[t[:,0]],y,v,desc['seed']))
 for sample in samples(j,N):rows.extend(other(sample))
 puti('detail'+str(j),rows)
