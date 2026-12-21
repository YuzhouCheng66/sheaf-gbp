from branchwindows import *
import time
i=int(sys.argv[1]);j=i%3;seed=108+i//3;gs=[2]*4
name=['HAR','04','08'][j]
t,v,units=read(j);start=perf_counter()
mu,sd,W,Q,l,mn=params(t);P=W@Q;J=np.linalg.inv(P);d=len(l)
T=(t-mu)/sd;X=(v-mu)/sd;Z=draw(X,16,np.random.default_rng(9400+j))
y=X.mean(1)@P
warm=perf_counter()-start
info,settings=basis_model(l,gs)
rows=[];detail=[]
class VQ:
 def __init__(self,x,target,rng):
  n=len(x);A=x[rng.choice(n,min(n,18000),replace=False)]
  self.c=A[rng.choice(len(A),256,replace=False)].copy()
  for _ in range(10):
   self.b=(self.c**2).sum(1)
   ix=self.apply(A);cnt=np.bincount(ix,minlength=256)
   r=cnt>0
   self.c[r]=self.bins(A,ix)[r]/cnt[r,None]
  self.b=(self.c**2).sum(1)
  if target is None:self.out=self.c
  else:
   u=self.apply(x);cnt=np.bincount(u,minlength=256)
   self.out=(self.bins(target,u)+self.c*2)/(cnt[:,None]+2) if target is x else self.bins(target,u)/(cnt[:,None]+2)
 def bins(self,X,ix):return np.stack([np.bincount(ix,weights=v,minlength=256)for v in X.T],1)
 def ix(self,x):return np.argmin(self.b-2*x@self.c.T,axis=-1).astype(np.uint8)
 def apply(self,X):return np.concatenate([self.ix(a)for a in np.array_split(X,len(X)//1024+1)])
 def predict(self,u):
  idx=self.apply(u.reshape(-1,d)).reshape(u.shape[:-1])if len(u)>32 else self.ix(u)
  return self.out[idx]
 def size(self):return 8*(self.c.size+self.b.size+(self.out.size if self.out is not self.c else 0))
def fit(a,b):
 return np.linalg.solve(a.T@a+1.e-4*len(a)*np.eye(a.shape[1]),a.T@b)
for method in ['raw8','moment4','moment8','spectral']:
 start=perf_counter();rng=np.random.default_rng(seed)
 n=24000;sub=rng.integers(len(T),size=n)
 targets=(T.mean(1)@P)[sub];a=T[sub[:,None],rng.integers(T.shape[1],size=(n,8))]
 B=(a@P);mem=P.nbytes+J.nbytes
 if method=='spectral':
  M,U,al,c,h,f=codec(l,gs,settings[0][1]);E=P@M
  def partial(x):
   q=packed((x*E.T).sum(-1),al)
   return packed((q*al).reshape(-1,4,2).sum(2),c)*c
  mem+=E.nbytes+al.nbytes+c.nbytes
 else:
  leaf=VQ(B[:,0],None if method=='raw8'else targets,rng);mem+=leaf.size()
  if method!='moment4':
   L=leaf.predict(B[:,:2]).mean(1)
   R=fit(L,targets)if method=='moment8'else np.eye(d)
   relay=VQ(L@R,None if method=='raw8'else targets,rng);mem+=R.nbytes+relay.size()
   def partial(x):
    u=leaf.predict(x@P).reshape(-1,4,2,d).mean(2)
    return relay.predict(u@R).mean(1)
  else:
   def partial(x):return leaf.predict(x[:,::2]@P).mean(1)
 u=partial(a);C=fit(u,targets)if method!='raw8'else np.eye(d);mem+=C.nbytes
 r=u@C;codes=[]
 for k in range(4):
  q=VQ(r,None,rng);r=r-q.predict(r);codes.append(q);mem+=q.size()
 dt=perf_counter()-start
 res=partial(Z.reshape(-1,8,d))@C;pred=np.zeros_like(res)
 for k,q in enumerate(codes,1):
  z=q.predict(res);res-=z;pred+=z
  err=pred.reshape(16,len(y),d)-y
  li=(err**2).mean((0,2));lu=((err@J)**2).mean((0,2))
  def call():
   b=partial(Z[0,:1])@C;z=0
   # one stream, every code index represented as uint8
   for h0 in codes[:k]:
    v0=h0.predict(b);b-=v0;z=z+v0
   return z@J
  us=bench(call)
  meta=dict(data=name,seed=seed,name=method,k=k)
  rows.append(dict(**meta,mse=li.mean(),raw=lu.mean(),base=np.mean(y*y),gain=np.mean(y*y)-li.mean(),fit=dt+warm+(info['sec']if method=='spectral'else 0),us=us,storage=mem))
  for u in np.unique(units):
   detail.append(dict(**meta,unit=u,n=sum(units==u),mse=li[units==u].mean(),raw=lu[units==u].mean()))
put('digital'+str(i),rows);put('du'+str(i),detail)
