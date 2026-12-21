from jadedual import *
from itertools import combinations
# mask i omits bit i. Each holds a four-state response table.
bit=(np.arange(8)[:,None]>>np.arange(3))&1
local=np.array([bit[:,[j for j in range(3)if j!=i]]@[2,1]for i in range(3)]).T
lookup12=local+4*np.arange(3)
T=np.eye(12)[lookup12].mean(1)
edges=list(combinations(range(3),2))
def make(B):
 l=[]
 for i,j in B:
  k=3-i-j
  for x in [0,1]:
   a=np.zeros(12);a[lookup12[bit[:,k]==x,i]]=1;a[lookup12[bit[:,k]==x,j]]=-1;l.append(a)
 return np.array(l).T
def basis(x):
 u,v,w=np.linalg.svd(x,full_matrices=False)
 return u[:,v>1e-10]
def null(x):
 u,s,v=np.linalg.svd(x,full_matrices=True)
 return v[(s>1e-10).sum():].T
D={'all':basis(make(edges)),'kernel':null(T)}
for i in range(3):
 D['omit'+str(i)]=basis(make([e for j,e in enumerate(edges)if j!=i]))
 D['edge'+str(i)]=basis(make([edges[i]]))
for name,Q in D.items():
 assert abs(T@Q).max()<1.e-12
 assert Q.shape[1]==(2 if name.startswith('edge')else 4 if name.startswith('omit')else 5)
assert np.max(abs(D['all']@D['all'].T-D['kernel']@D['kernel'].T))<1.e-10
def sufficient_masks(p):
 return T.T@p
def predict(z,a,Q,alpha=0.):
 g=Q.T@(z[:,None]*Q)+alpha*np.eye(Q.shape[1])
 b=Q.T@(z[:,None]*a)
 return a-Q@((np.linalg.solve(g,b))if alpha>0 else (np.linalg.pinv(g,rcond=1e-12)@b))
def fit(p,y):
 n=sufficient_masks(p);mu=p@y/p.sum()
 return np.where(n[:,None]>0,T.T@(p[:,None]*y)/np.maximum(1e-30,n[:,None]),mu)
def tables_seq(train):
 x,y=map(np.concatenate,zip(*train))
 return table(x,y)
def table(w,y):
 p=T[w].sum(0)
 return np.where(p[:,None]>0,T[w].T@y/np.maximum(p[:,None],1.e-15),y.mean(0))
def metric(t,pred,a):
 return t@(sq(a)-sq(pred))
def offline(a,x,y):
 n=len(x);p=T[x].mean(0);opt=table(x,y)
 raw=sq(y[:,None,:]-a[lookup12[x]]).mean()
 out=dict(fixed=raw,available=p@sq(opt-a))
 for name,Q in D.items():
  r=predict(p,a,Q);loss=metric(p,r,a)
  assert abs(loss-p@sq(r-a))<1.e-7 and abs(T@(r-a)).max()<1.e-7
  out[name]=loss
 assert abs(out['all']-out['kernel'])<1.e-7
 assert out['available']+1e-7>=out['all']>=max(out['omit'+str(i)] for i in range(3))-1e-8
 return out
def measure(desc,train,evaluation):
 a=tables_seq(train)
 w,y=map(np.concatenate,zip(*evaluation))
 res=offline(a,w,y)
 # Split each run in half. Fit and deploy within run, without mixing histories.
 rng=np.random.default_rng(int(desc['seed'])+102419)
 gains=np.zeros((12,6));testn=0
 for x,v in evaluation:
  n=len(x);cut=n//2
  if not cut:continue
  te=x[cut:];testn+=len(te);p=T[te].sum(0)
  for r in range(12):
   u=lookup12[x[:cut],rng.integers(0,3,cut)]
   z=np.bincount(u,minlength=12)
   keys=['omit0','omit1','omit2','all','kernel']
   forecasts=[predict(z,a,D[k],1.)for k in keys]
   # Pick training topology by maximized calibration energy reduction net of ridge.
   best=np.argmax([metric(z,f,a)-sq(f-a).sum() for f in forecasts[:3]])
   for i,F in enumerate(forecasts+[forecasts[best]]):
    gains[r,i]+=metric(p,F,a)
  assert abs(gains[r,3]-gains[r,4])<1e-7
 vals=gains.mean(0)/testn
 return dict(**desc,n=len(w),testn=testn,**res,**dict(zip('tree0 tree1 tree2 complete direct choose'.split(),vals)))
def toy():
 rows=[]
 for i,(a,b)in enumerate(edges):
  k=3-a-b
  for u in [.2,.5,.8]:
   S=bit*2-1;p=np.ones(8)/8*(1+u*S[:,a])*(1+u*S[:,b])
   # Target sign on the shared coordinate times the contrast of the other two.
   Y=(S[:,k]*(S[:,b]-S[:,a]))[:,None].astype(float)
   A=fit(p,Y);test=offline(A,np.arange(8),Y)
   assert abs(test['all']-2*u*u/3)<1.e-10 and abs(test['omit'+str(i)])<1.e-10
   rows.append(dict(edge=i,u=u,**test))
 return rows
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3]);out=[]
 if j in [0,1]:
  train,evaluation=opsd()if j==0 else data()
  fn=encode(lib,train);tr=fn(train)
  for ix,(name,p,seq)in enumerate(evaluation):
   out.append(measure(dict(domain=name,unit=p,h='primary',seed=147001+100*j+ix),tr,fn(seq)))
 if j==0:putj('witness0',toy())
 for desc,tr,ev,seed in prior(j,n):out.append(measure(desc,tr,ev))
 putj('mask'+str(j),out)
