from jadegram import *
def prepare(Q,a,p):
 v=(Q[:,:,None]*a[:,None,:]).reshape(12,-1)
 L=Q.T*p
 A=Q@(np.linalg.pinv(L@Q,rcond=1e-12)@(L@v))
 u=v-A
 e=np.abs(T@A).max()
 err=np.abs((A.T*p)@u).max()
 assert e<1e-8 and err<1e-7
 return np.stack([v,u],axis=0),e,err,p@sq(A),p@sq(v)
def pair(z,Q,p,b,reg):
 q=Q.shape[1]
 G=(Q.T*z)@Q+np.eye(q)
 if reg:G+=reg*((Q.T*p)@Q)
 h=(z@b).reshape(2,q,-1).transpose(1,0,2).reshape(q,-1)
 return -(Q@np.linalg.solve(G,h)).reshape(12,2,-1).transpose(1,0,2)
def run(desc,train,evaluation):
 a=tables_seq(train)
 p=T[np.concatenate([w for w,y in train])].mean(0)
 B=D['all']
 keys=['all','omit0','omit1','omit2']
 X=[prepare(D[k],a,p)for k in keys]
 rng=np.random.default_rng(int(desc['seed'])+102419)
 n=0; val=np.zeros((2,4,2,12))
 for w,y in evaluation:
  cut=len(w)//2
  if not cut:continue
  n+=len(w)-cut
  weight=T[w[cut:]].sum(0)
  for i in range(12):
   z=np.bincount(lookup12[w[:cut],rng.integers(0,3,cut)],minlength=12)
   for j,k in enumerate(keys):
    for m,l in enumerate([0.,1000.]):
     dx=pair(z,D[k],p,X[j][0],l)
     val[m,j,:,i]-=(sq(dx)+2*(a*dx).sum(-1))@weight
 val/=n
 b,e,err,gain,orig=X[0]
 times=[]
 for r in range(5):
  tick=time.perf_counter()
  for i in range(25):pair(z,B,p,b,0)
  times.append((time.perf_counter()-tick)*4.e4)
 res=dict(**desc,n=n,kernel=e,normal=err,energy=orig,reduction=gain,paired_us=np.median(times))
 for i,l in enumerate(['','prior']):
  for j,k in enumerate(keys):
   R,C=val[i,j]
   res[l+k+'raw']=R.mean();res[l+k+'cv']=C.mean()
   res[l+k+'se']=(C-R).std(ddof=1)/np.sqrt(12)
 return res
def cycle():
 out=[]
 U,V,W=(bit[:,[2,0,1]]*2.-1.).T
 for j in [1,2,5,10,20,50,100,200,500,1000,10000]:
  eps=1./j;r=1.-eps
  p=np.ones(8)*eps/8;p[0]+=r/2;p[7]+=r/2
  L=np.sqrt((2.+r)/3.)if r else 0.;v=r/L if r else .25
  s=(1+v*U)*(1+v*V)*(1+(0 if r else -2*v)*W)/8
  y=(U-V)*(W+L);a=fit(s,y[:,None])
  t=analytic(a,p);delta=3-t['lmax']
  keep=max(t['omit'+str(i)]for i in range(3))/t['all']
  bound=4*delta/(6+3*delta)
  assert abs(keep-bound)<1e-8 and abs(t['all']-(2*v*v*eps/9 if r else 2*v*v))<1e-8
  out.append(dict(eps=eps,delta=delta,keep=keep,bound=bound,full=t['all']))
 return out
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3]);out=[]
 if j in [0,1]:
  train,evaluation=opsd()if not j else data()
  fn=encode(lib,train);tr=fn(train)
  for ix,(name,p,seq)in enumerate(evaluation):
   out.append(run(dict(domain=name,unit=p,h='primary',seed=147001+100*j+ix),tr,fn(seq)))
 if j==0:putj('cycle0',cycle())
 for desc,tr,ev,seed in prior(j,n):out.append(run(desc,tr,ev))
 putj('score'+str(j),out)
