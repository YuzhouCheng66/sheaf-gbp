from jademask import *
def analytic(a,p):
 # Orient edges (0,1),(2,0),(1,2) with shared coordinates 2,1,0.
 X=bit[:,[2,1,0]];scores=a[lookup12]
 x=X-p@X;sd=np.sqrt(p@(x*x));ok=sd>1.e-8
 x=x/np.where(ok,sd,1.)
 x[:,~ok]=0.
 R=(x.T*p)@x
 y=scores[:,[0,2,1]]-scores[:,[1,0,2]]
 b=(p@y.reshape(8,-1)).reshape(3,-1)
 c=np.einsum('r,ri,rik->ik',p,x,y)
 M=3*np.eye(3)-R
 const=sq(b).sum()/9.
 gain=const+np.sum(c*(np.linalg.pinv(M,rcond=1e-12)@c))/3
 out=dict(all=gain,constant=const,lmax=np.linalg.eigvalsh(R)[-1],min_sd=sd.min())
 for i in range(3):
  j=[u for u in range(3)if u!=i]
  V=np.linalg.inv(M[np.ix_(j,j)])
  out['omit'+str(i)]=const+np.sum(c[j]*(V@c[j]))/3
  rem=c[i]-M[i,j]@V@c[j]
  den=3*(M[i,i]-M[i,j]@V@M[j,i])
  if den>1.e-9:assert abs(sq(rem)/den+out['omit'+str(i)]-gain)<1.e-8
 return out
def check(desc,tr,ev):
 a=tables_seq(tr)
 w=np.concatenate([q[0]for q in ev]);p=np.bincount(w,minlength=8).astype(float)/len(w)
 out=analytic(a,p);z=sufficient_masks(p)
 err=[]
 for q in ('all','omit0','omit1','omit2'):
  r=predict(z,a,D[q]);err.append(abs(metric(z,r,a)-out[q]))
 assert max(err)<1.e-7
 # CPU times on same 12 stored masses and tables; repeated medians in separate synthetic test.
 return dict(**desc,**out,error=max(err))
def independent():
 rng=np.random.default_rng(617413);stats=[]
 for model in ('fair','skew','dependent','duplicates'):
  for j in range(48):
   a=rng.normal(size=(12,4));p=rng.dirichlet(np.ones(8))
   if model=='fair':p=np.ones(8)/8
   if model=='skew':p=np.prod(np.where(bit,np.array([.8,.1,.3]),np.array([.2,.9,.7])),axis=1)
   if model=='duplicates':p=np.array([.2]+[0.]*6+[.8])
   t=analytic(a,p);z=T.T@p;err=[]
   for q in ('all','omit0','omit1','omit2'):
    r=predict(z,a,D[q]);err.append(abs(metric(z,r,a)-t[q]))
   assert max(err)<1.e-7
   keep=max(t['omit'+str(i)]for i in range(3))/t['all']
   if model in ('fair','skew'):assert keep>=2/3-1.e-9
   stats.append(dict(model=model,j=j,keep=keep,error=max(err)))
 return stats
def times():
 rng=np.random.default_rng(534171);a=rng.normal(size=(12,6))
 rows=[]
 for n in (64,1024,8192):
  idx=rng.integers(0,12,n);z=np.bincount(idx,minlength=12).astype(float)
  for name,Q in D.items():
   fn=lambda:predict(z,a,Q,1.)
   fn();dur=[]
   for j in range(7):
    tic=time.perf_counter()
    for _ in range(200):fn()
    dur.append((time.perf_counter()-tic)*5000)
   rows.append(dict(tag=name,n=n,q=Q.shape[1],us=np.median(dur)))
 return rows
if __name__=='__main__':
 j,n=map(int,sys.argv[1:3]);lib=dll(sys.argv[3]);out=[]
 if j in [0,1]:
  train,evaluation=opsd()if j==0 else data()
  fn=encode(lib,train);tr=fn(train)
  for ix,(name,p,seq)in enumerate(evaluation):out.append(check(dict(domain=name,unit=p,h='primary',seed=147001+100*j+ix),tr,fn(seq)))
 if j==0:putj('analytic0',independent());putj('micro0',times())
 for desc,tr,ev,seed in prior(j,n):out.append(check(desc,tr,ev))
 putj('gram'+str(j),out)
