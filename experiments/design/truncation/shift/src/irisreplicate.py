from irisonline import *
lib=loads(sys.argv[1])
rng=np.random.default_rng(9172)
rows=[]
def sample(m,n,d=4):
 lam=rng.uniform(.2,1.,m);lam/=lam.sum()
 a=rng.uniform(-1.,1.,(2<<m,d))
 k=(rng.choice(m,n,p=lam)+1).astype(np.int32)
 node=(rng.integers(0,1<<m,n,dtype=np.int32)+(1<<m))>>(m-k)
 return a,node,k,lam
for m in (2,3,4,5,6,7,8,9,10,14,18):
 n=140 if m<=8 else 0
 D=(1<<m)-2
 mx=raw=tot=0.
 for alpha in ([.15,3.,64.] if n else []):
  a,node,k,lam=sample(m,n)
  q=tree(lib,a,node,k,lam,alpha)
  G=np.eye(D)*alpha;b=np.zeros((D,4))
  for i,j,p in zip(node,k,q):
   x=np.zeros(D)
   if j<m:x[i-2]=1.
   else:
    for u in range(1,m):x[(i>>(m-u))-2]=-lam[u-1]/lam[-1]
   z=a[i]+x@np.linalg.solve(G,b)
   mx=max(mx,abs(z-p).max())
   G+=np.outer(x,x);b-=np.outer(x,a[i])
  assert mx<1e-8
 # time includes initialization. Control the cost by holding the same data and calls for each timed repeat.
 T=60000
 a,node,k,lam=sample(m,T)
 times=[]
 for rep in range(6):
  t=time.perf_counter();q=tree(lib,a,node,k,lam,3.);times.append((time.perf_counter()-t)*1e6/T)
  assert np.isfinite(q).all()
 N=1<<m
 rows.append(dict(m=m,d=4,D=D,checks=n*3,diff=mx,packets=T,us=np.median(times[1:]),min_us=min(times[1:]),max_us=max(times[1:]),state_bytes=8*(4*N+3*N*4+4),dense_bytes=8*(D*D+4*D)))
puti('replicate0',rows)
# A full-word transfer counterexample, width lottery failure, a positive stationary null.
a=np.zeros((16,1));a[8:,0]=[1,-1]*4
res=[]
for label in [0.,1.,-1.]:
 for wid in ['ok','short','last','dependent']:
  n=24000
  r=np.random.default_rng(91719);w=8+2*r.integers(0,4,n)+(r.random(n)<.1)
  lam=np.ones(3)/3
  law={'ok':[1/3]*3,'short':[.75,.2,.05],'last':[.05,.2,.75],'dependent':[1/3]*3}[wid]
  k=(r.choice(3,n,p=law)+1).astype(np.int32)
  if wid=='dependent':
   k[w%2==0]=r.choice([1,2,3],(w%2==0).sum(),p=[.36,.36,.28])
   k[w%2==1]=r.choice([1,2,3],(w%2==1).sum(),p=[.093333333333,.093333333333,.813333333334])
  node=(w>>(3-k)).astype(np.int32)
  g=tree(lib,a,node,k,lam,16.)[:,0]
  z=a[node,0];target=label*a[w,0]
  mean=np.zeros(8);nn=np.full(8,16.)
  teach=z.copy()
  for t,(i,j) in enumerate(zip(node,k)):
   if j<3:teach[t]=mean[i]/nn[i]
   else:
    for u in [i//2,i//4]:mean[u]+=z[t];nn[u]+=1
  for meth,pred in [('tree',g),('teacher',teach)]:
   res.append(dict(label=label,law=wid,method=meth,records=n,saved=np.mean((z-target)**2-(pred-target)**2),energy=np.mean(z*z-pred**2),freq=np.mean(k==3)))
puti('auditlaw0',res)
