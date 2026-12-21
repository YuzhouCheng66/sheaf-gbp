from fieldlib import *
from scipy.optimize import linprog
arg=int(sys.argv[1])
P=Panel(arg);I=str(arg);N=P.all;A=len(P.S)
print(P.src,P.cond,len(P.w),A,N)
F=P.metrics()
np.save(root/('scores'+I+'.npy'),F)
print('metrics',P.secs,flush=True)
avg=F.mean(-1);W=F[:,N].max(0)
def best(x):return np.unravel_index(x.argmax(),x.shape)
def pairsets(m,l,r):return [(m,l),(N-m,r)]
def repeat(d):return [d,d]
def single(a):return [(N,a)]
def policy(f):
 m=1+np.argmax((f[:,1:N].max(0)+f[:,N-1:0:-1].max(0))[:N//2])
 return pairsets(m,f[:,m].argmax(),f[:,N-m].argmax())
early=policy(avg);m=early[0][0]
a=(avg[:,m]+avg[:,N-m]).argmax()
u,v=best((avg[:,1:N]+avg[:,N-1:0:-1])[:,:N//2]);v+=1
c=avg[:,N].argmax()
ids=[1<<j for j in range(P.n)]
mtd={'width':[single(t)for t in F[:,N].argmax(0)],
     'none':repeat(single(c)),'bit':repeat(early),'late':repeat(pairsets(m,a,a)),
     'optlate':repeat(pairsets(v,u,u)),
     'full':repeat([(j,avg[:,j].argmax())for j in ids]),
     'fulllate':repeat([(j,avg[:,ids].sum(1).argmax())for j in ids]),
     'both':[[(j,F[:,j,h].argmax())for j in ids]for h in range(2)],
     'pcawidth':[single(t) for t in F[:,N].argmax(0)],'lastbit':repeat(early)}
if P.cond=='all':
 mtd['own']=repeat([(j,max([a for a,S in enumerate(P.S) if b in S],key=lambda a:avg[a,j]))for b,j in enumerate(ids)])
# Robust pure question. Linear program via convex hull of two point values.
def robust():
 # the public lottery chooses a deterministic split AND one pair per side
 values=[];plans=[]
 for b in range(1,N//2+1):
  v=F[:,b,None,:]+F[None,:,N-b,:]
  for l,r in itertools.product(range(A),repeat=2):
   plans.append(pairsets(b,l,r))
  values.append(v.reshape(-1,2))
 V=np.concatenate(values)
 assert len(V)==len(plans)
 def solver(U):
  # min_t max_i (V_i - U).(1-t,t) = max_lottery min_k (E V_i - U)_k
  R=V-U
  z=linprog([0,1],A_ub=np.column_stack((R[:,1]-R[:,0],-np.ones(len(R)))),b_ub=-R[:,0],bounds=[(0,1),(None,None)],method='highs')
  assert z.success
  b=-z.ineqlin.marginals
  assert abs(b.sum()-1)<1e-6 and abs((b@R).min()-z.fun)<2e-6
  return z.fun,z.x[0],R.min(1).max(),(b>1e-8).sum(),b
 t,g,d,h,b=solver(W)
 ub=V.max(0)
 rz,rp,rd,rh,lot=solver(ub)
 p=plans[(V-ub).min(1).argmax()]
 # pair-coupled upper bound. grant may now change the task partition and packet but not what each bit buys
 Z=np.zeros((A,A,2))
 for j in range(N+1):
  Z=np.maximum(Z,F[:,j,None,:]+F[None,:,N-j,:])
 mx=Z.mean(2).max()
 return dict(wmin=t,wprior=g,wdet=d,wmix=h,worst=-rz,rprior=rp,det=-rd,mix=rh,ub=ub.mean(),common=mx,u1=ub[0],u6=ub[1]),p
cert,mm=robust()
mtd['robust']=repeat(mm)
pres=[];test=[];tms=[];decisions=[]
for name,parts in mtd.items():
 typ='pca' if name.startswith('pca') else ('last' if name.startswith('last')else 'reg')
 for h,k in enumerate(widths):
  assert sum(mask for mask,a in parts[h])==N
  for mask,a in parts[h]:
   E,O,d=P.packet(a,mask,typ);C=E[:,:k]@O[:k];x=P.xc[a];y=P.yc[mask]
   pen=ridge*(C*C).sum()/P.unit
   mse=P.w@(((P.X[:,x]@C-P.Y[:,y])**2).sum(1))/P.unit
   gain=len(y)/P.unit-mse-pen
   if typ=='reg':assert abs(gain-F[a,mask,h])<1e-8
   pres.append(dict(name=name,k=k,mask=mask,pair=a,s0=P.S[a][0]+1,s1=P.S[a][1]+1,count=len(y)//15,penalty=pen,mse=mse,gain=gain))
   # Single example timing for a known decoder, packed signed codes with dequantization, excludes raw acquisition
   X=np.ascontiguousarray(P.X[:1,x]);E1=E[:,:k].copy();O1=O[:k,:15].copy();d1=d[:k].copy()
   ts=[]
   for _ in range(6):
    start=time.perf_counter()
    for b in range(250):
     q=np.rint(X@E1/d1).clip(-127,127).astype(np.int8).tobytes()
     val=(np.frombuffer(q,dtype=np.int8)*d1)@O1
    ts.append((time.perf_counter()-start)*4e3)
   tms.append(dict(name=name,k=k,mask=mask,us=np.median(ts[1:]),count=len(y)//15))
for src,u,X,Y in P.tests():
 for name,parts in mtd.items():
  typ='pca' if name.startswith('pca') else ('last' if name.startswith('last')else 'reg')
  for h,k in enumerate(widths):
   fl=qt=clip=0
   for mask,a in parts[h]:
    E,O,d=P.packet(a,mask,typ)
    x=X[:,P.xc[a]];y=Y[:,P.yc[mask]]
    z,bad=encode(x,E,d,k)
    fl+=np.mean((x@E[:,:k]@O[:k]-y)**2)*len(P.names[mask])/P.n
    qt+=np.mean((z@O[:k]-y)**2)*len(P.names[mask])/P.n
    clip+=bad*len(P.names[mask])/P.n
   test.append(dict(src=src,id=u,n=len(X),name=name,k=k,f64=fl,int8=qt,clip=clip))
 test.append(dict(src=src,id=u,n=len(X),name='mean',k=0,f64=np.mean(Y[:,P.yc[N]]**2),int8=np.mean(Y[:,P.yc[N]]**2),clip=0))
table('test'+I,test);table('fit'+I,pres);table('time'+I,tms)
table('cert'+I,[dict(src=P.src,cond=P.cond,sensors=len(P.L),pairs=A,targets=P.n,policies=(N//2)*A*A,secs=P.secs,**cert)])
print(cert)
